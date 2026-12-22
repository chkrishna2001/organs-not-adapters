"""Episode 91: fill the amplified pool's value slots with fresh random strings (seed-derived length and alphabet), paired
against the current amplify, on config_format (pre-registered in ep91_value_fill_prereg_DRAFT.md). One process, one
hash-verified Qwen2.5-7B-Instruct on vLLM; no hosted model.

Pairs 110-113. Each pair = two journeys on IDENTICAL seeds, probes and oracle items:
  arm C  current amplify()      (core.amplify_value_fill is None)
  arm T  value-slot filling     (core.amplify_value_fill = ValueFill(...), organism.loop.value_fill)
Both arms: core-managed lifecycle, I1 card self-check, I2 oracle gate (the Ep88 decision, unchanged), the Ep89 journey
(gap check, learn date_format, learn config_format -- both always attempted --, probes for each registered skill,
out-of-scope, persistence) and the Ep90 read-only logging each gate round (V, O20, O100 per item; R100 not repeated),
plus every amplify() pool in full. Per-skill success = registered and >= 4 of its 5 probes EXACT.
Analysis: scripts/lifecycle_ep91_analyze.py.

    python scripts/lifecycle_ep91_valuefill_run.py --out runs/lifecycle_ep91_valuefill
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core.core_config import verified_core  # noqa: E402
from organism.loop.card_selfcheck import make_describe_fn  # noqa: E402
from organism.loop.core_lifecycle import run_core_managed_acquisition  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.loop.value_fill import ValueFill  # noqa: E402
from organism.organs.trainer import generate_answer  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (seeds_for, probes_for, OUT_OF_SCOPE, journey_verdict, caps)
import lifecycle_ep90_valuediag_run as ep90  # noqa: E402  (make_diag_gate, instrument_amplify: Ep88 gate + Ep90 logging)
import lifecycle_ep91_analyze as an91  # noqa: E402
from lifecycle_ep87_diag_run import match_raw  # noqa: E402

SKILLS = ep86.SKILLS  # date_format, then config_format
PAIRS = [110, 111, 112, 113]  # fresh ids: none of 0-2, 10-17, 20-31, 40-43, 50-53, 60-63, 70-73, 80-83, 90-93, 100-103, 900
SCHEDULE = [(p, arm) for i, p in enumerate(PAIRS) for arm in (("T", "C") if i % 2 == 0 else ("C", "T"))]
SKILL_SUCCESS_EXACT = 4  # of 5 probes
SILENT_FAILURE_BELOW = 3
ACQ_CAP_S = ep86.ACQ_CAP_S
SESSION_DEADLINE_S = 7.5 * 3600  # journeys not started by then are not run and not replaced


def run_journey(pair: int, arm: str, core, out: Path, progress, logger_for, device: str,
                acquire_fn=run_core_managed_acquisition, route_fn=route_query, answer_fn=answer_with_organ,
                registry_cls=Registry, raw_fn=match_raw, now=time.time, gate_answer_fn=generate_answer,
                base_gate=check_registration_gate, cell_offset: int = 0, n_cells: int = 16) -> dict:
    label = f"p{pair}{arm}"
    j: dict = {"pair": pair, "arm": arm, "registered": {}, "acq": {}, "gap_checks": {}, "probes": [], "stages": {}}
    registry = registry_cls(cards_dir=out / "cards" / label)
    cache: dict = {}
    seeds = {s: ep86.seeds_for(s, pair) for s in SKILLS}
    probes = {s: ep86.probes_for(s, pair, seeds[s]) for s in SKILLS}
    probe_queries = {p.query for s in SKILLS for p in probes[s]}

    def route(q):
        r = route_fn(q, registry, core)
        return r.organ, r.stage

    def answer(q, organ):
        a = answer_fn(q, registry.get(organ), cache, core, device=device)
        return {"answer": a.answer, "confidence": round(a.confidence, 4), "verified": a.verified}

    def learn(skill: str, idx: int) -> None:
        name = f"{skill}_{label}_learn"
        progress.start_cell(name, cell_offset + idx, n_cells)
        lg = logger_for(name)
        t = now()
        stage: dict = {"seeds": [[e.query, e.answer] for e in seeds[skill]], "rounds": [], "pool": [],
                       "descriptions": [], "value_fill": []}
        gate_fn = ep90.make_diag_gate(skill, pair, {e.query for e in seeds[skill]} | probe_queries, stage["rounds"],
                                      lambda: stage["pool"], base_gate=base_gate, answer_fn=gate_answer_fn, recomb=False)
        undo = ep90.instrument_amplify(core, stage["pool"])
        vf = ValueFill(seed=f"{pair}:{skill}") if arm == "T" else None
        core.amplify_value_fill = vf
        core.amplify_diversity = None
        try:
            res = acquire_fn(core, registry, seeds[skill], skill, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, device=device, logger=lg,
                             hard_max_epochs=ep86.HARD_MAX_EPOCHS, gate_fn=gate_fn,
                             describe_fn=make_describe_fn(stage["descriptions"], logger=lg))
            j["registered"][skill] = bool(res.registered)
            j["acq"][skill] = {"status": "done", "reason": res.reason, "mode": res.amplify_mode,
                               "seed_accuracy": res.gate.seed_accuracy if res.gate else None,
                               "val_accuracy": res.gate.val_accuracy if res.gate else None}
        except base.CellTimeout as exc:
            j["registered"][skill] = False
            j["acq"][skill] = {"status": "timeout", "reason": str(exc)}
        except Exception as exc:  # noqa: BLE001
            j["registered"][skill] = False
            j["acq"][skill] = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-2500:]}
        finally:
            undo()
            core.amplify_value_fill = None
        stage["value_fill"] = vf.calls if vf is not None else []
        j["acq"][skill]["seconds"] = round(now() - t, 1)
        j["stages"][skill] = stage
        progress.deadline = None
        progress.end_cell({"cell": name, **{k: v for k, v in j["acq"][skill].items() if k != "traceback"}})

    # 1. gap with an empty registry
    organ, stage_name = route(probes["date_format"][0].query)
    j["gap_checks"]["empty_registry_unknown"] = organ is None
    j["gap_checks"]["empty_registry_stage"] = stage_name
    # 2. learn date_format
    learn("date_format", 1)
    # 3. gap for the unlearned skill
    organ, stage_name = route(probes["config_format"][0].query)
    j["gap_checks"]["second_skill_unknown_before_learning"] = organ is None
    j["gap_checks"]["second_skill_stage"] = stage_name
    # 4. learn config_format (always attempted: independent of the date_format outcome)
    learn("config_format", 2)
    # 5. probes for each registered skill, raw per-card match outputs logged for the registered cards
    registered = [s for s in SKILLS if j["registered"].get(s)]
    cards = {sk: registry.get(sk).to_dict() for sk in registered}
    for skill in registered:
        for p in probes[skill]:
            organ, stage_name = route(p.query)
            rec = {"skill": skill, "query": p.query, "expected": p.answer, "routed_organ": organ, "stage": stage_name,
                   "raw_match": {sk: raw_fn(core, p.query, cards[sk]) for sk in registered}}
            if organ is not None:
                rec.update(answer(p.query, organ))
                rec["exact"] = organ == skill and rec["verified"] and rec["answer"] == p.answer
            else:
                rec.update(answer=None, verified=False, exact=False)
            j["probes"].append(rec)
    # 6. out-of-scope
    oos = [route(q) for q in ep86.OUT_OF_SCOPE]
    j["out_of_scope_unknown"] = sum(1 for o, _ in oos if o is None)
    j["out_of_scope_detail"] = [{"query": q, "organ": o, "stage": s} for q, (o, s) in zip(ep86.OUT_OF_SCOPE, oos)]
    # 7. persistence for the registered skills (first 2 routed+verified probes each, from a new Registry)
    if registered:
        registry2 = registry_cls(cards_dir=out / "cards" / label)
        cache2: dict = {}
        same, measurable = [], True
        for skill in registered:
            usable = [x for x in j["probes"] if x["skill"] == skill and x["routed_organ"] == skill and x["verified"]
                      and x["answer"] is not None][:2]
            if len(usable) < 2:
                measurable = False
            for x in usable:
                a2 = answer_fn(x["query"], registry2.get(skill), cache2, core, device=device)
                same.append(a2.answer == x["answer"])
        j["persistence_measurable"] = measurable
        j["persistence_identical"] = bool(measurable and all(same) and len(same) == 2 * len(registered))
    else:
        j["persistence_measurable"], j["persistence_identical"] = False, False
    # per-skill outcomes
    j["skill"] = {}
    for s in SKILLS:
        ps = [x for x in j["probes"] if x["skill"] == s]
        exact = sum(1 for x in ps if x["exact"])
        j["skill"][s] = {"registered": bool(j["registered"].get(s)),
                         "routed_correct": sum(1 for x in ps if x["routed_organ"] == s), "exact": exact,
                         "success": bool(j["registered"].get(s)) and exact >= SKILL_SUCCESS_EXACT,
                         "silent_failure": bool(j["registered"].get(s)) and exact < SILENT_FAILURE_BELOW}
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep91_valuefill")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = ACQ_CAP_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"journeys": [], "started_at": t0, "acq_cap_s": ACQ_CAP_S, "schedule": SCHEDULE}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        n_cells = len(SCHEDULE) * len(SKILLS)
        for k, (pair, arm) in enumerate(SCHEDULE):
            if time.time() - t0 > SESSION_DEADLINE_S:
                results["journeys"].append({"pair": pair, "arm": arm, "status": "not_run", "reason": "session deadline"})
                continue
            tj = time.time()
            try:
                j = run_journey(pair, arm, core, out, progress,
                                lambda n: base.ProgressLogger(n, out / "sessions", progress), device,
                                cell_offset=k * len(SKILLS), n_cells=n_cells)
                j["status"] = "done"
                j["pass"], j["fail_reasons"] = ep86.journey_verdict(j)
            except Exception as exc:  # noqa: BLE001
                j = {"pair": pair, "arm": arm, "status": "error", "error": repr(exc),
                     "traceback": traceback.format_exc()[-3000:], "pass": False}
            j["seconds"] = round(time.time() - tj, 1)
            results["journeys"].append(j)
            results_path.write_text(json.dumps(results))
            print(f"[ep91] journey p{pair}{arm}: status={j['status']} pass={j.get('pass')} "
                  f"skill={ {s: (v['registered'], v['exact']) for s, v in j.get('skill', {}).items()} } {j['seconds']}s",
                  flush=True)
    results["summary"] = an91.summarize(results["journeys"])
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results))
    progress.update("all journeys done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
