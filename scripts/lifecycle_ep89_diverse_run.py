"""Episode 89: diverse amplification (attribute-conditioned generation + coverage selection) vs the current amplify,
paired, on the local 7B (pre-registered in ep89_diverse_amplify_prereg_DRAFT.md). One process, one hash-verified
Qwen2.5-7B-Instruct on vLLM; no hosted model.

Pairs 90-93. Each pair = two journeys on IDENTICAL seeds, probes and oracle items:
  arm C  current amplify()          (core.amplify_diversity is None)
  arm T  T1 + T2 on                 (core.amplify_diversity = AmplifyDiversity(...), organism.loop.amplify_diversity)
Both arms: core-managed lifecycle, I1 card self-check, I2 oracle gate (Ep88 instruments, reused unchanged).
Journey (the Ep88 abort is removed): gap on empty registry; learn date_format; gap for the unlearned skill; learn
config_format; NEITHER stage is skipped because the other did not register; each REGISTERED skill gets 5 fresh probes
(raw per-card match outputs logged); 5 out-of-scope queries; persistence for the registered skills.
Per-skill success = registered and >= 4 of its 5 probes EXACT.

    python scripts/lifecycle_ep89_diverse_run.py --out runs/lifecycle_ep89_diverse
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core.core_config import verified_core  # noqa: E402
from organism.loop import pool_coverage as pc  # noqa: E402
from organism.loop.amplify_diversity import AmplifyDiversity  # noqa: E402
from organism.loop.card_selfcheck import make_describe_fn  # noqa: E402
from organism.loop.core_lifecycle import run_core_managed_acquisition  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (seeds_for, probes_for, OUT_OF_SCOPE, journey_verdict, caps)
import lifecycle_ep88_fix_run as ep88  # noqa: E402  (make_oracle_gate, oracle_items: the I2 instrument, unchanged)
from lifecycle_ep87_diag_run import match_raw  # noqa: E402

SKILLS = ep86.SKILLS  # date_format, then config_format
PAIRS = [90, 91, 92, 93]  # fresh ids: none of 0-2, 10-17, 20-31, 40-43, 50-53, 60-63, 70-73, 80-83, 900
SCHEDULE = [(p, arm) for i, p in enumerate(PAIRS) for arm in (("T", "C") if i % 2 == 0 else ("C", "T"))]
SKILL_SUCCESS_EXACT = 4  # of 5 probes
SILENT_FAILURE_BELOW = 3
ACQ_CAP_S = ep86.ACQ_CAP_S
SESSION_DEADLINE_S = 7.5 * 3600  # journeys not started by then are not run and not replaced


def instrument_amplify(core, sink: list):
    """Record the coverage of every pool core.amplify() returns (both arms, same measurement); returns an undo fn."""
    orig = core.amplify
    had_instance_attr = "amplify" in vars(core)

    def wrapped(seed_examples, n_target, *a, **kw):
        res = orig(seed_examples, n_target, *a, **kw)
        shared = pc.shared_vocab([e.query for e in seed_examples])
        sink.append({"n_target": n_target, "mode": res.mode, "n_generated": res.n_generated,
                     "n_survived": res.n_survived, "survival_rate": round(res.survival_rate, 4),
                     "coverage": pc.coverage_report([e.query for e in res.examples], shared)})
        return res

    core.amplify = wrapped

    def undo():
        if had_instance_attr:
            core.amplify = orig
        else:
            del core.amplify  # fall back to the class method; leaves no instance attribute behind
    return undo


def run_journey(pair: int, arm: str, core, out: Path, progress, logger_for, device: str,
                acquire_fn=run_core_managed_acquisition, route_fn=route_query, answer_fn=answer_with_organ,
                registry_cls=Registry, raw_fn=match_raw, now=time.time, cell_offset: int = 0, n_cells: int = 16) -> dict:
    label = f"p{pair}{arm}"
    j: dict = {"pair": pair, "arm": arm, "registered": {}, "acq": {}, "gap_checks": {}, "probes": [], "descriptions": [],
               "oracle": {}, "pools": {}, "diversity": {}}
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
        oracle_sink: list = []
        desc_sink: list = []
        amp_sink: list = []
        div = AmplifyDiversity(seed=f"{pair}:{skill}") if arm == "T" else None
        gate_fn = ep88.make_oracle_gate(skill, pair, {e.query for e in seeds[skill]} | probe_queries, oracle_sink)
        undo = instrument_amplify(core, amp_sink)
        core.amplify_diversity = div
        try:
            res = acquire_fn(core, registry, seeds[skill], skill, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, device=device, logger=lg,
                             hard_max_epochs=ep86.HARD_MAX_EPOCHS, gate_fn=gate_fn,
                             describe_fn=make_describe_fn(desc_sink, logger=lg))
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
            core.amplify_diversity = None
        j["oracle"][skill] = {"rounds": oracle_sink}
        first = amp_sink[0]["coverage"] if amp_sink else None
        j["pools"][skill] = {"amplify_calls": amp_sink, "first_pool_coverage": first,
                             "manipulation_ok": bool(first and pc.manipulation_ok(first))}
        if div is not None:
            j["diversity"][skill] = div.calls
        j["descriptions"].extend(desc_sink)
        j["acq"][skill]["seconds"] = round(now() - t, 1)
        progress.deadline = None
        progress.end_cell({"cell": name, **{k: v for k, v in j["acq"][skill].items() if k != "traceback"}})

    # 1. gap with an empty registry
    organ, stage = route(probes["date_format"][0].query)
    j["gap_checks"]["empty_registry_unknown"] = organ is None
    j["gap_checks"]["empty_registry_stage"] = stage
    # 2. learn date_format
    learn("date_format", 1)
    # 3. gap for the unlearned skill
    organ, stage = route(probes["config_format"][0].query)
    j["gap_checks"]["second_skill_unknown_before_learning"] = organ is None
    j["gap_checks"]["second_skill_stage"] = stage
    # 4. learn config_format (always attempted: independent of the date_format outcome)
    learn("config_format", 2)
    # 5. probes for each registered skill, raw per-card match outputs logged for the registered cards
    registered = [s for s in SKILLS if j["registered"].get(s)]
    cards = {sk: registry.get(sk).to_dict() for sk in registered}
    for skill in registered:
        for p in probes[skill]:
            organ, stage = route(p.query)
            rec = {"skill": skill, "query": p.query, "expected": p.answer, "routed_organ": organ, "stage": stage,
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
    # 7. persistence for the registered skills: the first 2 routed+verified probes each, from a new Registry and an
    #    empty organ cache. Fewer than 2 qualifying probes for a registered skill = not measurable = failed.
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
        j["skill"][s] = {"registered": bool(j["registered"].get(s)), "routed_correct": sum(1 for x in ps if x["routed_organ"] == s),
                         "exact": exact, "success": bool(j["registered"].get(s)) and exact >= SKILL_SUCCESS_EXACT,
                         "silent_failure": bool(j["registered"].get(s)) and exact < SILENT_FAILURE_BELOW}
    return j


def decide(summary: dict) -> dict:
    """The pre-registered primary decision, a pure function of the per-arm counts over COMPLETED pairs."""
    t, c = summary["T"]["config_success"], summary["C"]["config_success"]
    n_pairs = summary["pairs_completed"]
    t_journeys = summary["T"]["journeys"]
    manip_ok = summary["T"]["manipulation_ok"]
    manip_fail = t_journeys - manip_ok
    if manip_fail >= 2:
        verdict = "INTERVENTION NOT REALIZED"
    elif t <= c:
        verdict = "NO EVIDENCE OF EFFECT"
    elif t >= 3 and t - c >= 2 and manip_ok >= 3:
        verdict = "ADVANCE"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "T": t, "C": c, "pairs_completed": n_pairs,
            "note": None if n_pairs == len(PAIRS) else f"only {n_pairs} of {len(PAIRS)} pairs completed"}


def summarize(journeys: list[dict]) -> dict:
    by_pair: dict = {}
    for j in journeys:
        if j.get("status") == "done":
            by_pair.setdefault(j["pair"], {})[j["arm"]] = j
    complete = {p: v for p, v in by_pair.items() if set(v) == {"T", "C"}}
    out: dict = {"pairs_completed": len(complete), "pairs_not_complete": sorted(set(by_pair) - set(complete))}
    for arm in ("T", "C"):
        js = [v[arm] for v in complete.values()]
        out[arm] = {
            "journeys": len(js),
            "config_success": sum(1 for j in js if j["skill"]["config_format"]["success"]),
            "config_registered": sum(1 for j in js if j["skill"]["config_format"]["registered"]),
            "date_success": sum(1 for j in js if j["skill"]["date_format"]["success"]),
            "date_registered": sum(1 for j in js if j["skill"]["date_format"]["registered"]),
            "date_routed_correct": sum(j["skill"]["date_format"]["routed_correct"] for j in js),
            "silent_failures": sum(1 for j in js for s in SKILLS if j["skill"][s]["silent_failure"]),
            "manipulation_ok": sum(1 for j in js if j["pools"]["config_format"]["manipulation_ok"]),
            "journeys_passed": sum(1 for j in js if j.get("pass")),
        }
    out["decision"] = decide(out)
    out["date_harm_flag"] = out["T"]["date_registered"] <= out["C"]["date_registered"] - 2
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep89_diverse")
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
            results_path.write_text(json.dumps(results, indent=1))
            print(f"[ep89] journey p{pair}{arm}: status={j['status']} pass={j.get('pass')} "
                  f"skill={ {s: (v['registered'], v['exact']) for s, v in j.get('skill', {}).items()} } {j['seconds']}s",
                  flush=True)
    results["summary"] = summarize(results["journeys"])
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results, indent=1))
    progress.update("all journeys done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
