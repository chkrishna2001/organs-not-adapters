"""Episode 88: fix-and-retest of the Ep86 journey on the local 7B (pre-registered in
ep88_fix_retest_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM; no hosted model.

The Ep86 journey (gap -> learn date_format -> gap -> learn config_format -> route/answer probes -> out-of-scope ->
reload), same skills, same per-journey bar, with two interventions:
  I1  card-description self-check (organism.loop.card_selfcheck): the production match prompt must say YES to
      each of the user's 5 seed queries against the draft card, else the description is regenerated with
      worked-example feedback (3 attempts); passed to the acquisition as the opt-in `describe_fn`.
  I2  oracle gate (experimental instrument; real users have no task generator): the registration gate is wrapped
      (`gate_fn`; gate.py unchanged) so an organ registers only if the original gate passes AND it scores at
      least the val threshold on 20 fresh queries from the true task generator. Oracle failures are NOT exposed
      to remediation (the returned failed-example lists hold amplified-val failures only).
Also: raw match outputs for every probe and registered card, and a persistence check that only uses routed probes.

    python scripts/lifecycle_ep88_fix_run.py --out runs/lifecycle_ep88_fix
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.loop.card_selfcheck import make_describe_fn  # noqa: E402
from organism.loop.core_lifecycle import run_core_managed_acquisition  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.trainer import generate_answer  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (seeds_for, probes_for, OUT_OF_SCOPE, journey_verdict, caps)
from lifecycle_ep87_diag_run import match_raw  # noqa: E402

SKILLS = ep86.SKILLS  # date_format, then config_format
REPLICATES = list(range(80, 84))  # fresh ids: none of 0-2, 10-17, 20-31, 40-43, 50-53, 60-63, 70-73, 900
ORACLE_N = 20
SILENT_FAILURE_BELOW = 3  # of the skill's 5 final probes
ACQ_CAP_S = ep86.ACQ_CAP_S
SESSION_BUDGET_S = ep86.SESSION_BUDGET_S


def oracle_items(skill: str, rep: int, exclude: set[str]) -> list[Example]:
    """20 fresh queries from the true task generator, never equal to an excluded query."""
    rng = random.Random(f"{rep}:{skill}:gate20")
    taken = set(exclude)
    out: list[Example] = []
    for q, a in SKILL_GENERATORS[skill](ORACLE_N * 10, rng):
        if q not in taken:
            taken.add(q)
            out.append(Example(q, a))
        if len(out) == ORACLE_N:
            break
    assert len(out) == ORACLE_N, (skill, rep)
    return out


def make_oracle_gate(skill: str, rep: int, exclude: set[str], sink: list, base_gate=check_registration_gate,
                     answer_fn=generate_answer):
    """gate_fn for run_core_managed_acquisition: original gate AND >= its val threshold on the oracle set.
    The oracle set is drawn once (first call), excluding seeds, probes and that round's val queries."""
    cache: dict = {}

    def gate_fn(model, tokenizer, seeds, val_examples, device):
        g = base_gate(model, tokenizer, seeds, val_examples, device)
        if "items" not in cache:
            cache["items"] = oracle_items(skill, rep, set(exclude) | {e.query for e in seeds}
                                          | {e.query for e in val_examples})
        items = cache["items"]
        acc = sum(1 for e in items if answer_fn(model, tokenizer, e.query, device) == e.answer) / len(items)
        passed = bool(g.passed and acc >= g.val_accuracy_threshold)
        sink.append({"round": len(sink) + 1, "base_passed": bool(g.passed), "base_val_accuracy": g.val_accuracy,
                     "oracle_accuracy": acc, "passed": passed})
        # failed-example lists are left as the base gate's (amplified-val failures only): oracle items never
        # reach remediation or training.
        return dataclasses.replace(g, passed=passed, val_accuracy=min(g.val_accuracy, acc))

    gate_fn.items = lambda: cache.get("items", [])
    return gate_fn


def run_journey(rep: int, core, out: Path, progress, logger_for, device: str, acquire_fn=run_core_managed_acquisition,
                route_fn=route_query, answer_fn=answer_with_organ, registry_cls=Registry, raw_fn=match_raw,
                now=time.time) -> dict:
    j: dict = {"replicate": rep, "registered": {}, "acq": {}, "gap_checks": {}, "probes": [], "descriptions": [],
               "oracle": {}}
    registry = registry_cls(cards_dir=out / "cards" / f"r{rep}")
    cache: dict = {}
    seeds = {s: ep86.seeds_for(s, rep) for s in SKILLS}
    probes = {s: ep86.probes_for(s, rep, seeds[s]) for s in SKILLS}
    probe_queries = {p.query for s in SKILLS for p in probes[s]}

    def route(q):
        r = route_fn(q, registry, core)
        return r.organ, r.stage

    def answer(q, organ):
        a = answer_fn(q, registry.get(organ), cache, core, device=device)
        return {"answer": a.answer, "confidence": round(a.confidence, 4), "verified": a.verified}

    def learn(skill: str, idx: int) -> None:
        name = f"{skill}_r{rep}_learn"
        progress.start_cell(name, idx, len(REPLICATES) * len(SKILLS))
        lg = logger_for(name)
        t = now()
        oracle_sink: list = []
        desc_sink: list = []
        gate_fn = make_oracle_gate(skill, rep, {e.query for e in seeds[skill]} | probe_queries, oracle_sink)
        try:
            res = acquire_fn(core, registry, seeds[skill], skill, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, device=device, logger=lg,
                             hard_max_epochs=ep86.HARD_MAX_EPOCHS, gate_fn=gate_fn,
                             describe_fn=make_describe_fn(desc_sink, logger=lg))
            j["registered"][skill] = bool(res.registered)
            j["acq"][skill] = {"status": "done", "reason": res.reason, "mode": res.amplify_mode,
                               "seed_accuracy": res.gate.seed_accuracy if res.gate else None,
                               "val_accuracy": res.gate.val_accuracy if res.gate else None}
            train_q = {e.query for e in (getattr(res, "train_examples", None) or [])}
            j["oracle"][skill] = {"rounds": oracle_sink,
                                  "items_in_train": (sum(1 for e in gate_fn.items() if e.query in train_q)
                                                     if train_q else None)}
        except base.CellTimeout as exc:
            j["registered"][skill] = False
            j["acq"][skill] = {"status": "timeout", "reason": str(exc)}
            j["oracle"][skill] = {"rounds": oracle_sink, "items_in_train": None}
        except Exception as exc:  # noqa: BLE001
            j["registered"][skill] = False
            j["acq"][skill] = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-2500:]}
            j["oracle"][skill] = {"rounds": oracle_sink, "items_in_train": None}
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
    if not j["registered"]["date_format"]:
        j["aborted"] = "date_format not registered; journey stops (second skill not attempted)"
        return j
    # 3. gap for the unlearned skill
    organ, stage = route(probes["config_format"][0].query)
    j["gap_checks"]["second_skill_unknown_before_learning"] = organ is None
    j["gap_checks"]["second_skill_stage"] = stage
    # 4. learn config_format
    learn("config_format", 2)
    if not j["registered"]["config_format"]:
        j["aborted"] = "config_format not registered; journey stops"
        return j
    # 5. probes with both organs, raw per-card match outputs logged
    cards = {sk: registry.get(sk).to_dict() for sk in SKILLS}
    for skill in SKILLS:
        for p in probes[skill]:
            organ, stage = route(p.query)
            rec = {"skill": skill, "query": p.query, "expected": p.answer, "routed_organ": organ, "stage": stage,
                   "raw_match": {sk: raw_fn(core, p.query, cards[sk]) for sk in SKILLS}}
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
    # 7. persistence (fixed): the first 2 routed+verified probes per skill, answered again from a new Registry
    #    and an empty organ cache. Fewer than 2 qualifying probes for a skill = not measurable = failed.
    registry2 = registry_cls(cards_dir=out / "cards" / f"r{rep}")
    cache2: dict = {}
    same, measurable = [], True
    for skill in SKILLS:
        usable = [x for x in j["probes"] if x["skill"] == skill and x["routed_organ"] == skill and x["verified"]
                  and x["answer"] is not None][:2]
        if len(usable) < 2:
            measurable = False
        for x in usable:
            a2 = answer_fn(x["query"], registry2.get(skill), cache2, core, device=device)
            same.append(a2.answer == x["answer"])
    j["persistence_measurable"] = measurable
    j["persistence_identical"] = bool(measurable and all(same) and len(same) == 4)
    # secondary outcomes
    j["date_routed_correct"] = sum(1 for x in j["probes"] if x["skill"] == "date_format" and x["routed_organ"] == "date_format")
    j["silent_failures"] = [s for s in SKILLS if j["registered"].get(s) and
                            sum(1 for x in j["probes"] if x["skill"] == s and x["exact"]) < SILENT_FAILURE_BELOW]
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep88_fix")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = ACQ_CAP_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"journeys": [], "started_at": t0, "acq_cap_s": ACQ_CAP_S}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        for rep in REPLICATES:
            if time.time() - t0 > SESSION_BUDGET_S:
                results["journeys"].append({"replicate": rep, "status": "not_run", "reason": "session budget"})
                continue
            tj = time.time()
            try:
                j = run_journey(rep, core, out, progress,
                                lambda n: base.ProgressLogger(n, out / "sessions", progress), device)
                j["status"] = "done"
                j["pass"], j["fail_reasons"] = ep86.journey_verdict(j)
            except Exception as exc:  # noqa: BLE001
                j = {"replicate": rep, "status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-3000:],
                     "pass": False}
            j["seconds"] = round(time.time() - tj, 1)
            results["journeys"].append(j)
            results_path.write_text(json.dumps(results, indent=1))
            print(f"[ep88] journey r{rep}: status={j['status']} pass={j.get('pass')} reasons={j.get('fail_reasons')} "
                  f"{j['seconds']}s", flush=True)
    done = [j for j in results["journeys"] if j.get("status") == "done"]
    results["summary"] = {"journeys_done": len(done), "journeys_passed": sum(1 for j in done if j["pass"]),
                          "bar": f">= {ep86.JOURNEYS_NEEDED} of {len(REPLICATES)} journeys pass"}
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results, indent=1))
    progress.update("all journeys done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
