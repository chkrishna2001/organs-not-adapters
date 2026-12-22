"""Episode 86: end-to-end lifecycle journeys with the local frozen 7B core (pre-registered in
ep86_7b_end_to_end_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM; the
organ trainer shares the GPU. No hosted model anywhere.

One journey per replicate id (fresh empty registry), two skills learned in sequence, with the core
making every lifecycle decision it is given (`run_core_managed_acquisition`: organ size, data step /
remediation / give-up, training continue/stop/extend; the registration gate stays deterministic) and
the core doing the routing (`route_query`) and answer verification (`answer_with_organ`):

  1. route a date_format query with an empty registry            -> expect UNKNOWN (gap)
  2. learn date_format from 5 seeds (core-managed)               -> expect registered
  3. 5 fresh date_format probes: route + organ answer            -> expect organ date_format, exact answer
  4. route a config_format query (only date_format registered)   -> expect UNKNOWN (gap)
  5. learn config_format from 5 seeds (core-managed)             -> expect registered
  6. 5 fresh probes per skill with both organs: route + answer   -> expect the right organ, exact answer
  7. 5 out-of-scope queries                                      -> expect UNKNOWN
  8. persistence: new Registry object + empty organ cache, re-answer the probes -> identical answers

    python scripts/lifecycle_ep86_e2e_run.py --out runs/lifecycle_ep86_e2e
"""
from __future__ import annotations

import argparse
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
from organism.loop.core_lifecycle import run_core_managed_acquisition  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat: same plumbing)

SKILLS = ["date_format", "config_format"]  # learned in this order
REPLICATES = list(range(60, 64))  # fresh ids: none of 0-2, 10-17, 20-31, 40-43, 50-53, 900
K_SEEDS = 5
N_PROBES = 5
TRAIN_CONFIG = "organism/configs/training.yaml"
SESSION_BUDGET_S = 8.0 * 3600
ACQ_CAP_S = 25 * 60  # per learning stage (a stage over the cap is `timeout` = not registered)
HARD_MAX_EPOCHS = 150
OUT_OF_SCOPE = [
    "What is the capital of France?",
    "Write a haiku about autumn.",
    "Translate 'good morning' into Spanish.",
    "Solve 12 * 13.",
    "Summarize the plot of Hamlet in one sentence.",
]
# Pre-registered per-journey pass bar (see the pre-registration)
MIN_ROUTE_CORRECT = 9  # of 10 probes with both organs registered
MIN_EXACT = 8  # of 10 probes
JOURNEYS_NEEDED = 3  # of 4


def seeds_for(skill: str, rep: int) -> list[Example]:
    rng = random.Random(f"{rep}:{skill}:{K_SEEDS}")  # same formula as Ep80-85
    return [Example(q, a) for q, a in SKILL_GENERATORS[skill](K_SEEDS, rng)]


def probes_for(skill: str, rep: int, seeds: list[Example]) -> list[Example]:
    """Fresh (query, expected) pairs, never equal to a seed query, distinct from each other."""
    rng = random.Random(f"{rep}:{skill}:probe")
    taken = {e.query for e in seeds}
    out: list[Example] = []
    for q, a in SKILL_GENERATORS[skill](N_PROBES * 8, rng):
        if q not in taken:
            taken.add(q)
            out.append(Example(q, a))
        if len(out) == N_PROBES:
            break
    assert len(out) == N_PROBES, (skill, rep)
    return out


def journey_verdict(j: dict) -> tuple[bool, list[str]]:
    """Pre-registered per-journey pass bar, a pure function of the recorded journey dict."""
    why = []
    if not j.get("registered", {}).get("date_format"):
        why.append("date_format not registered")
    if not j.get("registered", {}).get("config_format"):
        why.append("config_format not registered")
    if j.get("gap_checks", {}).get("empty_registry_unknown") is not True:
        why.append("empty-registry query not UNKNOWN")
    if j.get("gap_checks", {}).get("second_skill_unknown_before_learning") is not True:
        why.append("unlearned-skill query not UNKNOWN")
    p = j.get("probes", [])
    if len(p) != 2 * N_PROBES:
        why.append("probes incomplete")
    else:
        if sum(1 for x in p if x["routed_organ"] == x["skill"]) < MIN_ROUTE_CORRECT:
            why.append(f"routing correct < {MIN_ROUTE_CORRECT}/10")
        if any(x["routed_organ"] not in (None, x["skill"]) for x in p):
            why.append("wrong-organ route")
        if sum(1 for x in p if x["exact"]) < MIN_EXACT:
            why.append(f"exact answers < {MIN_EXACT}/10")
    if j.get("out_of_scope_unknown") != len(OUT_OF_SCOPE):
        why.append("out-of-scope not all UNKNOWN")
    if j.get("persistence_identical") is not True:
        why.append("persistence answers differ")
    return (not why), why


def run_journey(rep: int, core, out: Path, progress, logger_for, device: str, acquire_fn=run_core_managed_acquisition,
                route_fn=route_query, answer_fn=answer_with_organ, registry_cls=Registry, now=time.time) -> dict:
    j: dict = {"replicate": rep, "registered": {}, "acq": {}, "gap_checks": {}, "probes": []}
    registry = registry_cls(cards_dir=out / "cards" / f"r{rep}")
    cache: dict = {}
    seeds = {s: seeds_for(s, rep) for s in SKILLS}
    probes = {s: probes_for(s, rep, seeds[s]) for s in SKILLS}

    def route(q):
        r = route_fn(q, registry, core)
        return r.organ, r.stage

    def answer(q, organ):
        card = registry.get(organ)
        a = answer_fn(q, card, cache, core, device=device)
        return {"answer": a.answer, "confidence": round(a.confidence, 4), "verified": a.verified}

    def learn(skill: str, idx: int) -> None:
        name = f"{skill}_r{rep}_learn"
        progress.start_cell(name, idx, len(REPLICATES) * len(SKILLS))
        lg = logger_for(name)
        t = now()
        try:
            res = acquire_fn(core, registry, seeds[skill], skill, TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, device=device, logger=lg,
                             hard_max_epochs=HARD_MAX_EPOCHS)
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
    # 3. probes with one organ is part of step 6 below; step 4 gap check for the unlearned skill
    organ, stage = route(probes["config_format"][0].query)
    j["gap_checks"]["second_skill_unknown_before_learning"] = organ is None
    j["gap_checks"]["second_skill_stage"] = stage
    # 5. learn config_format
    learn("config_format", 2)
    if not j["registered"]["config_format"]:
        j["aborted"] = "config_format not registered; journey stops"
        return j
    # 6. probes with both organs
    for skill in SKILLS:
        for p in probes[skill]:
            organ, stage = route(p.query)
            rec = {"skill": skill, "query": p.query, "expected": p.answer, "routed_organ": organ, "stage": stage}
            if organ is not None:
                rec.update(answer(p.query, organ))
                rec["exact"] = organ == skill and rec["verified"] and rec["answer"] == p.answer  # as handle_query would emit it
            else:
                rec.update(answer=None, verified=False, exact=False)
            j["probes"].append(rec)
    # 7. out-of-scope
    oos = [route(q) for q in OUT_OF_SCOPE]
    j["out_of_scope_unknown"] = sum(1 for o, _ in oos if o is None)
    j["out_of_scope_detail"] = [{"query": q, "organ": o, "stage": s} for q, (o, s) in zip(OUT_OF_SCOPE, oos)]
    # 8. persistence: fresh Registry + empty cache, re-answer 2 probes per skill
    registry2 = registry_cls(cards_dir=out / "cards" / f"r{rep}")
    cache2: dict = {}
    same = []
    for skill in SKILLS:
        for p in probes[skill][:2]:
            card = registry2.get(skill)
            a2 = answer_fn(p.query, card, cache2, core, device=device)
            first = next(x for x in j["probes"] if x["query"] == p.query)
            same.append(a2.answer == first["answer"])
    j["persistence_identical"] = all(same) and len(same) == 4
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep86_e2e")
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
                j["pass"], j["fail_reasons"] = journey_verdict(j)
            except Exception as exc:  # noqa: BLE001
                j = {"replicate": rep, "status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-3000:],
                     "pass": False}
            j["seconds"] = round(time.time() - tj, 1)
            results["journeys"].append(j)
            results_path.write_text(json.dumps(results, indent=1))
            print(f"[ep86] journey r{rep}: status={j['status']} pass={j.get('pass')} reasons={j.get('fail_reasons')} "
                  f"{j['seconds']}s", flush=True)
    done = [j for j in results["journeys"] if j.get("status") == "done"]
    results["summary"] = {"journeys_done": len(done), "journeys_passed": sum(1 for j in done if j["pass"]),
                          "bar": f">= {JOURNEYS_NEEDED} of {len(REPLICATES)} journeys pass"}
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results, indent=1))
    progress.update("all journeys done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
