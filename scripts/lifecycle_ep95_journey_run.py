"""Episode 95: one end-to-end journey in which the core decides the data volume, training settings and the rest of the
lifecycle (pre-registered in ep95_core_decides_journey_prereg_DRAFT.md). One process, one hash-verified
Qwen2.5-7B-Instruct on vLLM; no hosted model; no organ trained outside the core-decided lifecycle.

Ids 150-153. Per id, one fresh registry:
  1. route a date query with an empty registry            -> expect UNKNOWN
  2. learn date_format (core-decided)
  3. route a config query before config_format is learned -> expect UNKNOWN
  4. learn config_format (core-decided)
  5. 20 fresh probes per skill through route_query + answer_with_organ, and 5 out-of-scope queries
  6. new Registry object + empty organ cache: re-answer all 40 probes
The simulated user supplies per skill 5 labeled seeds, 4,000 unlabeled inputs and 30 labeled validation examples (all
disjoint). 120 further examples (E) measure the organ read-only. Analysis: scripts/lifecycle_ep95_analyze.py.

    python scripts/lifecycle_ep95_journey_run.py --out runs/lifecycle_ep95_journey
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
from organism.loop.card_selfcheck import make_describe_fn  # noqa: E402
from organism.loop.core_decided import make_user_validation_gate, run_core_decided_acquisition  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.trainer import generate_answer, train  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (OUT_OF_SCOPE, TRAIN_CONFIG)
import lifecycle_ep87_diag_run as ep87  # noqa: E402  (match_raw)
import lifecycle_ep90_valuediag_run as ep90  # noqa: E402  (instrument_amplify)
import lifecycle_ep93_ladder_run as ep93  # noqa: E402  (_draw)
import lifecycle_ep95_analyze as an95  # noqa: E402

SKILLS = ["date_format", "config_format"]  # learned in this order
IDS = [150, 151, 152, 153]  # fresh: unused by earlier episodes (120-123 reserved for Ep92)
N_SEEDS, N_INPUTS, N_USER_VAL, N_EVAL, N_PROBES = 5, 4000, 30, 120, 20
SKILL_BUDGET_S = 40 * 60
SESSION_DEADLINE_S = 7 * 3600  # ids not started by then are not run and not replaced


def blocks(id_: int, skill: str) -> dict:
    """The deterministic, pairwise-disjoint data blocks for one id and skill."""
    taken: set = set()
    stream = ep93._draw(skill, N_SEEDS + N_INPUTS + N_USER_VAL, random.Random(f"{id_}:{skill}:ep95"), taken)
    rest = stream[N_SEEDS + N_INPUTS:]
    eval_ = ep93._draw(skill, N_EVAL, random.Random(f"{id_}:{skill}:eval95"), taken)
    probes = ep93._draw(skill, N_PROBES, random.Random(f"{id_}:{skill}:probe95"), taken)

    def ex(pairs):
        return [Example(q, a) for q, a in pairs]

    return {"seeds": ex(stream[:N_SEEDS]), "inputs": [q for q, _a in stream[N_SEEDS:N_SEEDS + N_INPUTS]],
            "truth": dict(stream[N_SEEDS:N_SEEDS + N_INPUTS]),  # read-only label audit; never given to the run
            "user_val": ex(rest), "eval120": ex(eval_), "probes": ex(probes), "all_queries": set(taken)}


def trace(path) -> dict:
    """What the core decided and what the lifecycle did, from the cell's session log."""
    out: dict = {"decisions": [], "trainings": [], "no_decision": None, "selfcheck": [], "amplify": []}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines() if path else []
    except OSError:
        lines = []
    for line in lines:
        r = json.loads(line)
        ev = r.get("event")
        if ev == "core_decision":
            out["decisions"].append({k: r.get(k) for k in ("kind", "round", "raw_output", "choice", "consumed", "low", "high")})
        elif ev == "train_result":
            out["trainings"].append({k: r.get(k) for k in ("round", "organ_target_params", "settings", "pool_size", "epochs",
                                                           "steps", "stop_reason", "best_val_loss", "wall_clock_seconds", "seed",
                                                           "supervisor_log")})
        elif ev == "no_decision":
            out["no_decision"] = {"kind": r.get("kind"), "raw_output": r.get("raw_output")}
        elif ev == "card_selfcheck":
            out["selfcheck"].append({k: r.get(k) for k in ("attempt", "yes", "n", "description")})
        elif ev in ("amplify_outcome", "reamplify_merge", "reamplify_fresh"):
            out["amplify"].append({k: v for k, v in r.items() if k not in ("session_id", "ts")})
    return out


def label_audit(supply_calls: list, truth: dict) -> dict:
    offered = accepted = accepted_correct = 0
    for call in supply_calls:
        for q, label, ok in call.get("labeled", []):
            offered += 1
            accepted += bool(ok)
            accepted_correct += bool(ok) and label == truth.get(q)
    return {"offered": offered, "accepted": accepted, "accepted_correct": accepted_correct}


def run_id(id_: int, core, out: Path, progress, logger_for, device: str, acquire_fn=run_core_decided_acquisition,
           route_fn=route_query, answer_fn=answer_with_organ, match_fn=ep87.match_raw, registry_cls=Registry,
           base_gate=check_registration_gate, gate_answer_fn=generate_answer, train_fn=train, now=time.time,
           cell_offset: int = 0, n_cells: int = 12, save=lambda: None, j: dict | None = None) -> dict:
    b = {s: blocks(id_, s) for s in SKILLS}
    j = {} if j is None else j
    j.update({"id": id_, "menu_shift": id_ % 4, "gap_checks": {}, "stages": {}, "probes": [], "oos": [], "persistence": []})
    cards_dir = out / "cards" / f"id{id_}"
    registry = registry_cls(cards_dir=cards_dir)
    cell = [cell_offset]

    def next_cell(name: str) -> None:
        cell[0] += 1
        progress.start_cell(name, cell[0], n_cells)

    def learn(skill: str) -> None:
        name = f"{skill}_id{id_}_learn"
        next_cell(name)
        t = now()
        d = b[skill]
        stage: dict = {"seeds": [[e.query, e.answer] for e in d["seeds"]], "rounds": [], "pool": [], "descriptions": [],
                       "supply": [], "held_out_queries": [e.query for e in d["user_val"] + d["eval120"] + d["probes"]]}
        j["stages"][skill] = stage
        gate_fn = make_user_validation_gate(d["user_val"], d["eval120"], stage["rounds"], base_gate=base_gate,
                                            answer_fn=gate_answer_fn)
        undo = ep90.instrument_amplify(core, stage["pool"])
        sup = InputSupply(d["inputs"])
        core.amplify_input_supply = sup
        core.amplify_value_fill = None
        core.amplify_diversity = None
        lg = logger_for(name)
        try:
            res = acquire_fn(core, registry, d["seeds"], skill, sup, gate_fn, N_USER_VAL, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, deadline=t + SKILL_BUDGET_S, menu_shift=id_ % 4,
                             device=device, logger=lg, describe_fn=make_describe_fn(stage["descriptions"], logger=lg),
                             now=now, train_fn=train_fn)
            stage["registered"] = bool(res.registered)
            stage["acq"] = {"status": "done", "reason": res.reason, "mode": res.amplify_mode,
                            "seed_accuracy": res.gate.seed_accuracy if res.gate else None,
                            "val_accuracy": res.gate.val_accuracy if res.gate else None}
        except base.CellTimeout as exc:
            stage["registered"], stage["acq"] = False, {"status": "timeout", "reason": str(exc)}
        except Exception as exc:  # noqa: BLE001
            stage["registered"] = False
            stage["acq"] = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-2500:]}
        finally:
            undo()
            core.amplify_input_supply = None
        progress.deadline = None
        stage["supply"] = sup.calls
        stage["label_audit"] = label_audit(sup.calls, d["truth"])
        stage["trace"] = trace(getattr(lg, "path", None))
        stage["acq"]["seconds"] = round(now() - t, 1)
        save()
        progress.end_cell({"cell": name, "registered": stage["registered"],
                           **{k: v for k, v in stage["acq"].items() if k != "traceback"}})

    def gap(key: str, skill: str) -> None:
        r = route_fn(b[skill]["probes"][0].query, registry, core)
        j["gap_checks"][key] = {"query": b[skill]["probes"][0].query, "organ": r.organ, "stage": r.stage}

    def ask(query: str, reg, cache: dict) -> dict:
        """The production path: route, then the organ answers and must pass the confidence floor and the core's verify."""
        r = route_fn(query, reg, core)
        rec = {"routed_organ": r.organ, "stage": r.stage, "answer": None, "confidence": None, "verified": False}
        if r.organ is not None:
            a = answer_fn(query, reg.get(r.organ), cache, core, device=device)
            rec.update(answer=a.answer, confidence=round(a.confidence, 4), verified=bool(a.verified))
        return rec

    gap("empty_registry", "date_format")
    learn("date_format")
    gap("before_config", "config_format")
    j["gap_checks"]["before_config"]["date_registered"] = j["stages"]["date_format"]["registered"]
    learn("config_format")

    name = f"probes_id{id_}"
    next_cell(name)
    try:
        cache: dict = {}
        cards = registry.list()
        j["cards"] = [c.to_dict() for c in cards]
        for skill in SKILLS:
            for p in b[skill]["probes"]:
                rec = {"skill": skill, "query": p.query, "expected": p.answer, **ask(p.query, registry, cache)}
                rec["exact"] = rec["routed_organ"] == skill and rec["verified"] and rec["answer"] == p.answer
                rec["matches"] = {c.name: match_fn(core, p.query, c.to_dict())["raw"] for c in cards}
                j["probes"].append(rec)
                progress.update("probing", done=len(j["probes"]))
        for q in ep86.OUT_OF_SCOPE:
            r = route_fn(q, registry, core)
            j["oos"].append({"query": q, "organ": r.organ, "stage": r.stage})
        registry2, cache2 = registry_cls(cards_dir=cards_dir), {}
        for first in j["probes"]:
            again = ask(first["query"], registry2, cache2)
            j["persistence"].append(all(again[k] == first[k] for k in ("routed_organ", "answer", "verified")))
        j["probe_status"] = "done"
    except base.CellTimeout as exc:
        j["probe_status"] = f"timeout: {exc}"
    except Exception as exc:  # noqa: BLE001
        j["probe_status"] = f"error: {exc!r}"
        j["probe_traceback"] = traceback.format_exc()[-2500:]
    progress.deadline = None
    save()
    progress.end_cell({"cell": name, "status": j["probe_status"]})
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep95_journey")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = SKILL_BUDGET_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"ids": [], "started_at": t0, "skill_budget_s": SKILL_BUDGET_S, "weights_verified_after": False}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        per_id = len(SKILLS) + 1
        for k, id_ in enumerate(IDS):
            if time.time() - t0 > SESSION_DEADLINE_S:
                results["ids"].append({"id": id_, "status": "not_run", "reason": "session deadline"})
                continue
            tj = time.time()
            j: dict = {"id": id_, "status": "running"}
            results["ids"].append(j)  # listed from the start, so every finished cell is saved (and mirrored) at once
            try:
                run_id(id_, core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device,
                       cell_offset=k * per_id, n_cells=len(IDS) * per_id, save=save, j=j)
                j["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
            j["seconds"] = round(time.time() - tj, 1)
            save()
            print(f"[ep95] id {id_}: status={j['status']} {j['seconds']}s "
                  + " ".join(f"{s}:registered={v.get('registered')}" for s, v in j.get("stages", {}).items())
                  + f" exact={sum(1 for p in j.get('probes', []) if p.get('exact'))}/{len(j.get('probes', []))}", flush=True)
    results["weights_verified_after"] = True
    results["summary"] = an95.summarize(results["ids"], True)
    results["finished_at"] = time.time()
    save()
    progress.update("all ids done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
