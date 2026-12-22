"""Episode 94: can the core-managed lifecycle learn config_format when its pool can reach about 2,000 examples? (pre-registered
in ep94_data_volume_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM; no hosted model.

Ids 140-143. Per id, on one deterministic data stream (blocks are disjoint):
  arm L   5 seeds + 4,000 unlabeled real inputs (core labels them), first pool 100 (unchanged), core decides top-ups
  arm F   the same, first pool 2,000 (the existing n_amplify_target argument)
  Z1100/Z2  1,100 / 2,000 labeled examples, organ trained directly, no core in the loop (Ep93's train_direct)
Both lifecycle arms are Ep93's arm C otherwise (Ep91 oracle gate on 20 fresh generator queries, I1 card self-check).
Every gate round also logs, read-only, the organ's answers on E (120 fresh generator queries, disjoint from every block): the
outcome. Success = registered AND E accuracy >= 0.80 (Z: E accuracy >= 0.80).
Analysis: scripts/lifecycle_ep94_analyze.py.

    python scripts/lifecycle_ep94_volume_run.py --out runs/lifecycle_ep94_volume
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
from organism.loop.core_lifecycle import DEFAULT_AMPLIFY_N_TARGET, run_core_managed_acquisition  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.trainer import generate_answer, train  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (TRAIN_CONFIG, caps)
import lifecycle_ep88_fix_run as ep88  # noqa: E402  (oracle_items)
import lifecycle_ep90_valuediag_run as ep90  # noqa: E402  (instrument_amplify)
import lifecycle_ep93_ladder_run as ep93  # noqa: E402  (_draw, make_ladder_gate, train_direct)
import lifecycle_ep94_analyze as an94  # noqa: E402

SKILL = ep93.SKILL
IDS = [140, 141, 142, 143]  # fresh: unused by earlier episodes (120-123 reserved for Ep92, 130-133 were Ep93)
ARMS = ["L", "F"]
ORDERS = {140: ["L", "F"], 141: ["F", "L"], 142: ["L", "F"], 143: ["F", "L"]}
FIRST_POOL = {"L": DEFAULT_AMPLIFY_N_TARGET, "F": 2000}
N_SEEDS, N_INPUTS, N_EVAL, N_Z = 5, 4000, 120, 2000
Z_ARMS = {"Z1100": 1100, "Z2": 2000}  # Z1100 is the first 1,100 of Z2's examples
ACQ_CAP_S = ep86.ACQ_CAP_S
SESSION_DEADLINE_S = 5 * 3600  # ids not started by then are not run and not replaced


def blocks(id_: int) -> dict:
    """The deterministic, pairwise-disjoint data blocks for one id."""
    taken: set = set()
    stream = ep93._draw(SKILL, N_SEEDS + N_INPUTS, random.Random(f"{id_}:{SKILL}:ladder"), taken)
    seeds = [Example(q, a) for q, a in stream[:N_SEEDS]]
    inputs = [q for q, _a in stream[N_SEEDS:]]
    eval120 = [Example(q, a) for q, a in ep93._draw(SKILL, N_EVAL, random.Random(f"{id_}:{SKILL}:eval94"), taken)]
    z = [Example(q, a) for q, a in ep93._draw(SKILL, N_Z, random.Random(f"{id_}:{SKILL}:z"), taken)]
    return {"seeds": seeds, "inputs": inputs, "eval120": eval120, "z": z, "all_queries": set(taken)}


def lifecycle_trace(path) -> dict:
    """What the lifecycle did, from the cell's session log (best effort): the pool size each round trained on, the largest pool,
    organ sizes, every remediation choice, and every training run's epochs, stop reason and supervisor decisions."""
    out: dict = {"rounds": [], "remediation": [], "largest_pool": None, "fallbacks": []}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines() if path else []
    except OSError:
        lines = []
    pool = None
    for line in lines:
        r = json.loads(line)
        ev = r.get("event")
        if ev in ("amplify_outcome", "reamplify_fresh"):
            pool = r.get("n_examples")
        elif ev == "reamplify_merge":
            pool = r.get("n_after_merge")
        elif ev == "train_result":
            out["rounds"].append({"round": r.get("round"), "pool_size": pool, "organ_params": r.get("organ_target_params"),
                                  "epochs": r.get("epochs"), "steps": r.get("steps"), "stop_reason": r.get("stop_reason"),
                                  "best_val_loss": r.get("best_val_loss"), "train_seconds": r.get("wall_clock_seconds"),
                                  "supervisor": r.get("supervisor_log")})
        elif ev == "core_decision" and r.get("kind") == "remediation":
            out["remediation"].append(r.get("choice"))
        elif ev == "core_decision_fallback":
            out["fallbacks"].append({"kind": r.get("kind"), "round": r.get("round"), "fallback": r.get("fallback")})
        if pool is not None:
            out["largest_pool"] = max(out["largest_pool"] or 0, pool)
    return out


def run_id(id_: int, core, out: Path, progress, logger_for, device: str, acquire_fn=run_core_managed_acquisition,
           registry_cls=Registry, base_gate=check_registration_gate, gate_answer_fn=generate_answer, train_fn=train,
           now=time.time, cell_offset: int = 0, n_cells: int = 16, save=lambda: None, j: dict | None = None) -> dict:
    b = blocks(id_)
    j = {} if j is None else j
    j.update({"id": id_, "order": ORDERS[id_], "stages": {}, "z": {}})
    cell = [cell_offset]

    def next_cell(name: str) -> None:
        cell[0] += 1
        progress.start_cell(name, cell[0], n_cells)

    def learn(arm: str) -> None:
        name = f"config_format_id{id_}{arm}_learn"
        next_cell(name)
        t = now()
        seeds = b["seeds"]
        stage: dict = {"arm": arm, "first_pool_target": FIRST_POOL[arm], "seeds": [[e.query, e.answer] for e in seeds],
                       "rounds": [], "pool": [], "descriptions": [], "supply": []}
        exclude = b["all_queries"] | {e.query for e in seeds}
        gate_items = lambda s, v: ep88.oracle_items(SKILL, id_, exclude | {e.query for e in s} | {e.query for e in v})  # noqa: E731
        gate_fn = ep93.make_ladder_gate(gate_items, b["eval120"], stage["rounds"], base_gate=base_gate, answer_fn=gate_answer_fn)
        undo = ep90.instrument_amplify(core, stage["pool"])
        sup = InputSupply(b["inputs"])
        core.amplify_input_supply = sup
        core.amplify_value_fill = None
        core.amplify_diversity = None
        lg = logger_for(name)
        try:
            res = acquire_fn(core, registry_cls(cards_dir=out / "cards" / f"id{id_}{arm}"), seeds, SKILL, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, device=device, logger=lg,
                             n_amplify_target=FIRST_POOL[arm], hard_max_epochs=ep86.HARD_MAX_EPOCHS, gate_fn=gate_fn,
                             describe_fn=make_describe_fn(stage["descriptions"], logger=lg))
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
        stage["supply"] = sup.calls
        stage["trace"] = lifecycle_trace(getattr(lg, "path", None))
        stage["acq"]["seconds"] = round(now() - t, 1)
        j["stages"][arm] = stage
        save()
        progress.deadline = None
        progress.end_cell({"cell": name, "largest_pool": stage["trace"]["largest_pool"],
                           **{k: v for k, v in stage["acq"].items() if k != "traceback"}})

    for arm in ORDERS[id_]:
        learn(arm)

    # --- Z arms: organ trained directly on labeled examples, no core ---
    for z, n in Z_ARMS.items():
        name = f"config_format_id{id_}{z}_direct"
        next_cell(name)
        try:
            j["z"][z] = ep93.train_direct(b["z"][:n], b["eval120"], name, out, device, now=now, train_fn=train_fn,
                                          answer_fn=gate_answer_fn)
        except base.CellTimeout as exc:
            j["z"][z] = {"error": f"timeout: {exc}"}
        except Exception as exc:  # noqa: BLE001
            j["z"][z] = {"error": repr(exc), "traceback": traceback.format_exc()[-2000:]}
        save()
        progress.deadline = None
        progress.end_cell({"cell": name, "E_accuracy": j["z"][z].get("E_accuracy")})
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep94_volume")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = ACQ_CAP_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"ids": [], "started_at": t0, "acq_cap_s": ACQ_CAP_S, "orders": ORDERS, "first_pool": FIRST_POOL}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        per_id = len(ARMS) + len(Z_ARMS)
        n_cells = len(IDS) * per_id
        for k, id_ in enumerate(IDS):
            if time.time() - t0 > SESSION_DEADLINE_S:
                results["ids"].append({"id": id_, "status": "not_run", "reason": "session deadline"})
                continue
            tj = time.time()
            j: dict = {"id": id_, "status": "running"}
            results["ids"].append(j)  # listed from the start, so every finished cell is saved (and mirrored) at once
            try:
                run_id(id_, core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device,
                       cell_offset=k * per_id, n_cells=n_cells, save=save, j=j)
                j["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
            j["seconds"] = round(time.time() - tj, 1)
            save()
            print(f"[ep94] id {id_}: status={j['status']} {j['seconds']}s "
                  + " ".join(f"{a}={an94.stage_summary(s)}" for a, s in j.get("stages", {}).items())
                  + " " + " ".join(f"{z}={v.get('E_accuracy')}" for z, v in j.get("z", {}).items()), flush=True)
    results["summary"] = an94.summarize(results["ids"])
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    save()
    progress.update("all ids done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
