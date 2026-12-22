"""Episode 93: how much user-supplied data does the core-managed lifecycle need for config_format? (pre-registered in
ep93_data_ladder_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM; no hosted model.

Ids 130-133. Per id, on one deterministic data stream (blocks are disjoint):
  date_format control   learned once with the Ep91 oracle gate (pipeline sanity; no routing)
  arm A  5 labeled seeds                                         gate: original AND >= 0.8 on 20 fresh generator queries (Ep88)
  arm B  20 labeled seeds (A's 5 are its first 5)                same gate
  arm C  5 seeds + 500 unlabeled real inputs (core labels them)  same gate        (core.amplify_input_supply)
  arm D  as C, gate: original AND >= 0.8 on the user's fixed 30 labeled validation examples (instead of the 20 generator queries)
  Z1/Z2  500 / 2,000 labeled examples, organ trained directly, no core in the loop (upper bound; organ size = BASELINE_SIZE)
Every gate round also logs, read-only, the organ's answers on E (120 fresh generator queries, disjoint from every block): the
outcome. Success = registered AND E accuracy >= 0.80 (Z: E accuracy >= 0.80).
Analysis: scripts/lifecycle_ep93_analyze.py.

    python scripts/lifecycle_ep93_ladder_run.py --out runs/lifecycle_ep93_ladder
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
from organism.loop.core_lifecycle import BASELINE_SIZE, MAX_TRAIN_WALL_CLOCK_S, run_core_managed_acquisition  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.model import TinyLM  # noqa: E402
from organism.organs.sizing import config_for_params  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402
from organism.organs.trainer import TrainConfig, generate_answer, seed_everything, train  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (seeds_for, probes_for, TRAIN_CONFIG, caps)
import lifecycle_ep88_fix_run as ep88  # noqa: E402  (oracle_items, make_oracle_gate)
import lifecycle_ep90_valuediag_run as ep90  # noqa: E402  (instrument_amplify)
import lifecycle_ep93_analyze as an93  # noqa: E402

SKILL = "config_format"
IDS = [130, 131, 132, 133]  # fresh: none of 0-2, 10-17, 20-31, 40-43, 50-53, 60-63, 70-73, 80-83, 90-93, 100-103, 110-113, 900 (120-123 reserved)
ARMS = ["A", "B", "C", "D"]
# Latin square over ids so a truncated session does not always lose the same arm
ORDERS = {130: ["A", "B", "C", "D"], 131: ["B", "C", "D", "A"], 132: ["C", "D", "A", "B"], 133: ["D", "A", "B", "C"]}
N_SEEDS_SMALL, N_SEEDS_LARGE, N_INPUTS, N_VAL, N_EVAL, N_Z = 5, 20, 500, 30, 120, 2000
Z_ARMS = {"Z1": 500, "Z2": 2000}
ACQ_CAP_S = ep86.ACQ_CAP_S
SESSION_DEADLINE_S = 7.5 * 3600  # ids not started by then are not run and not replaced


def _draw(skill: str, n: int, rng: random.Random, taken: set) -> list:
    out = []
    for q, a in SKILL_GENERATORS[skill](n * 3, rng):
        if q not in taken:
            taken.add(q)
            out.append((q, a))
        if len(out) == n:
            break
    assert len(out) == n, (skill, n)
    return out


def blocks(id_: int) -> dict:
    """The deterministic, pairwise-disjoint data blocks for one id."""
    taken: set = set()
    stream = _draw(SKILL, N_SEEDS_LARGE + N_INPUTS + N_VAL, random.Random(f"{id_}:{SKILL}:ladder"), taken)
    seeds20 = [Example(q, a) for q, a in stream[:N_SEEDS_LARGE]]
    inputs = [q for q, _a in stream[N_SEEDS_LARGE:N_SEEDS_LARGE + N_INPUTS]]
    val30 = [Example(q, a) for q, a in stream[N_SEEDS_LARGE + N_INPUTS:]]
    eval120 = [Example(q, a) for q, a in _draw(SKILL, N_EVAL, random.Random(f"{id_}:{SKILL}:eval93"), taken)]
    z = [Example(q, a) for q, a in _draw(SKILL, N_Z, random.Random(f"{id_}:{SKILL}:z"), taken)]
    return {"seeds20": seeds20, "seeds5": seeds20[:N_SEEDS_SMALL], "inputs": inputs, "val30": val30, "eval120": eval120,
            "z": z, "all_queries": set(taken)}


def make_ladder_gate(gate_items_fn, eval_items: list, round_sink: list, base_gate=check_registration_gate,
                     answer_fn=generate_answer):
    """gate_fn for run_core_managed_acquisition. Decision = the Ep88 oracle-gate formula: the original gate AND exact accuracy on
    the gate items >= its val threshold (A-C: 20 fresh generator queries as in Ep91; D: the user's 30 labeled examples).
    Read-only extra: the organ's answers on V (the pool val split) and E (120 fresh queries) every round."""
    cache: dict = {}

    def gate_fn(model, tokenizer, seeds, val_examples, device):
        g = base_gate(model, tokenizer, seeds, val_examples, device)
        if "items" not in cache:
            cache["items"] = gate_items_fn(seeds, val_examples)
        items = cache["items"]
        acc = sum(1 for e in items if answer_fn(model, tokenizer, e.query, device) == e.answer) / len(items)
        passed = bool(g.passed and acc >= g.val_accuracy_threshold)

        def ans(its):
            return [[e.query, e.answer, answer_fn(model, tokenizer, e.query, device)] for e in its]

        round_sink.append({"round": len(round_sink) + 1, "base_passed": bool(g.passed), "base_val_accuracy": g.val_accuracy,
                           "gate_items_accuracy": acc, "n_gate_items": len(items), "passed": passed,
                           "V": ans(val_examples), "E": ans(eval_items)})
        return dataclasses.replace(g, passed=passed, val_accuracy=min(g.val_accuracy, acc))

    return gate_fn


def organ_params_from_session(path: Path) -> list:
    """The organ sizes the core chose (train_result events in the cell's session log); best effort."""
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("event") == "train_result":
                out.append(r.get("organ_target_params"))
    except OSError:
        pass
    return out


def train_direct(examples: list, eval_items: list, name: str, out: Path, device: str, now=time.time,
                 train_fn=train, answer_fn=generate_answer) -> dict:
    """Z arm: train the organ on labeled examples with no core: BASELINE_SIZE, the lifecycle's training config and hard caps,
    no supervisor (fixed patience early stop), 10% of the examples held out for val."""
    t = now()
    cfg = TrainConfig.from_yaml(ep86.TRAIN_CONFIG)
    cfg.max_wall_clock_seconds = MAX_TRAIN_WALL_CLOCK_S
    seed_everything(cfg.seed)
    model, tok = TinyLM(config_for_params(BASELINE_SIZE)), ByteTokenizer()
    split = max(1, int(len(examples) * (1 - cfg.val_fraction)))
    tr = train_fn(model, tok, [(e.query, e.answer) for e in examples[:split]], [(e.query, e.answer) for e in examples[split:]],
                  cfg, out / "organs" / name, device=device, hard_max_epochs=ep86.HARD_MAX_EPOCHS)
    rows = [[e.query, e.answer, answer_fn(model, tok, e.query, device)] for e in eval_items]
    return {"n_examples": len(examples), "organ_params": tr.num_params, "epochs": tr.epochs_trained, "stop_reason": tr.stop_reason,
            "best_val_loss": tr.best_val_loss, "E": rows, "E_accuracy": sum(1 for _q, g, a in rows if a == g) / len(rows),
            "seconds": round(now() - t, 1)}


def run_id(id_: int, core, out: Path, progress, logger_for, device: str, acquire_fn=run_core_managed_acquisition,
           registry_cls=Registry, base_gate=check_registration_gate, gate_answer_fn=generate_answer, train_fn=train,
           now=time.time, cell_offset: int = 0, n_cells: int = 28) -> dict:
    b = blocks(id_)
    j: dict = {"id": id_, "order": ORDERS[id_], "stages": {}, "z": {}}
    eval_q = {e.query for e in b["eval120"]}
    cell = [cell_offset]

    def next_cell(name: str) -> None:
        cell[0] += 1
        progress.start_cell(name, cell[0], n_cells)

    # --- date_format control (Ep91 oracle gate, original seeds/probes of ep86's formula under this id) ---
    dseeds = ep86.seeds_for("date_format", id_)
    dprobes = ep86.probes_for("date_format", id_, dseeds)
    name = f"date_format_id{id_}_control"
    next_cell(name)
    t = now()
    sink: list = []
    gate_fn = ep88.make_oracle_gate("date_format", id_, {e.query for e in dseeds} | {p.query for p in dprobes}, sink,
                                    base_gate=base_gate, answer_fn=gate_answer_fn)
    try:
        res = acquire_fn(core, registry_cls(cards_dir=out / "cards" / f"id{id_}date"), dseeds, "date_format", ep86.TRAIN_CONFIG,
                         checkpoints_root=out / "organs" / name, device=device, logger=logger_for(name),
                         hard_max_epochs=ep86.HARD_MAX_EPOCHS, gate_fn=gate_fn)
        j["date_control"] = {"status": "done", "registered": bool(res.registered), "reason": res.reason, "mode": res.amplify_mode,
                             "oracle": sink}
    except base.CellTimeout as exc:
        j["date_control"] = {"status": "timeout", "registered": False, "reason": str(exc), "oracle": sink}
    except Exception as exc:  # noqa: BLE001
        j["date_control"] = {"status": "error", "registered": False, "error": repr(exc),
                             "traceback": traceback.format_exc()[-2000:], "oracle": sink}
    j["date_control"]["seconds"] = round(now() - t, 1)
    progress.deadline = None
    progress.end_cell({"cell": name, "registered": j["date_control"]["registered"]})

    # --- config_format arms ---
    def learn(arm: str) -> None:
        name = f"config_format_id{id_}{arm}_learn"
        next_cell(name)
        t = now()
        seeds = b["seeds20"] if arm == "B" else b["seeds5"]
        stage: dict = {"arm": arm, "seeds": [[e.query, e.answer] for e in seeds], "rounds": [], "pool": [], "descriptions": [],
                       "supply": []}
        exclude = b["all_queries"] | {e.query for e in seeds}
        if arm == "D":
            gate_items = lambda _s, _v: b["val30"]  # noqa: E731  (the user's fixed labeled validation examples)
        else:
            gate_items = lambda s, v: ep88.oracle_items(SKILL, id_, exclude | {e.query for e in s} | {e.query for e in v})  # noqa: E731
        gate_fn = make_ladder_gate(gate_items, b["eval120"], stage["rounds"], base_gate=base_gate, answer_fn=gate_answer_fn)
        undo = ep90.instrument_amplify(core, stage["pool"])
        sup = InputSupply(b["inputs"]) if arm in ("C", "D") else None
        core.amplify_input_supply = sup
        core.amplify_value_fill = None
        core.amplify_diversity = None
        lg = logger_for(name)
        try:
            res = acquire_fn(core, registry_cls(cards_dir=out / "cards" / f"id{id_}{arm}"), seeds, SKILL, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, device=device, logger=lg,
                             hard_max_epochs=ep86.HARD_MAX_EPOCHS, gate_fn=gate_fn,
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
        stage["supply"] = sup.calls if sup is not None else []
        stage["organ_params"] = organ_params_from_session(Path(getattr(lg, "path", "")) if getattr(lg, "path", None) else Path(""))
        stage["acq"]["seconds"] = round(now() - t, 1)
        j["stages"][arm] = stage
        progress.deadline = None
        progress.end_cell({"cell": name, **{k: v for k, v in stage["acq"].items() if k != "traceback"}})

    for arm in ORDERS[id_]:
        learn(arm)

    # --- Z arms: organ trained directly on labeled examples, no core ---
    for z, n in Z_ARMS.items():
        name = f"config_format_id{id_}{z}_direct"
        next_cell(name)
        try:
            j["z"][z] = train_direct(b["z"][:n], b["eval120"], name, out, device, now=now, train_fn=train_fn, answer_fn=gate_answer_fn)
        except base.CellTimeout as exc:
            j["z"][z] = {"error": f"timeout: {exc}"}
        except Exception as exc:  # noqa: BLE001
            j["z"][z] = {"error": repr(exc), "traceback": traceback.format_exc()[-2000:]}
        progress.deadline = None
        progress.end_cell({"cell": name, "E_accuracy": j["z"][z].get("E_accuracy")})
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep93_ladder")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = ACQ_CAP_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"ids": [], "started_at": t0, "acq_cap_s": ACQ_CAP_S, "orders": ORDERS}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        per_id = 1 + len(ARMS) + len(Z_ARMS)
        n_cells = len(IDS) * per_id
        for k, id_ in enumerate(IDS):
            if time.time() - t0 > SESSION_DEADLINE_S:
                results["ids"].append({"id": id_, "status": "not_run", "reason": "session deadline"})
                continue
            tj = time.time()
            try:
                j = run_id(id_, core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device,
                           cell_offset=k * per_id, n_cells=n_cells)
                j["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                j = {"id": id_, "status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            j["seconds"] = round(time.time() - tj, 1)
            results["ids"].append(j)
            results_path.write_text(json.dumps(results))
            print(f"[ep93] id {id_}: status={j['status']} {j['seconds']}s "
                  + " ".join(f"{a}={an93.stage_summary(s)}" for a, s in j.get("stages", {}).items())
                  + " " + " ".join(f"{z}={v.get('E_accuracy')}" for z, v in j.get("z", {}).items()), flush=True)
    results["summary"] = an93.summarize(results["ids"])
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results))
    progress.update("all ids done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
