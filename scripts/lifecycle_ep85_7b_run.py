"""Episode 85 arm-F screen with the local 7B core (pre-registered in ep85_7b_armF_screen_prereg_DRAFT.md).
Derived from lifecycle_ep80_run.py (same 7B/vLLM core plumbing, hooks, progress): only the B_fixed arm,
diagnosis option shuffle on, 4 skills, replicate ids 50-53, 25-minute cap. Original Ep80 docstring follows.

Episode 80: early-stop attribution (pre-registered in FINDINGS Episode 80). One
process, one verified core. Derived from lifecycle_ep79_run.py (same harness, hooks,
progress, cap).

Cells: smart_home x REPLICATES x ARMS. Each cell is a full live lifecycle from 5 seeds,
with the SAME seeds in both arms of a replicate:
  B_fixed:      organism.loop.orchestrator.run_acquisition_loop, unchanged rules for every
                decision (patience-20 early stop, ~1500 re-amplify target, 2M->5M ladder).
  A_core_stop:  the same call plus ONE change: the patience early stop is replaced by the
                frozen core's continue/stop/extend answer (make_training_supervisor, as in
                Ep79). Every other decision stays on the fixed rules.
Every supervisor call logs the core's raw answer, whether it was consumed, and what the
patience rule would have done at that point (`baseline_would`).

Progress is never silent: `[progress]` lines, progress.json, 60 s heartbeat. Per-cell cap
30 min for both arms (timeout = not registered); a cell that raises is `error` = INVALID,
reported, never replaced.

    python scripts/lifecycle_ep85_7b_run.py --out runs/lifecycle_ep85_7b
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

import organism.core.frozen_core as frozen_core_module  # noqa: E402
from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.loop.orchestrator import run_acquisition_loop  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs import trainer as trainer_module  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402

SKILLS = ["date_format", "citation_format", "structured_extraction", "config_format"]
REPLICATES = list(range(50, 54))  # fresh ids: none of 0-2, 10-17, 20-31, 40-43, 900
ARMS = ["B_fixed"]
K_SEEDS = 5
ORGAN_CONFIG = "organism/configs/organ_2m.yaml"
TRAIN_CONFIG = "organism/configs/training.yaml"
SESSION_BUDGET_S = 8.0 * 3600
CELL_CAP_S = 25 * 60  # uniform across all cells (pre-registered)
HEARTBEAT_S = 60
TRAIN_PRINT_EVERY_EVALS = 10


class CellTimeout(Exception):
    pass


class Progress:
    """Single source of 'what is happening now'; printed + written to progress.json."""

    def __init__(self, out: Path):
        self.path = out / "progress.json"
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.state = {"cell": None, "cell_index": 0, "n_cells": 0, "phase": "starting", "detail": {},
                      "cells_done": []}
        self.cell_t0 = time.time()
        self.deadline = None
        self.last_print = 0.0
        self.last_change = time.time()

    def _write(self) -> None:
        snap = {**self.state, "elapsed_s": round(time.time() - self.t0),
                "cell_elapsed_s": round(time.time() - self.cell_t0),
                "seconds_since_last_progress": round(time.time() - self.last_change), "updated_at": time.time()}
        self.path.write_text(json.dumps(snap, indent=1))
        return snap

    def line(self, force: bool = False) -> None:
        with self.lock:
            snap = self._write()
        if force or time.time() - self.last_print >= 1:
            self.last_print = time.time()
            print(f"[progress] {time.strftime('%H:%M:%S')} cell {snap['cell_index']}/{snap['n_cells']} {snap['cell']} "
                  f"| {snap['phase']} | {json.dumps(snap['detail'])} | cell {snap['cell_elapsed_s']}s, "
                  f"total {snap['elapsed_s']}s, last progress {snap['seconds_since_last_progress']}s ago", flush=True)

    def update(self, phase: str, force: bool = False, **detail) -> None:
        with self.lock:
            self.state["phase"], self.state["detail"] = phase, detail
            self.last_change = time.time()
        self.line(force=force)
        self.check_deadline()

    def start_cell(self, name: str, index: int, n: int) -> None:
        with self.lock:
            self.state.update(cell=name, cell_index=index, n_cells=n, phase="cell start", detail={})
            self.cell_t0 = self.last_change = time.time()
            self.deadline = self.cell_t0 + CELL_CAP_S
        self.line(force=True)

    def end_cell(self, summary: dict) -> None:
        with self.lock:
            self.state["cells_done"].append(summary)
            self.deadline = None
        self.update("cell done", force=True, **{k: summary.get(k) for k in ("status", "registered", "val_accuracy", "seconds")})

    def check_deadline(self) -> None:
        if self.deadline is not None and time.time() > self.deadline:
            raise CellTimeout(f"cell exceeded CELL_CAP_S={CELL_CAP_S}s")


def seeds_for(skill: str, replicate: int) -> list[Example]:
    # Same formula as scripts/acquire_cli.build_seeds(skill, k, seed=replicate).
    rng = random.Random(f"{replicate}:{skill}:{K_SEEDS}")
    return [Example(q, a) for q, a in SKILL_GENERATORS[skill](K_SEEDS, rng)]


def cells() -> list[tuple[str, int, str]]:
    # arm order alternates by replicate parity so wall-clock/session drift does not favour one arm
    return [(s, r, a) for r in REPLICATES for s in SKILLS for a in (ARMS if r % 2 == 0 else ARMS[::-1])]


class ProgressLogger(SessionLogger):
    """The cell's session JSONL, plus a progress line for every loop event."""

    def __init__(self, name, sessions_dir, progress: Progress):
        super().__init__(name, sessions_dir=sessions_dir)
        self.progress = progress

    def log(self, event: str, **fields) -> None:
        super().log(event, **fields)
        keep = {k: v for k, v in fields.items()
                if k in ("round", "passed", "seed_accuracy", "val_accuracy", "remediation", "kind", "choice",
                         "consumed", "baseline_would", "epochs", "best_val_loss", "stop_reason", "survival_rate",
                         "mode", "n_after_merge", "organ_params")}
        self.progress.update(f"event: {event}", force=True, **keep)


def install_hooks(core, progress: Progress) -> None:
    def amp(d: dict) -> None:
        progress.update("amplifying", **d)

    evals = {"n": 0}

    def train(d: dict) -> None:
        evals["n"] += 1
        if evals["n"] % TRAIN_PRINT_EVERY_EVALS == 0:
            progress.update("training organ", **{k: d[k] for k in ("step", "total_steps", "epoch", "val_loss", "best_val_loss")})
        else:
            progress.check_deadline()

    frozen_core_module.AMPLIFY_PROGRESS_HOOK = amp
    trainer_module.PROGRESS_HOOK = train
    orig_many = core.generate_many

    def generate_many(prompts_, temperature=0.0, max_new_tokens=256):
        progress.check_deadline()
        return orig_many(prompts_, temperature=temperature, max_new_tokens=max_new_tokens)

    core.generate_many = generate_many
    orig_one = core.generate

    def generate(prompt, temperature=0.0, max_new_tokens=256):
        progress.check_deadline()
        return orig_one(prompt, temperature=temperature, max_new_tokens=max_new_tokens)

    core.generate = generate


def heartbeat(progress: Progress, stop: threading.Event) -> None:
    while not stop.wait(HEARTBEAT_S):
        progress.line(force=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep85_7b")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    progress = Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"cells": [], "started_at": t0, "cell_cap_s": CELL_CAP_S}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    with verified_core(log=run_log.log) as core:
        install_hooks(core, progress)
        organ_device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        plan = cells()
        for idx, (skill, rep, arm) in enumerate(plan, 1):
            cell = {"skill": skill, "replicate": rep, "arm": arm}
            name = f"{skill}_r{rep}_{arm}"
            if time.time() - t0 > SESSION_BUDGET_S:
                cell.update(status="not_run", reason="session budget")
                results["cells"].append(cell)
                results_path.write_text(json.dumps(results, indent=1))
                progress.end_cell({"cell": name, **cell})
                continue
            progress.start_cell(name, idx, len(plan))
            logger = ProgressLogger(name, out / "sessions", progress)
            registry = Registry(cards_dir=out / "cards" / name)
            seeds = seeds_for(skill, rep)
            logger.log("cell_start", skill=skill, replicate=rep, arm=arm, seeds=[[e.query, e.answer] for e in seeds])
            tc = time.time()
            try:
                res = run_acquisition_loop(core, registry, ORGAN_CONFIG, TRAIN_CONFIG,
                                           checkpoints_root=out / "organs" / name, device=organ_device,
                                           logger=logger, seeds=seeds, skill_name=skill, auto_confirm_amplify=True,
                                           diagnosis_shuffle_seed=f"{rep}:{skill}")
                cell.update(status="done", registered=res.registered, reason=res.reason,
                            seed_accuracy=res.gate.seed_accuracy if res.gate else None,
                            val_accuracy=res.gate.val_accuracy if res.gate else None,
                            amplify_mode=res.amplify_mode)
            except CellTimeout as exc:
                cell.update(status="timeout", registered=False, reason=str(exc))
            except Exception as exc:  # noqa: BLE001
                cell.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
            cell["seconds"] = round(time.time() - tc, 1)
            progress.deadline = None
            logger.log("cell_end", **{k: v for k, v in cell.items() if k != "traceback"})
            results["cells"].append(cell)
            results_path.write_text(json.dumps(results, indent=1))
            progress.end_cell({"cell": name, **{k: v for k, v in cell.items() if k != "traceback"}})
            print(f"[ep85] {name}: {json.dumps({k: v for k, v in cell.items() if k != 'traceback'})}", flush=True)
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results, indent=1))
    progress.update("all cells done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
