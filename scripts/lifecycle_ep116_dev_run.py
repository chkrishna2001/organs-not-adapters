"""Ep116 DEVELOPMENT replay (never evidence): the real 7B, the guide and the case stage (scripts/lifecycle_ep116_run.py `StagedRun`)
with the SIMULATED user, on three THROWAWAY warehouse tasks (organism/eval/ep116_dev_tasks.py), to see how the core reads the new
prompts end to end and what breaks. Development-phase rules of docs/PROJECT_STATE.md apply: interfaces and parsers may be fixed
and the run repeated; prompts and the guide are never reworded to steer the core; nothing here is a result.

What differs from the company-task run, and nothing else: the three throwaway tasks and this run's time plan (the whole kernel is
capped at two GPU hours): task time (the stage is not counted), one full training at most, no new task after, nothing runs past; see
the constants below. Gate defaults are Ep115's (30 + 30, kept-back answers separate).

    python scripts/lifecycle_ep116_dev_run.py --out runs/lifecycle_ep116dev           # on the kernel (vLLM 7B, GPU)
    python scripts/lifecycle_ep116_dev_run.py --dry-check                             # offline: blocks, simulated users, settings
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.eval import company_tasks as ct  # noqa: E402
from organism.eval import ep116_dev_tasks as dev  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep106_run as k106  # noqa: E402
import lifecycle_ep108_run as k108  # noqa: E402
import lifecycle_ep115_run as k115  # noqa: E402
import lifecycle_ep116_run as k116  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402

EP = "ep116dev"
LEARN_ID = 365                                   # fresh (Ep116's own is 360)
# The first replay (2026-12-16, two runs) used about 1.5 GPU hours. The second was approved with about 2.5 hours in all: run 3 below,
# then run 4, shorter, after interface fixes (run 3 took 24 / 8 / 58 / 82 minutes). A task here has more time than in run 2: the core can now go back to the user.
TASK_TIME_S = 20 * 60                            # per task, the stated and the enforced time (the case stage is not counted)
TRAIN_CAP_S = 8 * 60                             # one full training, shown to the core
NO_NEW_TASK_AFTER_S = 32 * 60                    # of the session (after the zero-shot test)
HARD_END_S = 58 * 60                             # nothing runs past this; the kernel's own limit is 70 minutes with its set-up


class DevRun(k116.StagedRun):
    """StagedRun with live progress during the case stage (which runs before a task's cell starts)."""

    def run_stage(self, skill: str, d: dict):
        calls = {"n": 0}
        orig = self.core.generate
        self.progress.update(f"case stage: {skill}", force=True, core_calls=0)

        def counting(prompt, temperature=0.0, max_new_tokens=256):
            calls["n"] += 1
            self.progress.update(f"case stage: {skill}", core_calls=calls["n"])
            return orig(prompt, temperature=temperature, max_new_tokens=max_new_tokens)

        self.core.generate = counting
        try:
            return super().run_stage(skill, d)
        finally:
            self.core.generate = orig
            self.progress.update(f"case stage done: {skill}", force=True, core_calls=calls["n"])


def configure() -> None:
    k116.EP, k116.LEARN_ID = EP, LEARN_ID
    k115.TASK_TIME_S = TASK_TIME_S
    k106.TRAIN_CAP_S = TRAIN_CAP_S
    k106.NO_NEW_TASK_AFTER_S = NO_NEW_TASK_AFTER_S
    k116.configure(order=list(dev.ORDER))
    k108.Run = DevRun
    ct.TASKS.update(dev.TASKS)                   # the analysis reads task kinds from the company tasks' table


def run_replay(core, out: Path, progress, logger_for, device: str, results: dict, save, ledger, check_core=None, **kw) -> None:
    k108.session(core, ledger, out, progress, logger_for, device, results, save, tasks=dict(dev.TASKS), order=list(dev.ORDER),
                 hard_end_s=HARD_END_S, check_core=check_core, **kw)


def dry_check() -> int:
    """Offline, no model: every task's blocks, the simulated user on each, and the time settings."""
    configure()
    from organism.eval.simulated_user import SimulatedUser

    for name, task in dev.TASKS.items():
        d = m100.blocks(LEARN_ID, task)
        user = SimulatedUser(task, d, set(), tag="dry")
        first = k116.first_examples(user)
        print(name, task.kind, "inputs", len(d["inputs"]), "first examples", first[:2], "gate", len(d["user_val"]), len(d["gate_eval"]))
    print("time plan:", {"task_s": k106.SKILL_BUDGET_S, "learn_cap_s": k106.LEARN_CAP_S, "train_cap_s": k106.TRAIN_CAP_S,
                         "no_new_task_after_s": k106.NO_NEW_TASK_AFTER_S, "hard_end_s": HARD_END_S})
    assert k108.Run is DevRun and list(ct.ORDERS[LEARN_ID]) == dev.ORDER
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep116dev")
    ap.add_argument("--dry-check", action="store_true")
    args = ap.parse_args()
    if args.dry_check:
        return dry_check()
    from organism.core.core_config import verified_core

    configure()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    results: dict = {"mode": "development", "NOT_EVIDENCE": True, "ids": [], "started_at": time.time(), "weights_verified_after": False,
                     "core_key": os.environ.get("ORGANISM_CORE_MODEL"), "skill_budget_s": k106.SKILL_BUDGET_S,
                     "learn_cap_s": k106.LEARN_CAP_S, "train_cap_s": k106.TRAIN_CAP_S, "hard_end_s": HARD_END_S,
                     "no_new_task_after_s": k106.NO_NEW_TASK_AFTER_S, "order": dev.ORDER,
                     "tasks": {n: t.kind for n, t in dev.TASKS.items()}}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results, default=str))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        k115.count_calls(core)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        assert device == "cuda", "organs must train on the GPU"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        ledger = k115.LocalLedger(1e9, 0.0, out / "ledger.json")
        try:
            run_replay(core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device, results, save,
                       ledger, check_core=core.assert_weights_unchanged)
        except Exception as exc:  # noqa: BLE001 -- what finished stays readable: the weights are still checked below
            results["session_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            print(f"[{EP}] session error: {exc!r}", flush=True)
        progress.deadline = None
        ledger.close()
        results["ledger"], results["model_calls"] = ledger.snapshot(), core.call_count
    results["weights_verified_after"] = True
    try:
        import lifecycle_ep115_analyze as an115

        results["summary"] = an115.summarize(results)
        print(f"[{EP}] rows: {[(r['task'], r['outcome']) for r in results['summary']['runs']]}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- the analysis is run again on the pulled evidence
        results["summary_error"] = repr(exc)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
