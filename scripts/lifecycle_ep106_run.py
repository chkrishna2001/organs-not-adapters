"""Episode 106: nine unseen tasks, each learned through the core-driven experiment loop (pre-registered in
ep106_experiment_loop_prereg_DRAFT.md). One process, the hash-verified 7B on vLLM.

Zero-shot, then run 260: each task learned (the Ep105 learning path with organism/loop/experiment_loop.py in place of
the recipe tool: after the first labelling and its label review the core picks, turn by turn, trials, more labels, a
label check, a full training or stop), certified and audited in turn on one registry. No population stage.

Fixed code only measures, executes and judges (the registration gate and the user's held-out checks).

    python scripts/lifecycle_ep106_run.py --out runs/lifecycle_ep106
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

from organism.core.core_config import verified_core  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop import experiment_loop as ex  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep103_journey_run as m103  # noqa: E402
import lifecycle_ep104_journey_run as m104  # noqa: E402
import lifecycle_ep105_run as k105  # noqa: E402

EP = "ep106"
LEARN_ID = 260                 # fresh: unused by earlier episodes and development tests
PROBE_ID = 799                 # unused (no probe); set so that nothing falls back to an earlier episode's id

SKILL_BUDGET_S = 40 * 60       # the time budget per task shown to the core (as Ep99-105)
TRAIN_CAP_S = 30 * 60          # code stops a full training after this; shown to the core (as Ep99-105)
LEARN_CAP_S = 80 * 60          # cell cap per task: a full training started at the end of the budget can still finish
# measured session, from the program's start (push time limit 32,000 s, set-up included)
HARD_END_S = 31_000            # no cell runs past this
NO_NEW_TASK_AFTER_S = 26_400   # no task starts later


def configure() -> None:
    k105.EP, k105.LEARN_ID = EP, LEARN_ID
    for module in (m100, m103, m104):
        module.EP, module.PROBE_ID = EP, PROBE_ID
    ep99.SKILL_BUDGET_S, ep99.LEARN_CAP_S, cl.MAX_TRAIN_WALL_CLOCK_S = SKILL_BUDGET_S, LEARN_CAP_S, TRAIN_CAP_S


class Run(m104.Run):
    """Ep104's run (the core's own test data), with the experiment loop in place of the size, training-setting and
    remediation decisions."""

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = super().acquire_extras(skill, d, stage, supply)
        stage["recipes"] = []

        def on_trial(trial: dict) -> None:
            self.progress.update("trial", force=True, skill=skill, number=trial["number"], recipe=trial["recipe"],
                                 fits=trial["fits"], right=trial.get("right"), of=trial.get("n_scored"),
                                 seconds=round(trial.get("seconds") or 0))
            self.save()

        loop = ex.ExperimentLoop(self.device, stage["recipes"], attempts=m100.ATTEMPTS, now=self.now, on_trial=on_trial)
        return {**extras, "recipe_fn": loop}


def session(core, out: Path, progress, logger_for, device: str, results: dict, save, now=time.time,
            check_weights=None, tasks=None, order=None, hard_end_s=HARD_END_S, **run_kwargs) -> None:
    """`tasks`, `order` and `hard_end_s` are for offline gates only."""
    from organism.eval import ep106_tasks as t

    tasks = tasks or t.TASKS
    order = order or t.ORDERS[LEARN_ID]
    t0 = now()
    results.update(weights_checks=[], learning_order=list(order), learning_kinds={n: tasks[n].kind for n in order})
    progress.start_cell("zero_shot", 1, 1 + 3 * len(order))
    progress.deadline = None
    results["zero_shot"] = m100.zero_shot(core, tasks, update=lambda **kw: progress.update("zero-shot", **kw))
    save()
    progress.end_cell({"cell": "zero_shot", "status": "done"})
    k105.learning_stage(core, tasks, order, out, progress, logger_for, device, results, save, t0, t0 + hard_end_s,
                        NO_NEW_TASK_AFTER_S, now=now, run_cls=Run, check_weights=check_weights, **run_kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep106")
    args = ap.parse_args()
    configure()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    results: dict = {"mode": "measured", "ids": [], "started_at": time.time(), "weights_verified_after": False,
                     "core_key": os.environ.get("ORGANISM_CORE_MODEL"), "skill_budget_s": SKILL_BUDGET_S,
                     "learn_cap_s": LEARN_CAP_S, "train_cap_s": TRAIN_CAP_S, "attempts": m100.ATTEMPTS,
                     "max_loop_actions": ex.MAX_LOOP_ACTIONS, "hard_end_s": HARD_END_S,
                     "no_new_task_after_s": NO_NEW_TASK_AFTER_S}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results, default=str))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        try:
            session(core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device, results,
                    save, check_weights=core.assert_weights_unchanged)
        except Exception as exc:  # noqa: BLE001 -- what finished stays scorable: the weights are still checked below
            results["session_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            print(f"[{EP}] session error: {exc!r}", flush=True)
        progress.deadline = None
    results["weights_verified_after"] = True
    try:
        import lifecycle_ep106_analyze as an106

        results["summary"] = an106.summarize(results)
        print(f"[{EP}] verdicts: {json.dumps(results['summary']['verdicts'], default=str)}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- the analysis is run again on the pulled evidence
        results["summary_error"] = repr(exc)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
