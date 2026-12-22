"""Episode 107: nine unseen tasks through the core-driven experiment loop with the training guide the core can read
(pre-registered in ep107_guide_prereg_DRAFT.md). One process, the hash-verified 7B on vLLM.

Ep106's program, with the guide (organism/guide/training_guide.md) offered before the core's reasoned decisions and
before it writes should-refuse requests. The core names the sections it wants or NONE; code applies nothing from it.

    python scripts/lifecycle_ep107_run.py --out runs/lifecycle_ep107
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
from organism.loop import experiment_loop as ex  # noqa: E402
from organism.loop.guide import TrainingGuide  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep105_run as k105  # noqa: E402
import lifecycle_ep106_run as k106  # noqa: E402

EP = "ep107"
LEARN_ID = 270                 # fresh: unused by earlier episodes and development tests
PROBE_ID = 798                 # unused (no probe)


def configure() -> None:
    """Ep106's caps and budgets, under this episode's ids."""
    k106.configure()
    k105.EP, k105.LEARN_ID = EP, LEARN_ID
    for module in (m100, k106.m103, k106.m104):
        module.EP, module.PROBE_ID = EP, PROBE_ID


class Run(k106.Run):
    """Ep106's run, with one training guide per task offered to the core."""

    def __init__(self, *args, **kw):
        self.guides: dict = {}
        super().__init__(*args, **kw)

    def guide(self, skill: str) -> TrainingGuide:
        return self.guides.setdefault(skill, TrainingGuide())

    def decider(self, skill: str, records: list):
        d = super().decider(skill, records)
        d.guide = self.guide(skill)
        return d

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = super().acquire_extras(skill, d, stage, supply)
        extras["recipe_fn"].guide = self.guide(skill)
        stage["guide_consults"] = self.guide(skill).consults  # the same list: filled as the task goes on
        return extras


def session(core, out: Path, progress, logger_for, device: str, results: dict, save, now=time.time,
            check_weights=None, tasks=None, order=None, hard_end_s=k106.HARD_END_S, **run_kwargs) -> None:
    """`tasks`, `order` and `hard_end_s` are for offline gates only."""
    if tasks is None:
        from organism.eval import ep107_tasks as t

        tasks, order = t.TASKS, t.ORDERS[LEARN_ID]
    t0 = now()
    results.update(weights_checks=[], learning_order=list(order), learning_kinds={n: tasks[n].kind for n in order})
    progress.start_cell("zero_shot", 1, 1 + 3 * len(order))
    progress.deadline = None
    results["zero_shot"] = m100.zero_shot(core, tasks, update=lambda **kw: progress.update("zero-shot", **kw))
    save()
    progress.end_cell({"cell": "zero_shot", "status": "done"})
    k105.learning_stage(core, tasks, order, out, progress, logger_for, device, results, save, t0, t0 + hard_end_s,
                        k106.NO_NEW_TASK_AFTER_S, now=now, run_cls=Run, check_weights=check_weights, **run_kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep107")
    args = ap.parse_args()
    configure()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    results: dict = {"mode": "measured", "ids": [], "started_at": time.time(), "weights_verified_after": False,
                     "core_key": os.environ.get("ORGANISM_CORE_MODEL"), "skill_budget_s": k106.SKILL_BUDGET_S,
                     "learn_cap_s": k106.LEARN_CAP_S, "train_cap_s": k106.TRAIN_CAP_S, "attempts": m100.ATTEMPTS,
                     "max_loop_actions": ex.MAX_LOOP_ACTIONS, "hard_end_s": k106.HARD_END_S,
                     "no_new_task_after_s": k106.NO_NEW_TASK_AFTER_S,
                     "guide_sections": {n: title for n, (title, _b) in TrainingGuide().sections.items()}}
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
        import lifecycle_ep107_analyze as an107

        results["summary"] = an107.summarize(results)
        print(f"[{EP}] verdicts: {json.dumps(results['summary']['verdicts'], default=str)}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- the analysis is run again on the pulled evidence
        results["summary_error"] = repr(exc)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
