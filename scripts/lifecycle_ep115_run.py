"""Episode 115: company tasks with the 7B on vLLM and decision-point knowledge and tools (pre-registered in
ep115_decision_point_prereg_DRAFT.md). One process, the hash-verified Qwen2.5-7B-Instruct, organs trained on the same T4x2.

Ep114's program (company tasks, one time limit stated, labelling method chosen by the core), with:
  * general knowledge about labelling and about training data shown inside the decisions it concerns
    (organism/loop/knowledge.py), not as a lookup;
  * an independent check: the core may keep some of the user's answers back and sees its labelling scored on them;
  * trials also scored on the user's own answers, which they never train on;
  * a score-against-data-volume action;
  * costs as observed (calls and seconds of every labelling pass, the measured time of a full training), one time line;
  * the time of a full training and what follows is kept from trials.

    python scripts/lifecycle_ep115_run.py --out runs/lifecycle_ep115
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

from organism.core.budgeted_hosted_core import Ledger  # noqa: E402
from organism.core.core_config import verified_core  # noqa: E402
from organism.eval import company_tasks as ct  # noqa: E402
from organism.loop import knowledge  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep106_run as k106  # noqa: E402
import lifecycle_ep107_run as k107  # noqa: E402
import lifecycle_ep108_analyze as an108  # noqa: E402
import lifecycle_ep108_run as k108  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402

EP = "ep115"
LEARN_ID = 350                                  # fresh
ORDER = ["helpdesk_triage", "invoice_entry", "ticket_owner", "purchase_desk", "expense_code"]
TASK_TIME_S = 60 * 60                           # learning time per task, the stated one and the enforced one
W_PASS, W_FAIL = 2, 1                           # of the 4 possible tasks: PASS at 2 or more working; FAIL when working + invalid <= 1


class LocalLedger(Ledger):
    """The 7B on the kernel's GPU costs no money and has no call limit: only phases are recorded."""

    def calls_left(self):
        return None


def time_line(progress, now=None) -> str:
    """The one statement of the task's time, from the deadline code enforces ("" between tasks). Whole minutes, rounded
    down everywhere (the loop's own header uses the same rounding), so two lines never differ by a minute."""
    deadline = progress.deadline
    if deadline is None:
        return ""
    now = time.time() if now is None else now
    return (f"time for this task: {int((deadline - progress.cell_t0) // 60)} minutes in all, "
            f"{int((now - progress.cell_t0) // 60)} used, {int(max(0.0, deadline - now) // 60)} left. When it is used up "
            "code stops the task where it is and no organ is kept; labelling, trials, full trainings, writing the "
            "organ's card and the answer check all take from it")


class Run(k108.Run):
    """Ep108's run with Ep114's choice of labelling method and Ep115's tools. The training guide of Ep107 (a lookup the
    core never used) is not offered: its advice is now knowledge inside the decisions (knowledge.py). Costs are observed,
    not estimated."""

    def decider(self, skill: str, records: list):
        d = k106.Run.decider(self, skill, records)           # the chain below Ep107's, which adds the lookup guide
        d.facts_fn = lambda: ("\nResources:\n" + time_line(self.progress) + "\n") if time_line(self.progress) else ""
        return d

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = k106.Run.acquire_extras(self, skill, d, stage, supply)
        review, loop = extras["review"], extras["recipe_fn"]
        review.choose_method = review.holdout_enabled = review.observed_costs = True
        loop.reserve_time = True
        inner = extras.get("notes_fn")

        def notes() -> list:
            return (list(inner()) if inner else []) + review.pass_costs()

        return {**extras, "notes_fn": notes}


def count_calls(core) -> None:
    """core.call_count: the model calls made so far (vLLM's generate goes through generate_many, so it is counted once)."""
    core.call_count = 0
    many = core.generate_many

    def generate_many(prompts_, temperature=0.0, max_new_tokens=256):
        core.call_count += len(prompts_)
        return many(prompts_, temperature=temperature, max_new_tokens=max_new_tokens)

    core.generate_many = generate_many


def configure() -> None:
    ct.ORDERS[LEARN_ID] = list(ORDER)
    knowledge.ACTIVE = True
    k106.SKILL_BUDGET_S = k106.LEARN_CAP_S = TASK_TIME_S    # the stated time is the enforced one
    k108.EP, k108.LEARN_ID, an108.LEARN_ID = EP, LEARN_ID, LEARN_ID
    an108.W_PASS, an108.W_FAIL = W_PASS, W_FAIL
    k108.Run = Run
    k108.configure()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep115")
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
                     "hard_end_s": k106.HARD_END_S, "no_new_task_after_s": k106.NO_NEW_TASK_AFTER_S,
                     "order": ORDER, "w_pass": W_PASS}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results, default=str))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        count_calls(core)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        assert device == "cuda", "organs must train on the GPU"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        ledger = LocalLedger(1e9, 0.0, out / "ledger.json")
        try:
            k108.session(core, ledger, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress),
                         device, results, save, check_core=core.assert_weights_unchanged)
        except Exception as exc:  # noqa: BLE001 -- what finished stays scorable: the weights are still checked below
            results["session_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            print(f"[{EP}] session error: {exc!r}", flush=True)
        progress.deadline = None
        ledger.close()
        results["ledger"], results["model_calls"] = ledger.snapshot(), core.call_count
    results["weights_verified_after"] = True
    try:
        import lifecycle_ep115_analyze as an115

        results["summary"] = an115.summarize(results)
        print(f"[{EP}] verdicts: {json.dumps(results['summary']['verdicts'], default=str)}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- the analysis is run again on the pulled evidence
        results["summary_error"] = repr(exc)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
