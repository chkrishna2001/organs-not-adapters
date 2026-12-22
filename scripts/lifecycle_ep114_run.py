"""Episode 114: two company tasks with a free router core (pre-registered in ep114_time_shown_prereg_DRAFT.md).
Ep109's run with:
  * one time limit per task, the one code enforces, stated to the core with what it has used at every decision
    (Ep109: a 40-minute "budget" was stated and an unstated 80-minute cap ended the task);
  * at the label review the core also chooses how a relabelling is made: by a program or by reading each input itself
    (Ep109: always a program when one reproduced the worked examples);
  * a program is no longer scored on the answers it was written from;
  * a call refused with HTTP 429 is sent again for up to 15 minutes (Ep112).

    python scripts/lifecycle_ep114_run.py --out runs/lifecycle_ep114
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep106_run as k106  # noqa: E402
import lifecycle_ep107_run as k107  # noqa: E402
import lifecycle_ep108_analyze as an108  # noqa: E402
import lifecycle_ep108_run as k  # noqa: E402
from organism.core.budgeted_hosted_core import BudgetedHostedCore  # noqa: E402
from organism.core.router_core import FreeLedger, RouterCore  # noqa: E402
from organism.eval import company_tasks as ct  # noqa: E402
from organism.loop.label_review import read_calls  # noqa: E402

LEARN_ID = 340                                 # fresh
ORDER = ["delivery_issue", "leave_request"]    # copy, choose; frozen for Ep109's run b, which never started
CORE_KEY = "router-llama-3-3-70b"
LEARN_CALLS, SERVE_CALLS = 15000, 6000
TASK_TIME_S = 150 * 60                         # one task's learning; two of them plus serving fit the kernel limit
RATE_LIMIT_WAIT_S = 900.0


def time_line(progress, now=None) -> str:
    """The time this task has, has used and has left, from the deadline code enforces ("" between tasks)."""
    deadline = progress.deadline
    if deadline is None:
        return ""
    now = time.time() if now is None else now
    used, left = now - progress.cell_t0, max(0.0, deadline - now)
    return (f"time for this task: {(deadline - progress.cell_t0) / 60:.0f} minutes in all, {used / 60:.0f} used, "
            f"{left / 60:.0f} left. When it is used up code stops the task where it is and no organ is kept; labelling, "
            "trials, full trainings, writing the organ's card and the answer check all take from it")


def resource_lines(progress, ledger) -> list:
    lines = [line for line in [time_line(progress)] if line]
    left = ledger.calls_left() if ledger else None
    if left is not None:
        lines.append(f"model calls left for learning this skill: {left} of {ledger.phase['calls_cap']} (every decision, "
                     "label check and test of the organ's card also uses calls; a skill that uses them all ends without "
                     "an organ)")
    return lines


class Run(k.Run):
    """Ep108's run; the time and calls lines reach every decision, and the label review offers both ways of labelling."""

    def decider(self, skill: str, records: list):
        d = super().decider(skill, records)

        def facts() -> str:
            lines = resource_lines(self.progress, self.ledger)
            return "\nResources:\n" + "\n".join(lines) + "\n" if lines else ""

        d.facts_fn = facts
        return d

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = k107.Run.acquire_extras(self, skill, d, stage, supply)   # without Ep108's line about calls
        extras["review"].choose_method = True
        inner, each = extras.get("notes_fn"), read_calls(self.core, d["seeds"])

        def notes() -> list:
            cost = (f"model calls to label inputs: none per input when a program of yours computes the labels; {each} per "
                    "input when you read each input and derive its label yourself; keeping only labels that further "
                    "derivations equal adds 2 per input kept")
            return (list(inner()) if inner else []) + [cost] + resource_lines(self.progress, self.ledger)

        return {**extras, "notes_fn": notes}


def configure() -> None:
    ct.ORDERS[LEARN_ID] = list(ORDER)
    k106.SKILL_BUDGET_S = k106.LEARN_CAP_S = TASK_TIME_S   # the stated time is the enforced one
    k.EP, k.LEARN_ID, an108.LEARN_ID = "ep114", LEARN_ID, LEARN_ID
    k.CORE_KEY, k.BudgetedHostedCore, k.Ledger = CORE_KEY, RouterCore, FreeLedger
    k.CAP_USD, k.SPENT_BEFORE_USD, k.ZERO_SHOT_USD = 1e9, 0.0, 1e6   # no money is spent: the limits are calls
    k.LEARN_CALLS, k.SERVE_CALLS = LEARN_CALLS, SERVE_CALLS
    k.Run = Run
    BudgetedHostedCore.rate_limit_wait_s = RATE_LIMIT_WAIT_S


if __name__ == "__main__":
    configure()
    k.main()
