"""Episode 109: two company tasks per run with a free router core (pre-registered in ep109_router_core_prereg_DRAFT.md).
Ep108's run unchanged apart from the core (router-llama-3-3-70b, no money limit), the call limits and the tasks.

    python scripts/lifecycle_ep109_run.py --run a --out runs/lifecycle_ep109
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep108_analyze as an108  # noqa: E402
import lifecycle_ep108_run as k  # noqa: E402
from organism.core.router_core import FreeLedger, RouterCore  # noqa: E402
from organism.eval import company_tasks as ct  # noqa: E402

RUNS = {"a": (290, ["invoice_entry", "inbox_route"]), "b": (291, ["delivery_issue", "leave_request"])}
CORE_KEY = "router-llama-3-3-70b"
LEARN_CALLS, SERVE_CALLS = 15000, 6000


def configure(run: str) -> None:
    learn_id, order = RUNS[run]
    ct.ORDERS[learn_id] = list(order)
    k.EP, k.LEARN_ID, an108.LEARN_ID = "ep109", learn_id, learn_id
    k.CORE_KEY, k.BudgetedHostedCore, k.Ledger = CORE_KEY, RouterCore, FreeLedger
    k.CAP_USD, k.SPENT_BEFORE_USD, k.ZERO_SHOT_USD = 1e9, 0.0, 1e6   # no money is spent: the limits are calls
    k.LEARN_CALLS, k.SERVE_CALLS = LEARN_CALLS, SERVE_CALLS


def main() -> None:
    at = sys.argv.index("--run")
    configure(sys.argv[at + 1])
    del sys.argv[at:at + 2]
    k.main()


if __name__ == "__main__":
    main()
