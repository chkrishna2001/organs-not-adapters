"""Episode 108 analysis (pre-registered in ep108_company_tasks_prereg_DRAFT.md): Ep106's per-task rules on run 280 and
the company tasks, with a task stopped by its money or call limit INVALID, and the counts split into the tasks that
only choose from fixed lists and the tasks that copy from the request.

    python scripts/lifecycle_ep108_analyze.py <results.json> <sessions dir> > analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep106_analyze as an106  # noqa: E402
from organism.eval import company_tasks as ct  # noqa: E402

LEARN_ID = 280
W_PASS, W_FAIL = 5, 2          # of the 8 possible tasks


class _Tasks:
    """The task module Ep106's analysis reads (no carry-digit verdict here)."""
    TASKS, ORDERS, HARD, EASY = ct.TASKS, ct.ORDERS, (), ()


def outcome_rows(rows: list[dict], stages: dict, skipped: dict) -> list[dict]:
    """A task cut by its money or call limit, or not started for lack of money, is INVALID (a BAD organ stays BAD)."""
    for r in rows:
        stage = stages.get(r["task"]) or {}
        stopped = (stage.get("budget") or {}).get("stopped") or []
        why = (f"budget: {stopped[0]}" if stopped else "not started: money used up"
               if skipped.get(r["task"]) == "budget" else
               f"run error: {stage['run_error']['error'][:200]}" if stage.get("run_error") else None)
        if why and r["outcome"] != "BAD":
            r.update(outcome="INVALID", why=why)
            if r["kind"] == "possible":
                r["lost_at"] = f"invalid: {why}"
    return rows


def group(rows: list[dict], names: tuple) -> dict:
    got = [r for r in rows if r["task"] in names]
    return {"tasks": len(got), **{o: sum(r["outcome"] == o for r in got)
                                  for o in ("WORKING", "BAD", "REFUSED", "LEAKED", "INVALID")},
            "lost_at": {r["task"]: r.get("lost_at") for r in got if r["outcome"] != "WORKING"}}


def summarize(results: dict, sessions: Path | None = None) -> dict:
    before = an106.LEARN_ID, an106.t106, an106.an103.W_PASS, an106.an103.W_FAIL
    an106.LEARN_ID, an106.t106 = LEARN_ID, _Tasks
    an106.an103.W_PASS, an106.an103.W_FAIL = W_PASS, W_FAIL
    try:
        out = an106.summarize(results, sessions)
        j = next((x for x in results.get("ids") or [] if x.get("id") == LEARN_ID), {})
        stages = j.get("stages") or {}
        rows = outcome_rows(out["runs"], stages, j.get("skipped") or {})
        possible = [r for r in rows if r["kind"] == "possible"]
        impossible = [r for r in rows if r["kind"] == "impossible"]
        out["verdicts"].pop("EP106")
        out["verdicts"].pop("Z")
        out["verdicts"].update(W=an106.an103.w_verdict(possible), H=an106.an103.h_verdict(impossible),
                               B=an106.an99.b_verdict(rows), C=an106.an103.c_verdict(rows))
    finally:
        an106.LEARN_ID, an106.t106, an106.an103.W_PASS, an106.an103.W_FAIL = before
    out["verdicts"]["EP108"] = ("PASS" if all(out["verdicts"][v]["verdict"] == "PASS" for v in ("W", "H", "B"))
                                else "NOT PASSED")
    out.pop("checkpoint", None)
    out["counts"] = {"working": sum(r["outcome"] == "WORKING" for r in possible),
                     "possible": len(possible), "impossible_refused": sum(r["outcome"] == "REFUSED" for r in impossible),
                     "bad": sum(r["outcome"] == "BAD" for r in rows),
                     "invalid": sum(r["outcome"] == "INVALID" for r in rows)}
    out["choose"], out["copy"] = group(rows, ct.CHOOSE), group(rows, ct.COPY)
    out["ledger"], out["core_stats"] = results.get("ledger"), results.get("core_stats")
    out["budget"] = {s: st.get("budget") for s, st in stages.items()}
    out["saved"] = {s: st.get("saved") for s, st in stages.items()}
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(summarize(res, sessions), indent=1, default=str))


if __name__ == "__main__":
    main()
