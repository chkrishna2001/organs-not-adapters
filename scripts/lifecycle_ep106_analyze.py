"""Episode 106 analysis (pre-registered in ep106_experiment_loop_prereg_DRAFT.md). Pure functions of what
scripts/lifecycle_ep106_run.py writes.

    python scripts/lifecycle_ep106_analyze.py <results.json> <sessions dir> > analysis.json

Ep105's learning-stage rules (W, H, B, C, T, S, Z; INVALID for a task cut by a cap) on run 260, the pre-registered
checkpoint (fewer than 4 of the 6 possible tasks WORKING), and per task where it was lost.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep99_analyze as an99  # noqa: E402
import lifecycle_ep100_analyze as an100  # noqa: E402
import lifecycle_ep103_analyze as an103  # noqa: E402
import lifecycle_ep104_analyze as an104  # noqa: E402  (sets an103.W_PASS, W_FAIL = 4, 1: six possible-task runs)
import lifecycle_ep105_analyze as an105  # noqa: E402
from organism.eval import ep106_tasks as t106  # noqa: E402

LEARN_ID = 260
CHECKPOINT_WORKING = 4          # fewer WORKING possible tasks than this: no further tool-building


def lost_at(row: dict, stage: dict | None) -> str | None:
    """The first step of the loop a possible task did not get past (None: WORKING)."""
    if row["outcome"] == "WORKING":
        return None
    if row["outcome"] == "BAD":
        return "kept, failed the audit"
    if row["outcome"] == "INVALID":
        return f"invalid: {row.get('why')}"
    s = stage or {}
    reason = (s.get("acq") or {}).get("reason")
    if not s.get("registered"):
        recs = s.get("recipes") or []
        if not recs:
            return f"before the experiment loop (data or labels): {reason}"
        trials = [x for r in recs for x in r.get("trials") or []]
        best = max((x["right"] for x in trials if x.get("right") is not None), default=None)
        if s.get("rounds"):
            return (f"registration gate: {len(s['rounds'])} full training(s) failed, best user validation "
                    f"{max(r.get('user_val_accuracy') or 0 for r in s['rounds']):.0%}; ended: {reason}")
        return f"experiment loop: no full training; {len(trials)} trial(s), best {best} exact; ended: {reason}"
    if s.get("published_card") is None:
        return f"passed the gate, no card published (card, check or serving): {reason}"
    return f"passed the gate, not certified: {(s.get('certification') or {}).get('reason')}"


def loop_record(stage: dict) -> dict:
    recs = stage.get("recipes") or []
    return {"actions": [r.get("actions") for r in recs], "kept": [r.get("kept") for r in recs if r.get("kept")],
            "trials": [[x.get("recipe"), x.get("right"), x.get("n_scored")] for r in recs
                       for x in r.get("trials") or []],
            "gate_rounds": [[r.get("passed"), r.get("user_val_accuracy")] for r in stage.get("rounds") or []]}


def summarize(results: dict, sessions: Path | None = None) -> dict:
    j = next((x for x in results.get("ids") or [] if x.get("id") == LEARN_ID),
             {"id": LEARN_ID, "status": "not run"})
    leaked = an105.leak_hits(j, sessions)
    scan = leaked.pop("_scan", None)
    results = {"learning_order": t106.ORDERS[LEARN_ID],
               "learning_kinds": {n: t106.TASKS[n].kind for n in t106.ORDERS[LEARN_ID]}, **results}
    rows = an105.learning_rows(results, j, leaked)
    stages = j.get("stages") or {}
    for r in rows:
        if r["kind"] == "possible":
            r["lost_at"] = lost_at(r, stages.get(r["task"]))
    valid = {r["task"] for r in rows if r["outcome"] != "INVALID"}
    possible = [r for r in rows if r["kind"] == "possible"]
    impossible = [r for r in rows if r["kind"] == "impossible"]
    verdicts = {"W": an103.w_verdict(possible), "H": an103.h_verdict(impossible), "B": an99.b_verdict(rows),
                "C": an103.c_verdict(rows),
                "T": an103.t_verdict([st for st in stages.values() if (st.get("check") or {}).get("checks")]),
                "S": an103.s_verdict([an103.final_choice(st) for s, st in stages.items() if s in valid]),
                "Z": an105.z_verdict(stages, t106.HARD, t106.EASY)}
    passed = all(verdicts[v]["verdict"] == "PASS" for v in ("W", "H", "B"))
    working = an99.count(possible, "WORKING")
    return {"verdicts": {**verdicts, "EP106": "PASS" if passed else "NOT PASSED"},
            "checkpoint": {"working": working, "possible": len(possible), "needed": CHECKPOINT_WORKING,
                           "invalid_possible": an99.count(possible, "INVALID"),
                           "stop_tool_building": working < CHECKPOINT_WORKING},
            "counts": {"working": working, "honest_refusals": an99.count(impossible, "REFUSED"),
                       "bad": an99.count(rows, "BAD"), "invalid": an99.count(rows, "INVALID")},
            "runs": rows, "leaks": leaked, "leak_scan": scan,
            "zero_shot": {n: {k: v[k] for k in ("correct", "n", "eligible")}
                          for n, v in (results.get("zero_shot") or {}).items()},
            "loop": {s: loop_record(st) for s, st in stages.items()},
            "checks": {s: an103.check_record(st, s) for s, st in stages.items()},
            "data": {s: an104.data_record(st) for s, st in stages.items() if an104.data_record(st)},
            "decisions": {s: {**an99.decisions(st), "label_review": an100.review_record(st),
                              "end": (st.get("acq") or {}).get("reason")} for s, st in stages.items()},
            "status": j.get("status"), "seconds": j.get("seconds"), "skipped": j.get("skipped"),
            "core": results.get("core"), "session_error": results.get("session_error"),
            "weights": {"verified_after": results.get("weights_verified_after"),
                        "checks": results.get("weights_checks")}}


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(summarize(res, sessions), indent=1, default=str))


if __name__ == "__main__":
    main()
