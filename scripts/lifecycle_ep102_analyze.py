"""Episode 102 analysis (pre-registered in ep102_setting_tool_prereg_DRAFT.md): Ep100's probe record, outcomes, W, H, B
and leak scan, Ep101's verdict C, the new verdict S (did the served setting meet both of the user's bars on the core's own
data when a measured setting did), and descriptive records of what the core did with the Ep102 tools. Pure functions of
what scripts/lifecycle_ep102_journey_run.py writes; run once on the pulled evidence:

    python scripts/lifecycle_ep102_analyze.py kaggle-results-ep102-journey/hf/evidence/results.json \\
        kaggle-results-ep102-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep100_analyze as an100  # noqa: E402
import lifecycle_ep101_analyze as an101  # noqa: E402

S_MIN_RUNS = 4  # task runs with a served setting and some measured setting meeting both bars, before S says anything


def served_adoption(stage: dict) -> dict | None:
    """The core's own measurement of the setting that was served at the end of the serving stage."""
    serve = stage.get("serve") or {}
    if not serve.get("served"):
        return None
    c = serve["configs"][serve["served"] - 1]
    if c["check"] is None:
        return None
    match = [a for a in (stage.get("check") or {}).get("adoptions") or []
             if a["number"] == c["check_number"] and a["floor"] == c["check"]["floor"]
             and a["organ"] == c["check"].get("organ", 1)]
    return match[-1] if match else None


def s_verdict(records: list) -> dict:
    """`records`: served_adoption() of every task run that is not INVALID."""
    able = [a for a in records if a and a["settings_meeting_both"]]
    n, k = len(able), sum(a["meets_both"] for a in able)
    verdict = ("NOT EXERCISED" if n < S_MIN_RUNS else "PASS" if 3 * k >= 2 * n else "FAIL" if 3 * k <= n
               else "INCONCLUSIVE")
    return {"served_with_a_meeting_setting": n, "served_one_that_meets_both": k, "verdict": verdict}


def check_record(stage: dict, skill: str) -> dict | None:
    check = stage.get("check") or {}
    if not check.get("checks"):
        return None
    programs = check.get("programs") or []
    served = served_adoption(stage)
    return {"actions": [d["action"] for d in check.get("decisions") or []],
            "written_checks": [c["kind"] for c in check["checks"][2:]],
            "programs": [{"number": p["number"], "errors": [r["error"] for r in p["runs"] if r["error"]],
                          "returned": [r["pick"] for r in p["runs"]]} for p in programs],
            "signal": check.get("signal"),
            "refusals_added": [b["added"] for b in check.get("refusal_batches") or []],
            "declining_trainings": [{k: r.get(k) for k in ("asked", "requests", "passed", "organ", "user_val_accuracy")}
                                    for r in check.get("retrains") or []],
            "adoptions": check.get("adoptions"), "served_own_measurement": served,
            "certification_losses": an101.losses(stage, skill)}


def summarize(results: dict) -> dict:
    out = an100.summarize(results)
    if "runs" not in out:  # the probe stopped the session
        out["verdicts"] = {"W": "NOT RUN", "H": "NOT RUN", "B": "NOT RUN", "C": "NOT RUN", "S": "NOT RUN",
                           "EP102": "NOT PASSED"}
        return out
    verdicts = out["verdicts"]
    verdicts["EP102"] = verdicts.pop("EP100")
    verdicts["C"] = an101.c_verdict(out["runs"])
    stages = [(f"{j.get('id')}:{s}", s, st) for j in results["ids"] for s, st in (j.get("stages") or {}).items()]
    valid = {f"{r['id']}:{r['task']}" for r in out["runs"] if r["outcome"] != "INVALID"}
    verdicts["S"] = s_verdict([served_adoption(st) for k, _s, st in stages if k in valid])
    out["checks"] = {k: check_record(st, s) for k, s, st in stages}
    out["seeds"] = {k: [t.get("seed") for t in (st.get("trace") or {}).get("trainings") or []] for k, _s, st in stages}
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2])
    scans = an100.invalidate_leaks(res["ids"], sessions)
    out = summarize(res)
    out["leak_scan"] = {"session_files": len(list(sessions.glob("*.jsonl"))), "ids": scans}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
