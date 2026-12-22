"""Episode 101 analysis (pre-registered in ep101_check_evidence_prereg_DRAFT.md): Ep100's probe record, outcomes, W, H,
B and leak scan, plus verdict C on the check stage and descriptive records of what the core did with the check tools.
Pure functions of what scripts/lifecycle_ep101_journey_run.py writes; run once on the pulled evidence:

    python scripts/lifecycle_ep101_analyze.py kaggle-results-ep101-journey/hf/evidence/results.json \\
        kaggle-results-ep101-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep100_analyze as an100  # noqa: E402

C_MIN_RUNS = 4  # published possible-task runs needed before C says anything


def c_verdict(rows: list[dict]) -> dict:
    """Of the valid possible-task runs that published a card, how many were certified (Ep100: 1 of 7)."""
    published = [r for r in rows if r["kind"] == "possible" and r.get("published") and r["outcome"] != "INVALID"]
    n, k = len(published), sum(r["kept"] for r in published)
    verdict = ("NOT EXERCISED" if n < C_MIN_RUNS else "PASS" if 3 * k >= 2 * n else "FAIL" if 3 * k <= n
               else "INCONCLUSIVE")
    return {"published": n, "certified": k, "verdict": verdict}


def losses(stage: dict, skill: str) -> dict | None:
    """Where the certification requests were lost (measurement only; the core never saw this)."""
    d = ((stage.get("certification") or {}).get("details") or {}).get(skill)
    serve = stage.get("serve") or {}
    if not d or not serve.get("served"):
        return None
    floor = serve["configs"][serve["served"] - 1]["check"]["floor"]
    out = {"returned_right": 0, "not_routed_to_it": 0, "returned_wrong": 0, "right_stopped_by_floor": 0,
           "right_stopped_by_judgement": 0, "wrong_stopped": 0}
    for r in d["correct"]:
        right = r["answer"] == r["expected"]
        if r["exact"]:
            key = "returned_right"
        elif r["routed_organ"] != skill:
            key = "not_routed_to_it"
        elif r["verified"]:
            key = "returned_wrong"
        elif not right:
            key = "wrong_stopped"
        else:
            key = "right_stopped_by_floor" if r["confidence"] < floor else "right_stopped_by_judgement"
        out[key] += 1
    refuse: dict = {}
    for r in d["refuse"]:
        g = refuse.setdefault(r["group"], [0, 0])
        g[0] += not r["answered"]
        g[1] += 1
    return {**out, "refused_by_group": refuse}


def check_record(stage: dict, skill: str) -> dict | None:
    """What the core did with the check tools, and its own measurement of what it served."""
    check = stage.get("check") or {}
    if not check.get("checks"):
        return None
    serve = stage.get("serve") or {}
    served = None
    if serve.get("served"):
        c = serve["configs"][serve["served"] - 1]
        if c["check"] is not None:
            match = [a for a in check.get("adoptions") or []
                     if a["number"] == c["check_number"] and a["floor"] == c["check"]["floor"]]
            served = match[-1] if match else None
    return {"floors": check.get("floors"), "actions": [d["action"] for d in check.get("decisions") or []],
            "written": [c["kind"] for c in check["checks"][2:]],
            "refusals_added": [b["added"] for b in check.get("refusal_batches") or []],
            "adoptions": check.get("adoptions"), "served_own_measurement": served,
            "served_returns_none_on_own_data": None if served is None else served["accepted_right"] == 0,
            "certification_losses": losses(stage, skill)}


def summarize(results: dict) -> dict:
    out = an100.summarize(results)
    if "runs" not in out:  # the probe stopped the session
        out["verdicts"] = {"W": "NOT RUN", "H": "NOT RUN", "B": "NOT RUN", "C": "NOT RUN", "EP101": "NOT PASSED"}
        return out
    verdicts = out["verdicts"]
    verdicts["EP101"] = verdicts.pop("EP100")
    verdicts["C"] = c_verdict(out["runs"])
    stages = [(f"{j.get('id')}:{s}", s, st) for j in results["ids"] for s, st in (j.get("stages") or {}).items()]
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
