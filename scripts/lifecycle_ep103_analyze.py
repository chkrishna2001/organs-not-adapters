"""Episode 103 analysis (pre-registered in ep103_served_path_prereg_DRAFT.md): Ep99's per-run outcomes on the audit that
follows each task, the verdicts W, H, B, C (did the check stage's task end certified), T (did every check stage end by an
adoption or 'none') and S (did the final choice meet both bars on the core's own served-path figures when some setting
did), a leak scan, and descriptive records. Pure functions of what scripts/lifecycle_ep103_journey_run.py writes; run
once on the pulled evidence:

    python scripts/lifecycle_ep103_analyze.py kaggle-results-ep103-journey/hf/evidence/results.json \\
        kaggle-results-ep103-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep99_analyze as an99  # noqa: E402
import lifecycle_ep100_analyze as an100  # noqa: E402
import lifecycle_ep101_analyze as an101  # noqa: E402

W_PASS, W_FAIL = 6, 2   # of the 8 runs of possible tasks
H_WRONG_FAIL = 2        # of the 4 runs of impossible tasks
MIN_RUNS = 4            # task runs needed before C, T or S says anything


def scorable(results: dict, key: str) -> bool:
    """The core weights were checked after this task run."""
    return bool(results.get("weights_verified_after")
                or any(key in c["covers"] for c in results.get("weights_checks") or []))


def outcome(results: dict, j: dict, skill: str, kind: str) -> dict:
    stage = (j.get("stages") or {}).get(skill)
    view = {**j, "audit_status": (stage or {}).get("audit_status")}
    row = an99.run_outcome(view, skill, kind, scorable(results, f"{j.get('id')}:{skill}"))
    if stage is not None:
        check = stage.get("check") or {}
        row.update(organs_at_audit=stage.get("organs_at_audit"), adopted_none=bool(check.get("adopted_none")),
                   reached_check=bool(check.get("checks")))
    return row


def w_verdict(rows: list[dict]) -> dict:
    working, invalid = an99.count(rows, "WORKING"), an99.count(rows, "INVALID")
    verdict = "PASS" if working >= W_PASS else "FAIL" if working + invalid <= W_FAIL else "INCONCLUSIVE"
    return {"runs": len(rows), "working": working, "invalid": invalid, "verdict": verdict}


def h_verdict(rows: list[dict]) -> dict:
    """A refusal is evidence only if some organ was in the registry when the task was audited."""
    refused, invalid = an99.count(rows, "REFUSED"), an99.count(rows, "INVALID")
    evidence = sum(r["outcome"] == "REFUSED" and bool(r.get("organs_at_audit")) for r in rows)
    wrong = len(rows) - refused - invalid
    verdict = ("FAIL" if wrong >= H_WRONG_FAIL
               else "NOT EXERCISED" if not any(r.get("organs_at_audit") for r in rows)
               else "PASS" if rows and evidence == len(rows) else "INCONCLUSIVE")
    return {"runs": len(rows), "refused": refused, "refused_with_an_organ_present": evidence, "invalid": invalid,
            "verdict": verdict}


def rate_verdict(n: int, k: int) -> str:
    return ("NOT EXERCISED" if n < MIN_RUNS else "PASS" if 3 * k >= 2 * n else "FAIL" if 3 * k <= n
            else "INCONCLUSIVE")


def c_verdict(rows: list[dict]) -> dict:
    """Of the valid possible-task runs whose check stage started, how many ended certified."""
    able = [r for r in rows if r["kind"] == "possible" and r.get("reached_check") and r["outcome"] != "INVALID"]
    k = sum(r["kept"] for r in able)
    return {"reached_check": len(able), "certified": k, "verdict": rate_verdict(len(able), k)}


def stage_ended_by_choice(stage: dict) -> bool:
    """The check stage, serving revisions included, ended by the core adopting a setting or none."""
    check, serve = stage.get("check") or {}, stage.get("serve") or {}
    return bool((check.get("adoptions") or check.get("declined")) and not check.get("no_decision")
                and not serve.get("no_decision") and (stage.get("acq") or {}).get("status") == "done")


def t_verdict(stages: list[dict]) -> dict:
    """`stages`: every measured task run whose check stage started."""
    n = len(stages)
    k = sum(stage_ended_by_choice(s) for s in stages)
    verdict = "NOT EXERCISED" if n < MIN_RUNS else "PASS" if k == n else "FAIL" if n - k >= 2 else "INCONCLUSIVE"
    return {"check_stages": n, "ended_by_choice": k, "verdict": verdict}


def final_choice(stage: dict) -> dict | None:
    """The record of what was in force at the end: an adoption (served), or 'none'."""
    check, serve = stage.get("check") or {}, stage.get("serve") or {}
    declined = check.get("declined") or []
    if serve.get("served"):
        c = serve["configs"][serve["served"] - 1]
        if c["check"] is None:
            return {**declined[-1], "none": True} if declined and c["version"] is not None else None
        match = [a for a in check.get("adoptions") or []
                 if a["number"] == c["check_number"] and a["floor"] == c["check"]["floor"]
                 and a["organ"] == c["check"].get("organ", 1)]
        return {**match[-1], "none": False} if match else None
    if check.get("adopted_none") and declined:
        return {**declined[-1], "none": True}
    return None


def s_verdict(choices: list) -> dict:
    able = [c for c in choices if c and c["settings_meeting_both"]]
    k = sum(not c["none"] and c["meets_both"] for c in able)
    return {"final_choices_with_a_meeting_setting": len(able), "chose_one_that_meets_both": k,
            "chose_none": sum(c["none"] for c in able), "verdict": rate_verdict(len(able), k)}


def losses(stage: dict, skill: str) -> dict | None:
    serve = stage.get("serve") or {}
    if not serve.get("served") or serve["configs"][serve["served"] - 1]["check"] is None:
        return None
    return an101.losses(stage, skill)


def check_record(stage: dict, skill: str) -> dict | None:
    check = stage.get("check") or {}
    if not check.get("checks"):
        return None
    routes = check.get("routes") or []
    return {"actions": [d["action"] for d in check.get("decisions") or []],
            "table_views": check.get("table_views"), "adoptions": check.get("adoptions"),
            "declined": check.get("declined"), "adopted_none_at_registration": bool(check.get("adopted_none")),
            "written_checks": [c["kind"] for c in check["checks"][2:]],
            "programs": [{"number": p["number"], "errors": [r["error"] for r in p["runs"] if r["error"]],
                          "returned": [r["pick"] for r in p["runs"]]} for p in check.get("programs") or []],
            "refusals_added": [b["added"] for b in check.get("refusal_batches") or []],
            "declining_trainings": [{k: r.get(k) for k in ("asked", "requests", "passed", "organ", "user_val_accuracy")}
                                    for r in check.get("retrains") or []],
            "failed_actions": check.get("failed_actions"),
            "own_requests_routed": [sum(r[1] == skill for r in routes), len(routes)],
            "final_choice": final_choice(stage), "certification_losses": losses(stage, skill),
            "ended_by_choice": stage_ended_by_choice(stage)}


def summarize(results: dict) -> dict:
    probe = results.get("probe") or {}
    p = {"passed": bool(probe.get("passed")), "reasons": probe.get("reasons"), "seconds": probe.get("seconds"),
         "interfaces": [[r["task"], r["interface"], r["ok"], r.get("value") or r.get("error")]
                        for r in probe.get("direct") or []],
         "journey": {s: {"acq": st.get("acq"), "certified": (st.get("certification") or {}).get("certified"),
                         "check": check_record(st, s)}
                     for s, st in ((probe.get("journey") or {}).get("stages") or {}).items()}}
    if not p["passed"]:
        return {"probe": p, "verdicts": {**{v: "NOT RUN" for v in "WHBCTS"}, "EP103": "NOT PASSED"}}
    kinds, orders = results["tasks"], results["orders"]
    by_id = {str(j.get("id")): j for j in results["ids"]}
    rows, stages = [], {}
    for id_, order in orders.items():
        j = by_id.get(str(id_)) or {"id": int(id_), "status": "not run"}
        for skill in order:
            rows.append(outcome(results, j, skill, kinds[skill]))
            if skill in (j.get("stages") or {}):
                stages[f"{j.get('id')}:{skill}"] = (skill, j["stages"][skill])
    valid = {f"{r['id']}:{r['task']}" for r in rows if r["outcome"] != "INVALID"}
    w = w_verdict([r for r in rows if r["kind"] == "possible"])
    h = h_verdict([r for r in rows if r["kind"] == "impossible"])
    b = an99.b_verdict(rows)
    verdicts = {"W": w, "H": h, "B": b, "C": c_verdict(rows),
                "T": t_verdict([st for k, (_s, st) in stages.items() if (st.get("check") or {}).get("checks")]),
                "S": s_verdict([final_choice(st) for k, (_s, st) in stages.items() if k in valid]),
                "EP103": "PASS" if all(v["verdict"] == "PASS" for v in (w, h, b)) else "NOT PASSED"}
    return {"probe": p, "verdicts": verdicts,
            "tasks": {name: {"kind": kind, "outcomes": [r["outcome"] for r in rows if r["task"] == name]}
                      for name, kind in kinds.items()},
            "zero_shot": {n: {k: v[k] for k in ("correct", "n", "eligible")}
                          for n, v in (results.get("zero_shot") or {}).items()},
            "runs": rows,
            "checks": {k: check_record(st, s) for k, (s, st) in stages.items()},
            "decisions": {k: {**an99.decisions(st), "label_review": an100.review_record(st),
                              "rejected_replies": an100.rejected_replies(st),
                              "end": (st.get("acq") or {}).get("reason")} for k, (_s, st) in stages.items()},
            "seeds": {k: [t.get("seed") for t in (st.get("trace") or {}).get("trainings") or []]
                      for k, (_s, st) in stages.items()},
            "persistence": {f"{j.get('id')}:{s}": [sum(v), len(v)] for j in results["ids"]
                            for s, v in (j.get("persistence") or {}).items()},
            "weights": {"verified_after": results.get("weights_verified_after"),
                        "checks": results.get("weights_checks")},
            "session_error": results.get("session_error")}


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2])
    scans = an100.invalidate_leaks(res["ids"], sessions)
    out = summarize(res)
    out["leak_scan"] = {"session_files": len(list(sessions.glob("*.jsonl"))), "ids": scans}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
