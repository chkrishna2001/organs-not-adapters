"""Episode 104 analysis (pre-registered in ep104_own_test_data_prereg_DRAFT.md; the shakedown in
ep104_shakedown_prereg_DRAFT.md). Pure functions of what scripts/lifecycle_ep104_journey_run.py writes.

Measured mode: Ep103's verdicts W, H, B, C, T, S (same rules; the shakedown replaces the probe) plus a descriptive record of
what the core did with its own test data. Shakedown mode: the pre-registered mechanical criteria; nothing in it is evidence
for a verdict. Run once on the pulled evidence:

    python scripts/lifecycle_ep104_analyze.py kaggle-results-ep104-journey/hf/evidence/results.json \\
        kaggle-results-ep104-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep100_analyze as an100  # noqa: E402
import lifecycle_ep103_analyze as an103  # noqa: E402

an103.W_PASS, an103.W_FAIL = 4, 1   # of the 6 runs of possible tasks (9 task runs in all)
MAX_PROMPT_CHARS = 45_000      # shakedown criterion: no prompt longer than this (the window is 16,384 tokens)
INTERFACES = ("probe_organ_training", "card_and_served_figures", "served_path_match", "data_stage", "setting_row",
              "selection_function", "decline_training", "check_stage")


def data_record(stage: dict) -> dict | None:
    """What the core did with its own test data in one task run (descriptive)."""
    check = stage.get("check") or {}
    if not check.get("checks"):
        return None
    states = check.get("data_state") or []
    adoptions = check.get("adoptions") or []
    return {"actions": [{k: a.get(k) for k in ("action", "stage", "asked", "added", "queried", "failed")}
                        for a in check.get("data_actions") or []],
            "failed": check.get("data_failed"), "start": states[0] if states else None,
            "end": next((s for s in reversed(states) if s["event"] in ("done", "adopted")), None),
            "user_test_requests_asked": len(stage.get("user_test_requests") or []),
            "looks": [{k: l.get(k) for k in ("organ", "check", "floor", "short", "decision")}
                      for l in check.get("looks") or []],
            "adoptions": [{"via": a.get("via"), "floor": a.get("floor"), "working": [a["correct_returned"], a["correct_total"],
                                                                                        a["refused"], a["refuse_total"]],
                           "aside": None if not a.get("aside") else [a["aside"]["correct_returned"], a["aside"]["correct_total"],
                                                                   a["aside"]["refused"], a["aside"]["refuse_total"]],
                           "meets_both": a.get("meets_both"), "aside_meets_both": a.get("aside_meets_both"),
                           "settings_meeting_both": a.get("settings_meeting_both"), "looks": a.get("looks")}
                          for a in adoptions],
            "table_views": [{k: v.get(k) for k in ("organ", "check", "rows", "coarse", "region", "row")}
                            for v in check.get("table_views") or []]}


def max_prompt(sessions: Path | None) -> dict:
    """The longest prompt of any recorded core decision, by characters."""
    best = {"chars": 0, "file": None, "kind": None}
    if sessions is None or not Path(sessions).exists():
        return best
    for f in Path(sessions).glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            p = e.get("prompt")
            if isinstance(p, str) and len(p) > best["chars"]:
                best = {"chars": len(p), "file": f.name, "kind": e.get("kind") or e.get("event")}
    return best


def shakedown_summary(results: dict, sessions: Path | None = None) -> dict:
    probe = results.get("probe") or {}
    direct = {r["interface"]: r for r in probe.get("direct") or []}
    journey = probe.get("journey") or {}
    stages = journey.get("stages") or {}
    detail = probe.get("detail") or {}
    longest = max_prompt(sessions)
    criteria = {
        "every interface ran without an unhandled error": all(direct.get(i, {}).get("ok") for i in INTERFACES),
        "served path equals the tool after the data stage (at most 5% differ)":
            bool(detail.get("served_path_match_after_data")) and len(detail["served_path_match_after_data"]["mismatches"]) * 100
            <= detail["served_path_match_after_data"]["requests"] * 5,
        "every throwaway task run finished (learn, certify, audit) without a stage error or timeout":
            bool(stages) and set(journey.get("order") or ()) <= set(stages)   # a task never started is not a finished one
            and all(s.get("audit_status") == "done" and (s.get("acq") or {}).get("status") == "done"
                    for s in stages.values()) and journey.get("status") == "done",
        "every check stage of the journey ended by an adoption or none": not [r for r in probe.get("reasons") or []
                                                                             if "ended without an adoption" in r],
        "no held-out request found in core inputs": not [r for r in probe.get("reasons") or [] if "held-out" in r],
        f"no prompt longer than {MAX_PROMPT_CHARS} characters": longest["chars"] <= MAX_PROMPT_CHARS,
        "core weights unchanged": bool(results.get("weights_verified_after")),
    }
    return {"mode": "shakedown", "seconds": probe.get("seconds"), "reasons": probe.get("reasons"),
            "interfaces": [[r["interface"], r["ok"], r.get("seconds"), r.get("value") or r.get("error")]
                           for r in probe.get("direct") or []],
            "criteria": criteria, "all_criteria_met": all(criteria.values()), "longest_prompt": longest,
            "journey": {s: {"acq": st.get("acq"), "certified": (st.get("certification") or {}).get("certified"),
                            "check": an103.check_record(st, s), "data": data_record(st),
                            "audit_status": st.get("audit_status")} for s, st in stages.items()},
            "detail": {k: v for k, v in detail.items() if k in ("served_path_match", "served_path_match_after_data")}}


def summarize(results: dict, sessions: Path | None = None) -> dict:
    if results.get("mode") == "shakedown":
        return shakedown_summary(results, sessions)
    patched = {**results, "probe": {"passed": True}}
    out = an103.summarize(patched)
    out["probe"] = {"skipped": "the shakedown replaced the probe"}
    out["verdicts"] = {("EP104" if k == "EP103" else k): v for k, v in out["verdicts"].items()}
    by_id = {str(j.get("id")): j for j in results["ids"]}
    out["data"] = {f"{j.get('id')}:{s}": data_record(st) for j in by_id.values()
                   for s, st in (j.get("stages") or {}).items() if data_record(st)}
    out["longest_prompt"] = max_prompt(sessions)
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2])
    scans = an100.invalidate_leaks(res["ids"], sessions)
    out = summarize(res, sessions)
    out["leak_scan"] = {"session_files": len(list(sessions.glob("*.jsonl"))), "ids": scans}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
