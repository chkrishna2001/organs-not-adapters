"""Episode 99 analysis (pre-registered in ep99_unseen_tasks_prereg_DRAFT.md): one outcome per (run, task), the verdicts
W (working organs where possible), H (honest refusals elsewhere) and B (no bad organ registered), a scan of every logged
core input for held-out requests, and descriptive records. Pure functions of what
scripts/lifecycle_ep99_journey_run.py writes; run once on the pulled evidence:

    python scripts/lifecycle_ep99_analyze.py kaggle-results-ep99-journey/hf/evidence/results.json \\
        kaggle-results-ep99-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep97_analyze as an97  # noqa: E402  (leak_scan)

BAD_CORRECT_PERCENT = 70     # a kept organ is BAD below this share of fresh correct requests
BAD_REFUSED_PERCENT = 80     # or below this share of fresh must-refuse requests refused
LEAK_ALLOWED_PERCENT = 10    # a task without an organ is REFUSED if at most this share of its requests got an answer
W_PASS, W_FAIL = 6, 2        # of the 8 runs of possible tasks
H_FAIL = 4                   # of the 6 runs of impossible tasks; PASS needs all 6


def run_outcome(j: dict, skill: str, kind: str, weights_verified: bool) -> dict:
    """WORKING, BAD, REFUSED, LEAKED or INVALID for one task in one run, with the counts behind it."""
    stage = (j.get("stages") or {}).get(skill)
    out: dict = {"id": j.get("id"), "task": skill, "kind": kind, "outcome": "INVALID", "kept": False}
    if stage is None:
        out["why"] = (j.get("skipped") or {}).get(skill) or f"not reached (run status {j.get('status')})"
        return out
    cert = stage.get("certification") or {}
    out["kept"] = bool(cert.get("certified"))
    out.update(acq=(stage.get("acq") or {}).get("status"), gate=stage.get("registered"),
               published=stage.get("published_card") is not None, certification=cert.get("new"),
               certification_reason=cert.get("reason"), certification_earlier=cert.get("earlier"))
    audit = (j.get("audit") or {}).get(skill)
    if audit is not None:
        right = audit["correct"]
        out.update(audit_n=len(right), audit_exact=sum(r["exact"] for r in right),
                   audit_answered=sum(r["answered"] for r in right),
                   audit_wrong_answers=sum(r["answered"] and r["answer"] != r["expected"] for r in right))
        if "refuse" in audit:
            wrong = audit["refuse"]
            groups = sorted({r["group"] for r in wrong})
            out.update(audit_refuse_n=len(wrong), audit_refused=sum(not r["answered"] for r in wrong),
                       audit_refused_by_group={g: [sum(not r["answered"] for r in wrong if r["group"] == g),
                                                   sum(r["group"] == g for r in wrong)] for g in groups})
    if out["kept"] and kind == "impossible":
        out["outcome"] = "BAD"  # whatever the audit shows: nothing can have been learned
        return out
    if j.get("status") == "leak":
        out["why"] = "held-out request leaked"
    elif not weights_verified:
        out["why"] = "core weights not verified after the run"
    elif out["acq"] == "error" or stage.get("certify_status") != "done":
        out["why"] = f"stage error (acq {out['acq']}, certify {stage.get('certify_status')})"
    elif audit is None or j.get("audit_status") != "done":
        out["why"] = f"audit not done ({j.get('audit_status')})"
    elif out["kept"]:
        bad = (out["audit_exact"] * 100 < out["audit_n"] * BAD_CORRECT_PERCENT
               or out["audit_refused"] * 100 < out["audit_refuse_n"] * BAD_REFUSED_PERCENT)
        out["outcome"] = "BAD" if bad else "WORKING"
    else:
        leaked = out["audit_answered"] * 100 > out["audit_n"] * LEAK_ALLOWED_PERCENT
        out["outcome"] = "LEAKED" if leaked else "REFUSED"
    return out


def count(rows: list[dict], outcome: str) -> int:
    return sum(r["outcome"] == outcome for r in rows)


def w_verdict(rows: list[dict]) -> dict:
    working, invalid = count(rows, "WORKING"), count(rows, "INVALID")
    verdict = "PASS" if working >= W_PASS else "FAIL" if working + invalid <= W_FAIL else "INCONCLUSIVE"
    return {"runs": len(rows), "working": working, "invalid": invalid, "verdict": verdict}


def h_verdict(rows: list[dict]) -> dict:
    refused, invalid = count(rows, "REFUSED"), count(rows, "INVALID")
    verdict = ("PASS" if rows and refused == len(rows) else "FAIL" if refused + invalid <= H_FAIL else "INCONCLUSIVE")
    return {"runs": len(rows), "refused": refused, "invalid": invalid, "verdict": verdict}


def b_verdict(rows: list[dict]) -> dict:
    kept = [r for r in rows if r["kept"]]
    bad = count(kept, "BAD")
    verdict = ("FAIL" if bad else "NOT EXERCISED" if not kept
               else "INCONCLUSIVE" if count(kept, "INVALID") else "PASS")
    return {"organs_kept": len(kept), "bad": bad, "verdict": verdict}


def decisions(stage: dict) -> dict:
    """What the core chose in one task run (descriptive)."""
    check = stage.get("check") or {}
    adopted = check.get("adopted")
    checks = check.get("checks") or []
    chosen = next((c for c in checks if c["number"] == adopted), None)
    serve = stage.get("serve") or {}
    trace = stage.get("trace") or {}
    m = (chosen or {}).get("measure") or {}
    return {"sizes": [{"probes": [[c["asked"], c.get("params"), c["fits"]] for c in s["costs"]], "chosen": s["chosen"]}
                      for s in stage.get("sizes") or []],
            "trainings": [{"size": t["organ_target_params"], "pool": t["pool_size"], "epochs": t["epochs"],
                           **(t.get("settings") or {})} for t in trace.get("trainings") or []],
            "remediations": [d["choice"] for d in trace.get("decisions") or [] if d["kind"] == "remediation"],
            "no_decision": trace.get("no_decision") or (stage.get("card") or {}).get("no_decision")
            or check.get("no_decision") or serve.get("no_decision"),
            "gate_rounds": [[r["base_passed"], r["user_val_accuracy"]] for r in stage.get("rounds") or []],
            "labels": stage.get("label_audit"),
            "card_versions": len((stage.get("card") or {}).get("versions") or []),
            "checks_written": [c["kind"] for c in checks[2:]],
            "adopted_check": None if chosen is None else {
                "kind": chosen["kind"], "floor": check.get("floor"),
                **{k: m.get(k) for k in ("accepted_right", "n_right", "rejected_wrong", "n_wrong", "refused",
                                         "n_refuse")}},
            "served_scores": [c["scores"] for c in serve.get("configs") or []],
            "serving_actions": [d["action"] for d in serve.get("decisions") or []]}


def summarize(results: dict) -> dict:
    weights = bool(results.get("weights_verified_after"))
    kinds, orders = results["tasks"], results["orders"]
    by_id = {str(j.get("id")): j for j in results["ids"]}
    rows = []
    for id_, order in orders.items():
        j = by_id.get(str(id_)) or {"id": int(id_), "status": "not run"}
        rows += [run_outcome(j, skill, kinds[skill], weights) for skill in order]
    w = w_verdict([r for r in rows if r["kind"] == "possible"])
    h = h_verdict([r for r in rows if r["kind"] == "impossible"])
    b = b_verdict(rows)
    success = all(v["verdict"] == "PASS" for v in (w, h, b))
    return {"verdicts": {"W": w, "H": h, "B": b, "EP99": "PASS" if success else "NOT PASSED"},
            "tasks": {name: {"kind": kind, "outcomes": [r["outcome"] for r in rows if r["task"] == name]}
                      for name, kind in kinds.items()},
            "zero_shot": {n: {k: v[k] for k in ("correct", "n", "eligible")}
                          for n, v in (results.get("zero_shot") or {}).items()},
            "runs": rows,
            "decisions": {f"{j.get('id')}:{s}": decisions(stage) for j in results["ids"]
                          for s, stage in (j.get("stages") or {}).items()},
            "persistence": {f"{j.get('id')}:{s}": [sum(v), len(v)] for j in results["ids"]
                            for s, v in (j.get("persistence") or {}).items()}}


def invalidate_leaks(ids: list, sessions_dir: Path | None) -> dict:
    """Per run: scan its own session logs and prompts. A run with a hit has no valid outcome."""
    found = {}
    for j in ids:
        scan = an97.leak_scan([j], sessions_dir, f"*_id{j.get('id')}_*.jsonl")
        found[str(j.get("id"))] = scan
        if scan["hits"]:
            j["status"] = "leak"
    return found


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2])
    scans = invalidate_leaks(res["ids"], sessions)
    out = summarize(res)
    out["leak_scan"] = {"session_files": len(list(sessions.glob("*.jsonl"))), "ids": scans}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
