"""Episode 94 analysis (pre-registered in ep94_data_volume_prereg_DRAFT.md): per-arm successes on the 120 fresh queries, the Z2
interpretation gate, the PASS / FAIL / INCONCLUSIVE rule for L and F, the reading table, manipulation checks and what the core
chose. Pure functions of what the driver writes (scripts/lifecycle_ep94_volume_run.py); run once on the pulled results.json:

    python scripts/lifecycle_ep94_analyze.py kaggle-results-ep94-volume/hf/evidence/results.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lifecycle_ep93_analyze as an93  # noqa: E402  (stage_outcome, label_audit, pool_ttr, splits, error classes)

ARMS = ("L", "F")
Z_ARMS = ("Z1100", "Z2")
N_IDS, PASS_MIN, FAIL_MAX = 4, 3, 1
MIN_TTR, MIN_F_FIRST_POOL = an93.MIN_TTR, 1900

stage_summary = an93.stage_summary


def valid(stage: dict) -> bool:
    """An errored cell is invalid; a timeout is a recorded result (not registered)."""
    return (stage.get("acq") or {}).get("status") != "error"


def manipulation(arm: str, stage: dict) -> dict:
    """Every pool query is a supplied input the core's labeling accepted; first-pool value type-token ratio >= 0.70; 5 seeds;
    F's first pool has at least 1,900 examples. L has no volume check: the volume it reaches is an outcome."""
    supply, pool = stage.get("supply") or [], stage.get("pool") or []
    if not supply or not pool or not pool[0].get("examples"):
        return {"ok": False, "reason": "no supply log or pool"}
    accepted = {q for call in supply for q, _l, ok in call.get("labeled", []) if ok}
    pool_q = {q for call in pool for q, _a in call.get("examples", [])}
    ttr = an93.pool_ttr(stage)
    out = {"pool_subset_of_supply": pool_q <= accepted, "ttr": None if ttr is None else round(ttr, 4),
           "first_pool": len(pool[0]["examples"])}
    ok = out["pool_subset_of_supply"] and ttr is not None and ttr >= MIN_TTR and len(stage.get("seeds") or []) == 5
    if arm == "F":
        ok = ok and out["first_pool"] >= MIN_F_FIRST_POOL
    out["ok"] = bool(ok)
    return out


def decide(successes: int, n_valid: int) -> str:
    """Absolute thresholds out of 4. A cell that is invalid or not run could have gone either way, so FAIL needs the successes plus
    those cells to stay at or below 1."""
    if successes >= PASS_MIN:
        return "PASS"
    if successes + (N_IDS - n_valid) <= FAIL_MAX:
        return "FAIL"
    return "INCONCLUSIVE"


def reading(f: str, l: str) -> str:
    if f == "FAIL":
        return "something besides volume binds inside the lifecycle: diagnose from the logs"
    if f == "PASS" and l == "PASS":
        return "given enough user inputs the core-managed lifecycle learns config_format, including the volume decision"
    if f == "PASS" and l == "FAIL":
        return "the loop works with the data present; the core's volume decision (with the fixed 100 first pool) is the gap"
    if f == "PASS":
        return f"the loop works with the data present; L is {l}"
    return f"no reading: F is {f}"


def summarize(ids: list) -> dict:
    done = [j for j in ids if j.get("status") == "done"]
    out: dict = {"ids_done": len(done), "ids_total": len(ids), "ids_not_done": [j.get("id") for j in ids if j not in done]}
    arms: dict = {}
    for arm in ARMS:
        # finished stages count even if the id did not finish
        all_stages = [j["stages"][arm] for j in ids if arm in j.get("stages", {})]
        stages = [s for s in all_stages if valid(s)]
        outs = [an93.stage_outcome(s) for s in stages]
        mans = [manipulation(arm, s) for s in stages]
        traces = [s.get("trace") or {} for s in stages]
        arms[arm] = {
            "stages": len(all_stages), "valid": len(stages), "registered": sum(o["registered"] for o in outs),
            "success": sum(o["success"] for o in outs), "silent_failures": sum(o["silent_failure"] for o in outs),
            "timeouts": sum((s.get("acq") or {}).get("status") == "timeout" for s in stages),
            "E_final": [None if o["E_final"] is None else round(o["E_final"], 4) for o in outs],
            "E_best": [None if o["E_best"] is None else round(o["E_best"], 4) for o in outs],
            "rounds_used": [o["rounds"] for o in outs],
            "manipulation_ok": sum(m["ok"] for m in mans), "manipulation": mans,
            "pool_sizes": [[r.get("pool_size") for r in t.get("rounds", [])] for t in traces],
            "largest_pool": [t.get("largest_pool") for t in traces],
            "remediation_choices": dict(Counter(str(c) for t in traces for c in t.get("remediation", []))),
            "organ_params": [[r.get("organ_params") for r in t.get("rounds", [])] for t in traces],
            "epochs": [[r.get("epochs") for r in t.get("rounds", [])] for t in traces],
            "stop_reasons": [[r.get("stop_reason") for r in t.get("rounds", [])] for t in traces],
            "supervisor_decisions": dict(Counter(str(d.get("decision")) for t in traces for r in t.get("rounds", [])
                                                 for d in (r.get("supervisor") or []))),
            "amplify_modes": [sorted({c.get("mode") for c in s.get("supply") or []}) for s in stages],
            "label_audit": [an93.label_audit(s) for s in stages],
            "split_by_longest_value": an93.split_by_longest(stages),
            "seconds": [(s.get("acq") or {}).get("seconds") for s in stages]}
    out["arms"] = arms
    z: dict = {}
    for name in Z_ARMS:
        runs = [j["z"][name] for j in ids if name in j.get("z", {})]
        e = [r.get("E_accuracy") for r in runs]
        z[name] = {"runs": len(runs), "errors": sum(1 for r in runs if r.get("error")),
                   "E_accuracy": [None if x is None else round(x, 4) for x in e],
                   "success": sum(1 for x in e if x is not None and x >= an93.SUCCESS_E),
                   "epochs": [r.get("epochs") for r in runs], "stop_reason": [r.get("stop_reason") for r in runs]}
    out["z"] = z
    gate_open = z["Z2"]["success"] >= PASS_MIN
    out["z2_gate_open"] = gate_open
    decisions: dict = {}
    for arm in ARMS:
        a = arms[arm]
        if a["valid"] - a["manipulation_ok"] >= 2:
            v = "INTERVENTION NOT REALIZED"
        elif not gate_open:
            v = "NOT INTERPRETED (Z2 < 3 of 4)"
        else:
            v = decide(a["success"], a["valid"])
        decisions[arm] = v
    out["decisions"] = decisions
    out["reading"] = reading(decisions["F"], decisions["L"]) if gate_open else "not interpreted: Z2 < 3 of 4"
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    s = summarize(res["ids"])
    s["wrong_classes"] = {arm: an93.wrong_classes([{**j, "status": "done"} for j in res["ids"]], arm) for arm in ARMS}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
