"""Episode 93 analysis (pre-registered in ep93_data_ladder_prereg_DRAFT.md): per-arm successes on the 120 fresh queries, the Z
interpretation gate, the ADVANCE / NO EVIDENCE / INCONCLUSIVE rule for B, C, D against A, manipulation checks and the label
audit. Pure functions of what the driver writes (scripts/lifecycle_ep93_ladder_run.py); run once on the pulled results.json:

    python scripts/lifecycle_ep93_analyze.py kaggle-results-ep93-ladder/hf/evidence/results.json
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lifecycle_ep90_analyze as an90  # noqa: E402  (parse_config_query, classify_answer)
from organism.eval.skills import config_format as true_config_format  # noqa: E402

ARMS = ("A", "B", "C", "D")
Z_ARMS = ("Z1", "Z2")
SUCCESS_E, SILENT_E = 0.80, 0.50
MIN_TTR = 0.70
LARGE_PARTIAL, NO_PARTIAL = 0.20, 0.05
Z_GATE_MIN = 3


def acc(rows: list):
    return sum(1 for r in rows if r[2] == r[1]) / len(rows) if rows else None


def final_round(stage: dict):
    rounds = stage.get("rounds") or []
    return rounds[-1] if rounds else None


def stage_outcome(stage: dict) -> dict:
    """The arm's final organ = the last round's model (the registered one if the arm registered)."""
    r = final_round(stage)
    e_final = acc(r["E"]) if r else None
    e_best = max((acc(x["E"]) for x in stage.get("rounds", [])), default=None)
    registered = bool(stage.get("registered"))
    return {"registered": registered, "E_final": e_final, "E_best": e_best, "rounds": len(stage.get("rounds") or []),
            "success": bool(registered and e_final is not None and e_final >= SUCCESS_E),
            "silent_failure": bool(registered and e_final is not None and e_final < SILENT_E)}


def stage_summary(stage: dict) -> str:
    o = stage_outcome(stage)
    return f"reg={int(o['registered'])},E={None if o['E_final'] is None else round(o['E_final'], 3)}"


def longest(query: str):
    p = an90.parse_config_query(query)
    return max(len(v) for v in p.values()) if p else None


def split_by_longest(stages: list) -> dict:
    tot: dict = {}
    for st in stages:
        r = final_round(st)
        if not r:
            continue
        for q, gold, got in r["E"]:
            m = longest(q)
            if m is None:
                continue
            t = tot.setdefault("E <=3" if m <= 3 else "E >=4", [0, 0])
            t[0] += 1
            t[1] += got == gold
    return {k: {"n": n, "acc": round(c / n, 4)} for k, (n, c) in sorted(tot.items())}


def pool_ttr(stage: dict):
    pool = stage.get("pool") or []
    if not pool or not pool[0].get("examples"):
        return None
    vals = [v for q, _a in pool[0]["examples"] for v in an90.parse_config_query(q).values()]
    return len(set(vals)) / len(vals) if vals else None


def manipulation(arm: str, stage: dict) -> dict:
    """B: 20 seeds were given. C/D: the first pool is exactly supplied inputs (accepted ones) with value type-token ratio >= 0.70.
    D: every gate round used 30 items. A: 5 seeds."""
    n_seeds = len(stage.get("seeds") or [])
    if arm == "A":
        return {"ok": n_seeds == 5}
    if arm == "B":
        return {"ok": n_seeds == 20}
    supply, pool = stage.get("supply") or [], stage.get("pool") or []
    if not supply or not pool or not supply[0].get("labeled"):
        return {"ok": False, "reason": "no supply log or pool"}
    accepted = {q for q, _l, ok in supply[0]["labeled"] if ok}
    pool_q = {q for q, _a in pool[0]["examples"]}
    ttr = pool_ttr(stage)
    out = {"pool_subset_of_supply": bool(pool_q) and pool_q <= accepted, "ttr": None if ttr is None else round(ttr, 4)}
    ok = out["pool_subset_of_supply"] and ttr is not None and ttr >= MIN_TTR and n_seeds == 5
    if arm == "D":
        rounds = stage.get("rounds") or []
        out["gate_used_30"] = bool(rounds) and all(r.get("n_gate_items") == 30 for r in rounds)
        ok = ok and out["gate_used_30"]
    out["ok"] = bool(ok)
    return out


def label_audit(stage: dict) -> dict:
    """Read-only: labels the core produced for supplied inputs, against the true function (never used by the run)."""
    offered = accepted = accepted_correct = correct_any = 0
    for call in stage.get("supply") or []:
        for q, label, ok in call.get("labeled", []):
            offered += 1
            try:
                truth = true_config_format(q.split(": ", 1)[1])
            except Exception:  # noqa: BLE001
                truth = None
            correct_any += label == truth
            accepted += bool(ok)
            accepted_correct += bool(ok) and label == truth
    return {"offered": offered, "accepted": accepted, "accepted_correct": accepted_correct,
            "label_correct_before_filter": correct_any,
            "accepted_precision": None if not accepted else round(accepted_correct / accepted, 4)}


def decide_arm(s_x: int, s_a: int) -> str:
    if s_x >= 3 and s_x >= s_a + 2:
        return "ADVANCE"
    if s_x <= s_a:
        return "NO EVIDENCE"
    return "INCONCLUSIVE"


def partial_reading(diff):
    if diff is None:
        return "not computable"
    return "large partial effect" if diff >= LARGE_PARTIAL else "no partial effect" if diff < NO_PARTIAL else "small partial effect"


def summarize(ids: list) -> dict:
    done = [j for j in ids if j.get("status") == "done"]
    out: dict = {"ids_done": len(done), "ids_total": len(ids), "ids_not_done": [j.get("id") for j in ids if j not in done]}
    arms: dict = {}
    for arm in ARMS:
        stages = [j["stages"][arm] for j in done if arm in j.get("stages", {})]
        outs = [stage_outcome(s) for s in stages]
        mans = [manipulation(arm, s) for s in stages]
        arms[arm] = {
            "stages": len(stages), "registered": sum(o["registered"] for o in outs), "success": sum(o["success"] for o in outs),
            "silent_failures": sum(o["silent_failure"] for o in outs),
            "E_final": [None if o["E_final"] is None else round(o["E_final"], 4) for o in outs],
            "E_best": [None if o["E_best"] is None else round(o["E_best"], 4) for o in outs],
            "manipulation_ok": sum(m["ok"] for m in mans), "manipulation": mans,
            "split_by_longest_value": split_by_longest(stages),
            "label_audit": [label_audit(s) for s in stages] if arm in ("C", "D") else None,
            "pool_ttr": [None if (t := pool_ttr(s)) is None else round(t, 4) for s in stages],
            "organ_params": [s.get("organ_params") for s in stages]}
    out["arms"] = arms
    z: dict = {}
    for name in Z_ARMS:
        runs = [j["z"][name] for j in done if name in j.get("z", {})]
        e = [r.get("E_accuracy") for r in runs]
        z[name] = {"runs": len(runs), "errors": sum(1 for r in runs if r.get("error")),
                   "E_accuracy": [None if x is None else round(x, 4) for x in e],
                   "success": sum(1 for x in e if x is not None and x >= SUCCESS_E),
                   "epochs": [r.get("epochs") for r in runs], "stop_reason": [r.get("stop_reason") for r in runs]}
    out["z"] = z
    out["date_control_registered"] = sum(1 for j in done if (j.get("date_control") or {}).get("registered"))
    gate_open = z["Z2"]["success"] >= Z_GATE_MIN
    out["z2_gate_open"] = gate_open
    out["z1_succeeds"] = z["Z1"]["success"] >= Z_GATE_MIN
    a_succ = arms["A"]["success"]
    decisions: dict = {}
    for arm in ARMS[1:]:
        if arms[arm]["stages"] and (arms[arm]["stages"] - arms[arm]["manipulation_ok"]) >= 2:
            v = "INTERVENTION NOT REALIZED"
        elif not gate_open:
            v = "NOT INTERPRETED (organ training binds: Z2 < 3 of 4)"
        else:
            v = decide_arm(arms[arm]["success"], a_succ)
        ea, ex = [x for x in arms["A"]["E_final"] if x is not None], [x for x in arms[arm]["E_final"] if x is not None]
        diff = statistics.median(ex) - statistics.median(ea) if ea and ex else None
        decisions[arm] = {"verdict": v, "success_X": arms[arm]["success"], "success_A": a_succ,
                          "median_E_final_diff_vs_A": None if diff is None else round(diff, 4),
                          "partial_effect": partial_reading(diff)}
    out["decisions"] = decisions
    out["advancing_arms"] = [a for a, d in decisions.items() if d["verdict"] == "ADVANCE"]
    return out


def wrong_classes(ids: list, arm: str) -> dict:
    c: Counter = Counter()
    for j in ids:
        if j.get("status") != "done" or arm not in j.get("stages", {}):
            continue
        r = final_round(j["stages"][arm])
        for q, gold, got in (r["E"] if r else []):
            if got != gold:
                c[an90.classify_answer(q, gold, got)["class"]] += 1
    return dict(c)


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    s = summarize(res["ids"])
    s["wrong_classes"] = {arm: wrong_classes(res["ids"], arm) for arm in ARMS}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
