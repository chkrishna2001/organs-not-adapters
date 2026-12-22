"""Episode 91 analysis (pre-registered in ep91_value_fill_prereg_DRAFT.md): the manipulation check, the primary decision
(T versus C `config_format` successes over completed pairs) and secondary outcomes S1-S5. Pure functions of the
journeys the driver writes (scripts/lifecycle_ep91_valuefill_run.py); run once on the pulled results.json:

    python scripts/lifecycle_ep91_analyze.py kaggle-results-ep91-valuefill/hf/evidence/results.json
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep90_analyze as an90  # noqa: E402  (parse_config_query, best_round, classify_answer)

SKILLS = ("date_format", "config_format")
MANIP_MIN_REVALUED, MANIP_MAX_LEN_TVD, MANIP_MIN_TTR = 0.80, 0.10, 0.70
S1_LARGE, S1_NONE = 0.20, 0.05
SILENT_BELOW = 3


def acc(items: list) -> float | None:
    return sum(1 for x in items if x[2] == x[1]) / len(items) if items else None


def manipulation(stage: dict) -> dict:
    """Pre-registered check on a T journey's FIRST config pool: >= 80% of the collected survivors re-valued, value
    lengths within TVD 0.10 of uniform over the seed-observed range, type-token ratio of the values >= 0.70."""
    calls, pool = stage.get("value_fill") or [], stage.get("pool") or []
    if not calls or not pool:
        return {"ok": False, "reason": "no value_fill log or no pool"}
    c = calls[0]
    if not c.get("slots") or c.get("disabled"):
        return {"ok": False, "reason": c.get("disabled") or c.get("reason")}
    share = c["n_out"] / c["n_in"] if c.get("n_in") else 0.0
    vals = [v for q, _a in pool[0]["examples"] for v in an90.parse_config_query(q).values()]
    n = len(vals)
    if not n:
        return {"ok": False, "reason": "empty pool", "revalued_share": round(share, 4)}
    lo, hi = c["min_len"], c["max_len"]
    k = hi - lo + 1
    lens = Counter(len(v) for v in vals)
    tvd = 0.5 * sum(abs(lens.get(L, 0) / n - (1 / k if lo <= L <= hi else 0.0)) for L in set(lens) | set(range(lo, hi + 1)))
    ttr = len(set(vals)) / n
    return {"ok": bool(share >= MANIP_MIN_REVALUED and tvd <= MANIP_MAX_LEN_TVD and ttr >= MANIP_MIN_TTR),
            "revalued_share": round(share, 4), "length_tvd": round(tvd, 4), "ttr": round(ttr, 4), "range": [lo, hi]}


def best_round_o120(stage: dict) -> float | None:
    r = an90.best_round(stage.get("rounds", []))
    return acc(r["O20"] + r["O100"]) if r else None


def longest(query: str) -> int | None:
    p = an90.parse_config_query(query)
    return max(len(v) for v in p.values()) if p else None


def split_by_longest(stages: list) -> dict:
    """Best-round accuracy pooled over stages, by the longest value in the query (<= 3 letters / >= 4 letters)."""
    tot: dict = {}
    for st in stages:
        r = an90.best_round(st.get("rounds", []))
        if not r:
            continue
        for name, items in (("V", r["V"]), ("O120", r["O20"] + r["O100"])):
            for q, gold, got in items:
                m = longest(q)
                if m is None:
                    continue
                t = tot.setdefault(f"{name} {'<=3' if m <= 3 else '>=4'}", [0, 0])
                t[0] += 1
                t[1] += got == gold
    return {k: {"n": n, "acc": round(c / n, 4)} for k, (n, c) in sorted(tot.items())}


def decide(t: int, c: int, n_pairs: int, t_journeys: int, manip_ok: int) -> dict:
    manip_fail = t_journeys - manip_ok
    if manip_fail >= 2:
        verdict = "INTERVENTION NOT REALIZED"
    elif t <= c:
        verdict = "NO EVIDENCE OF EFFECT"
    elif t >= 3 and t - c >= 2 and manip_ok >= 3:
        verdict = "ADVANCE"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "T": t, "C": c, "pairs_completed": n_pairs, "manipulation_ok_T": manip_ok,
            "note": None if n_pairs == 4 else f"only {n_pairs} of 4 pairs completed"}


def s1_reading(t_vals: list, c_vals: list) -> dict:
    if not t_vals or not c_vals:
        return {"reading": "not computable"}
    mt, mc = statistics.median(t_vals), statistics.median(c_vals)
    diff = mt - mc
    return {"median_T": round(mt, 4), "median_C": round(mc, 4), "diff": round(diff, 4),
            "reading": "large partial effect" if diff >= S1_LARGE else "no partial effect" if diff < S1_NONE
            else "small partial effect"}


def summarize(journeys: list) -> dict:
    by_pair: dict = {}
    for j in journeys:
        if j.get("status") == "done":
            by_pair.setdefault(j["pair"], {})[j["arm"]] = j
    complete = {p: v for p, v in by_pair.items() if set(v) == {"T", "C"}}
    out: dict = {"pairs_completed": len(complete), "pairs_not_complete": sorted(set(by_pair) - set(complete))}
    o120 = {"T": [], "C": []}
    for arm in ("T", "C"):
        js = [v[arm] for v in complete.values()]
        cfg = [j["stages"]["config_format"] for j in js]
        for st in cfg:
            x = best_round_o120(st)
            if x is not None:
                o120[arm].append(x)
        out[arm] = {
            "journeys": len(js),
            "config_success": sum(1 for j in js if j["skill"]["config_format"]["success"]),
            "config_registered": sum(1 for j in js if j["skill"]["config_format"]["registered"]),
            "date_success": sum(1 for j in js if j["skill"]["date_format"]["success"]),
            "date_registered": sum(1 for j in js if j["skill"]["date_format"]["registered"]),
            "date_routed_correct": sum(j["skill"]["date_format"]["routed_correct"] for j in js),
            "silent_failures": sum(1 for j in js for s in SKILLS if j["skill"][s]["silent_failure"]),
            "journeys_passed": sum(1 for j in js if j.get("pass")),
            "manipulation_ok": sum(1 for st in cfg if manipulation(st)["ok"]) if arm == "T" else None,
            "o120_best_round": [round(x, 4) for x in o120[arm]],
            "split_by_longest_value": split_by_longest(cfg),
        }
    out["manipulation_T"] = [manipulation(v["T"]["stages"]["config_format"]) for v in complete.values()]
    out["decision"] = decide(out["T"]["config_success"], out["C"]["config_success"], len(complete), out["T"]["journeys"],
                             out["T"]["manipulation_ok"] or 0)
    out["s1_partial_effect"] = s1_reading(o120["T"], o120["C"])
    out["date_harm_flag"] = out["T"]["date_registered"] <= out["C"]["date_registered"] - 2
    return out


def wrong_classes(journeys: list, arm: str) -> dict:
    """S4: Ep90 error classes over every wrong fresh answer in the arm's config stages."""
    c: Counter = Counter()
    for j in journeys:
        if j.get("status") != "done" or j["arm"] != arm:
            continue
        for r in j["stages"]["config_format"].get("rounds", []):
            for q, gold, got in r["O20"] + r["O100"]:
                if got != gold:
                    c[an90.classify_answer(q, gold, got)["class"]] += 1
    return dict(c)


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    s = summarize(res["journeys"])
    s["wrong_classes"] = {arm: wrong_classes(res["journeys"], arm) for arm in ("T", "C")}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
