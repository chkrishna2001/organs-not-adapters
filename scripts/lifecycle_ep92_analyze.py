"""Episode 92 analysis (pre-registered in ep92_routing_descriptions_prereg_DRAFT.md): routable cards per description
strategy, paired on identical (skill, id) units, and the ADVANCE / NO EVIDENCE / INCONCLUSIVE rule for S1, S2, S3 against S0.
Pure functions of the units the driver writes; run once on the pulled results.json:

    python scripts/lifecycle_ep92_analyze.py kaggle-results-ep92-routing/hf/evidence/results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STRATEGIES = ("S0", "S1", "S2", "S3")
MIN_RECALL, MAX_FALSE_YES = 18, 1  # of 20 in-skill probes; of 21 negatives
ADVANCE_GAIN, NO_EVIDENCE_GAIN, MAX_BROKEN = 8, 2, 2


def routable(cell: dict) -> bool:
    """A card is routable if it says YES to >= 18 of 20 in-skill probes and to <= 1 of 21 negatives; errors are not."""
    if not cell or cell.get("error"):
        return False
    return cell["recall"] >= MIN_RECALL and cell["false_yes"] <= MAX_FALSE_YES


def complete_units(units: list) -> list:
    return [u for u in units if u.get("status") == "done" and all(s in u["strategies"] for s in STRATEGIES)]


def decide(r0: int, rx: int, broken: int) -> str:
    if rx >= r0 + ADVANCE_GAIN and broken <= MAX_BROKEN:
        return "ADVANCE"
    if rx <= r0 + NO_EVIDENCE_GAIN:
        return "NO EVIDENCE"
    return "INCONCLUSIVE"


def summarize(units: list) -> dict:
    us = complete_units(units)
    out: dict = {"units_complete": len(us), "units_total": len(units),
                 "units_incomplete": [[u.get("skill"), u.get("id")] for u in units if u not in us]}
    rt = {s: [routable(u["strategies"][s]) for u in us] for s in STRATEGIES}
    out["routable"] = {s: sum(v) for s, v in rt.items()}
    out["date_format_routable"] = {s: sum(1 for u, ok in zip(us, rt[s]) if u["skill"] == "date_format" and ok)
                                   for s in STRATEGIES}
    by_skill: dict = {}
    for s in STRATEGIES:
        for u, ok in zip(us, rt[s]):
            by_skill.setdefault(u["skill"], {}).setdefault(s, [0, 0, 0])
            c = u["strategies"][s]
            row = by_skill[u["skill"]][s]
            row[0] += ok
            row[1] += c.get("recall", 0) if not c.get("error") else 0
            row[2] += c.get("false_yes", 0) if not c.get("error") else 0
    out["by_skill_routable_recall_falseyes_summed"] = by_skill
    out["errors"] = {s: sum(1 for u in us if u["strategies"][s].get("error")) for s in STRATEGIES}
    out["decisions"] = {}
    for s in STRATEGIES[1:]:
        broken = sum(1 for a, b in zip(rt["S0"], rt[s]) if a and not b)
        out["decisions"][s] = {"verdict": decide(out["routable"]["S0"], out["routable"][s], broken),
                               "routable_S0": out["routable"]["S0"], "routable_X": out["routable"][s],
                               "cards_S0_routes_that_X_breaks": broken}
    out["best_strategy"] = max(STRATEGIES, key=lambda s: (out["routable"][s], -STRATEGIES.index(s)))
    out["any_strategy_date_format_at_least_3_of_4"] = any(v >= 3 for v in out["date_format_routable"].values())
    s1 = [u["strategies"]["S1"] for u in us if not u["strategies"]["S1"].get("error")]
    out["s1_selfcheck_accepted_vs_routable"] = {
        "accepted": sum(1 for c in s1 if (c.get("report") or {}).get("accepted")),
        "accepted_and_routable": sum(1 for c in s1 if (c.get("report") or {}).get("accepted") and routable(c)),
        "routable": sum(1 for c in s1 if routable(c))}
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(summarize(res["units"]), indent=1))


if __name__ == "__main__":
    main()
