"""Episode 95 analysis (pre-registered in ep95_core_decides_journey_prereg_DRAFT.md): LEARNED / ROUTED / ANSWERED per skill,
journey success, the T-config, T-date and J verdicts, the reading table, and what the core decided. Pure functions of what
scripts/lifecycle_ep95_journey_run.py writes; run once on the pulled results.json:

    python scripts/lifecycle_ep95_analyze.py kaggle-results-ep95-journey/hf/evidence/results.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

SKILLS = ("date_format", "config_format")
N_IDS, PASS_MIN, FAIL_MAX = 4, 3, 1
LEARNED_E, SILENT_E, ROUTED_MIN, ANSWERED_MIN = 0.80, 0.50, 18, 16
N_PROBES, N_OOS = 20, 5
DECISION_KINDS = ("data_amount", "organ_size", "batch_size", "lr", "weight_decay", "max_epochs", "remediation",
                  "train_supervise")


def accuracy(rows: list) -> float | None:
    return sum(1 for _q, gold, got in rows if gold == got) / len(rows) if rows else None


def no_decision(stage: dict) -> bool:
    return bool((stage.get("trace") or {}).get("no_decision"))


def validity(stage: dict) -> tuple[bool, str | None]:
    """An errored cell is invalid. Every pool query must be a supplied input the labelling accepted, and no user-validation
    or evaluation query may be in any pool. A timeout is a recorded result."""
    if (stage.get("acq") or {}).get("status") == "error":
        return False, "error"
    accepted = {q for call in stage.get("supply") or [] for q, _l, ok in call.get("labeled", []) if ok}
    pool_q = {q for call in stage.get("pool") or [] for q, _a in call.get("examples", [])}
    if not pool_q <= accepted:
        return False, "pool query that is not an accepted supplied input"
    if pool_q & set(stage.get("held_out_queries") or []):
        return False, "held-out query in a pool"
    return True, None


def skill_outcome(stage: dict) -> dict:
    rounds = stage.get("rounds") or []
    registered = bool(stage.get("registered"))
    e_final = accuracy(rounds[-1]["E"]) if rounds else None
    ok, why = validity(stage)
    return {"valid": ok, "invalid_reason": why, "registered": registered, "no_decision": no_decision(stage),
            "E_final": None if e_final is None else round(e_final, 4), "rounds": len(rounds),
            "learned": bool(ok and registered and e_final is not None and e_final >= LEARNED_E and not no_decision(stage)),
            "silent_failure": bool(registered and e_final is not None and e_final < SILENT_E),
            "false_refusals": sum(1 for r in rounds if not r["passed"] and accuracy(r["E"]) >= LEARNED_E)}


def routing_outcome(probes: list, skill: str) -> dict:
    mine = [p for p in probes if p["skill"] == skill]
    routed = sum(1 for p in mine if p["routed_organ"] == skill)
    exact = sum(1 for p in mine if p["exact"])
    return {"probes": len(mine), "routed": routed, "exact": exact,
            "wrong_organ": sum(1 for p in mine if p["routed_organ"] not in (None, skill)),
            "unverified": sum(1 for p in mine if p["routed_organ"] == skill and not p["verified"]),
            "ROUTED": routed >= ROUTED_MIN, "ANSWERED": exact >= ANSWERED_MIN}


def journey_outcome(j: dict, weights_verified: bool) -> dict:
    stages = j.get("stages") or {}
    skills = {s: skill_outcome(stages[s]) for s in SKILLS if s in stages}
    probes = j.get("probes") or []
    routing = {s: routing_outcome(probes, s) for s in SKILLS}
    why = []
    gaps = j.get("gap_checks") or {}
    for key in ("empty_registry", "before_config"):
        if key not in gaps or gaps[key].get("organ") is not None:
            why.append(f"gap check {key} not UNKNOWN")
    for s in SKILLS:
        if not skills.get(s, {}).get("learned"):
            why.append(f"{s} not LEARNED")
        if not routing[s]["ANSWERED"]:
            why.append(f"{s} not ANSWERED")
    if any(routing[s]["wrong_organ"] for s in SKILLS):
        why.append("wrong-organ route")
    oos = j.get("oos") or []
    if len(oos) != N_OOS or any(x["organ"] is not None for x in oos):
        why.append("out-of-scope not all UNKNOWN")
    same = j.get("persistence") or []
    if len(same) != 2 * N_PROBES or not all(same):
        why.append("persistence answers differ or incomplete")
    if not weights_verified:
        why.append("core weights not verified after the run")
    valid = j.get("status") == "done" and len(skills) == 2 and all(o["valid"] for o in skills.values())
    return {"valid": valid, "success": bool(valid and not why), "fail_reasons": why, "skills": skills, "routing": routing}


def decide(successes: int, n_valid: int) -> str:
    """Out of 4. A cell that is invalid or not run could have gone either way, so FAIL needs successes plus those cells to
    stay at or below 1."""
    if successes >= PASS_MIN:
        return "PASS"
    if successes + (N_IDS - n_valid) <= FAIL_MAX:
        return "FAIL"
    return "INCONCLUSIVE"


def reading(t_config: str, journey: str) -> str:
    if t_config == "PASS" and journey == "PASS":
        return "the core, given the user's data, runs the listed decisions end to end for these two skills"
    if t_config == "PASS":
        return "the core manages data volume and training; report which journey stage broke"
    if t_config == "FAIL":
        return "the core does not manage the data volume or the training well enough here"
    return "inconclusive"


def decisions_made(ids: list) -> dict:
    """Every core answer per kind and skill, and the pre-registered 'not shown to depend on evidence' flags."""
    out: dict = {}
    for skill in SKILLS:
        per: dict = {k: [] for k in DECISION_KINDS}
        bounds = []
        for j in ids:
            for d in ((j.get("stages") or {}).get(skill, {}).get("trace") or {}).get("decisions", []):
                if d.get("kind") in per:
                    per[d["kind"]].append(d.get("choice") if d.get("consumed") else None)
                    if d.get("kind") == "data_amount" and d.get("consumed"):
                        bounds.append(d.get("choice") in (d.get("low"), d.get("high")))
        flags = {k: len(set(v)) == 1 for k, v in per.items() if len(v) > 1 and k not in ("remediation", "train_supervise")}
        out[skill] = {"counts": {k: dict(Counter(str(x) for x in v)) for k, v in per.items()},
                      "constant": sorted(k for k, f in flags.items() if f),
                      "all_amounts_at_a_bound": bool(bounds) and all(bounds),
                      "unparsed": {k: sum(1 for x in v if x is None) for k, v in per.items() if any(x is None for x in v)}}
    amounts = [d.get("choice") for j in ids for s in SKILLS
               for d in ((j.get("stages") or {}).get(s, {}).get("trace") or {}).get("decisions", [])
               if d.get("kind") == "data_amount" and d.get("consumed")]
    out["every_amount_identical"] = len(amounts) > 1 and len(set(amounts)) == 1
    return out


def summarize(ids: list, weights_verified: bool) -> dict:
    outs = {j.get("id"): journey_outcome(j, weights_verified) for j in ids}
    out: dict = {"ids_done": sum(j.get("status") == "done" for j in ids), "ids_total": len(ids),
                 "ids": {str(k): v for k, v in outs.items()}}
    verdicts = {}
    for name, skill in (("T-config", "config_format"), ("T-date", "date_format")):
        got = [o["skills"][skill] for o in outs.values() if skill in o["skills"]]
        succ, n = sum(g["learned"] for g in got), sum(g["valid"] for g in got)
        verdicts[name] = {"successes": succ, "valid": n, "verdict": decide(succ, n)}
    succ, n = sum(o["success"] for o in outs.values()), sum(o["valid"] for o in outs.values())
    verdicts["J"] = {"successes": succ, "valid": n, "verdict": decide(succ, n)}
    out["verdicts"] = verdicts
    out["reading"] = reading(verdicts["T-config"]["verdict"], verdicts["J"]["verdict"])
    out["silent_failures"] = sum(s["silent_failure"] for o in outs.values() for s in o["skills"].values())
    out["false_refusals"] = sum(s["false_refusals"] for o in outs.values() for s in o["skills"].values())
    out["decisions"] = decisions_made(ids)
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(summarize(res["ids"], bool(res.get("weights_verified_after"))), indent=1))


if __name__ == "__main__":
    main()
