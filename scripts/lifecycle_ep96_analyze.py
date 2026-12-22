"""Episode 96 analysis (pre-registered in ep96_core_owns_card_and_check_prereg_DRAFT.md): the R (routing), A (answer
check) and J (journey) verdicts, T-config / T-date, and what the core decided about its cards and checks. Pure functions
of what scripts/lifecycle_ep96_journey_run.py writes; run once on the pulled results.json:

    python scripts/lifecycle_ep96_analyze.py kaggle-results-ep96-journey/hf/evidence/results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep95_analyze as an95  # noqa: E402

SKILLS = an95.SKILLS
ACCEPT_MIN, REJECT_MIN = 0.95, 0.80


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def routing_test_leak(stage: dict) -> bool:
    used = set((stage.get("card") or {}).get("test_inputs") or [])
    return bool(used & set(stage.get("held_out_queries") or []))


def card_outcome(stage: dict) -> dict:
    card = stage.get("card") or {}
    versions = card.get("versions") or []
    scores = {v["version"]: sum(v["test"][g][0] for g in ("own", "earlier", "negative"))
              for v in versions if v.get("test")}
    published = card.get("published_version") if stage.get("published_card") else None
    return {"published": bool(stage.get("published_card")), "published_version": published,
            "versions": len(versions), "unparsed": sum(1 for v in versions if v.get("card") is None),
            "distinct_cards": len({json.dumps(v["card"], sort_keys=True) for v in versions if v.get("card")}),
            "tests": [None if not v.get("test") else {g: v["test"][g] for g in ("own", "earlier", "negative")}
                      for v in versions],
            "published_is_best_tested": None if published is None else scores[published] == max(scores.values()),
            "no_decision": card.get("no_decision")}


def check_outcome(stage: dict, audit: dict | None) -> dict:
    check = stage.get("check") or {}
    served = ((stage.get("published_card") or {}).get("answer_check")) or {}
    adopted = served.get("kind") not in (None, "refuse_all")
    out = {"adopted": adopted, "kind": served.get("kind"), "floor": check.get("floor"),
           "checks": [{"number": c["number"], "kind": c["kind"],
                       **{k: c["measure"][k] for k in ("accepted_right", "n_right", "rejected_wrong", "n_wrong",
                                                       "program_errors")}} for c in check.get("checks") or []],
           "no_decision": check.get("no_decision"), "accept": None, "reject": None, "standard_accept": None,
           "standard_reject": None, "works": False}
    if audit:
        s, st = audit["served"], audit["standard"]
        out.update(accept=_ratio(s["accepted_correct"], s["n_correct"]), reject=_ratio(s["rejected_wrong"], s["n_wrong"]),
                   standard_accept=_ratio(st["accepted_correct"], st["n_correct"]),
                   standard_reject=_ratio(st["rejected_wrong"], st["n_wrong"]),
                   organ_wrong=[s["organ_wrong_rejected"], s["n_organ_wrong"]])
        out["works"] = bool(adopted and out["accept"] is not None and out["accept"] >= ACCEPT_MIN
                            and out["reject"] is not None and out["reject"] >= REJECT_MIN)
    return out


def journey_outcome(j: dict, weights_verified: bool) -> dict:
    out = an95.journey_outcome(j, weights_verified)  # gaps, LEARNED, ANSWERED, wrong organ, out of scope, persistence
    stages = j.get("stages") or {}
    why = out["fail_reasons"]
    ck = j.get("date_checkpoint") or {}
    unchanged = bool(ck.get("before") and ck.get("before") == ck.get("after"))
    if not unchanged:
        why.append("date checkpoint changed or missing")
    leak = any(routing_test_leak(s) for s in stages.values())
    ran = j.get("status") == "done" and j.get("probe_status") == "done" and len(stages) == 2
    valid = bool(ran and not leak and all(o["valid"] for o in out["skills"].values()))
    probes = j.get("probes") or []
    routing = out["routing"]
    oos = j.get("oos") or []
    r_why = [f"{s} not ROUTED" for s in SKILLS if not routing[s]["ROUTED"]]
    if any(routing[s]["wrong_organ"] for s in SKILLS) or len(probes) != 2 * an95.N_PROBES:
        r_why.append("wrong-organ route or probes incomplete")
    if len(oos) != an95.N_OOS or any(x["organ"] is not None for x in oos):
        r_why.append("out-of-scope not all UNKNOWN")
    cards = {s: card_outcome(stages[s]) for s in SKILLS if s in stages}
    checks = {s: check_outcome(stages[s], (j.get("audit") or {}).get(s)) for s in SKILLS if s in stages}
    a_why = [f"{s}: " + ("no organ" if not stages.get(s, {}).get("registered") else
                         "no published card" if not cards.get(s, {}).get("published") else
                         "no adopted check" if not checks[s]["adopted"] else
                         f"accept {checks[s]['accept']}, reject {checks[s]['reject']}")
             for s in SKILLS if not checks.get(s, {}).get("works")]
    before = sum(1 for p in j.get("probes_before") or [] if p["exact"])
    after = routing["date_format"]["exact"]
    out.update(valid=valid, success=bool(valid and not why), test_leak=leak, date_unchanged=unchanged, cards=cards,
               checks=checks,
               R={"valid": valid, "success": bool(valid and not r_why), "fail_reasons": r_why},
               A={"valid": bool(valid and j.get("audit_status") == "done"),
                  "success": bool(valid and j.get("audit_status") == "done" and not a_why), "fail_reasons": a_why},
               earlier_skill={"date_exact_before": before, "date_exact_after": after,
                              "answered_before": before >= an95.ANSWERED_MIN,
                              "still_working": before >= an95.ANSWERED_MIN and after >= an95.ANSWERED_MIN})
    return out


def reading(r: str, a: str) -> str:
    if r == "PASS" and a == "PASS":
        return "with these tools the core makes its organs reachable and checks their answers"
    if r == "PASS":
        return "the core makes its organs reachable; its answer check is not shown to work"
    if a == "PASS":
        return "the core's answer check works; it does not reliably make its organs reachable"
    return "these tools did not move either stage into the core"


def constant_decisions(outs: dict) -> list[str]:
    """Card and check choices that were the same in every cell ('not shown to depend on evidence')."""
    flags = []
    for name, pick in (("published_version", lambda o, s: o["cards"][s]["published_version"]),
                       ("check_kind", lambda o, s: o["checks"][s]["kind"]),
                       ("confidence_floor", lambda o, s: o["checks"][s]["floor"])):
        values = [pick(o, s) for o in outs.values() for s in SKILLS if s in o["cards"]]
        values = [v for v in values if v is not None]
        if len(values) > 1 and len(set(values)) == 1:
            flags.append(name)
    return flags


def summarize(ids: list, weights_verified: bool) -> dict:
    outs = {j.get("id"): journey_outcome(j, weights_verified) for j in ids}
    out: dict = {"ids_done": sum(j.get("status") == "done" for j in ids), "ids_total": len(ids),
                 "ids": {str(k): v for k, v in outs.items()}}
    verdicts = {}
    for name, get in (("R", lambda o: o["R"]), ("A", lambda o: o["A"]), ("J", lambda o: o)):
        got = [get(o) for o in outs.values()]
        succ, n = sum(g["success"] for g in got), sum(g["valid"] for g in got)
        verdicts[name] = {"successes": succ, "valid": n, "verdict": an95.decide(succ, n)}
    for name, skill in (("T-config", "config_format"), ("T-date", "date_format")):
        got = [o["skills"][skill] for o in outs.values() if skill in o["skills"]]
        succ, n = sum(g["learned"] for g in got), sum(g["valid"] for g in got)
        verdicts[name] = {"successes": succ, "valid": n, "verdict": an95.decide(succ, n)}
    out["verdicts"] = verdicts
    out["reading"] = reading(verdicts["R"]["verdict"], verdicts["A"]["verdict"])
    out["silent_failures"] = sum(s["silent_failure"] for o in outs.values() for s in o["skills"].values())
    out["false_refusals"] = sum(s["false_refusals"] for o in outs.values() for s in o["skills"].values())
    out["earlier_skill"] = {"still_working": sum(o["earlier_skill"]["still_working"] for o in outs.values()),
                            "answered_before": sum(o["earlier_skill"]["answered_before"] for o in outs.values())}
    out["constant_card_check_decisions"] = constant_decisions(outs)
    out["decisions"] = an95.decisions_made(ids)
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(summarize(res["ids"], bool(res.get("weights_verified_after"))), indent=1))


if __name__ == "__main__":
    main()
