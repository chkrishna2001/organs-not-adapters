"""Episode 98 analysis (pre-registered in ep98_reasoned_decision_prereg_DRAFT.md): EV and INT from the decision battery,
L from the replayed live decisions, J-checked, and the Ep97 journey outcomes (J, U, R, A, T-config, T-date). Pure
functions of what scripts/lifecycle_ep98_journey_run.py writes; run once on the pulled evidence:

    python scripts/lifecycle_ep98_analyze.py kaggle-results-ep98-journey/hf/evidence/results.json \\
        kaggle-results-ep98-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep97_analyze as an97  # noqa: E402

N_PAIRS, N_GROUPS = 52, 24
EV_PASS, EV_FAIL = 0.75, 0.25
INT_MARGIN = 0.20
L_STABLE, L_UNSTABLE = 0.75, 0.25
EPS = 1e-9


def _same(values: list) -> bool:
    """All present and equal (an unreadable choice never counts as agreement)."""
    return bool(values) and values[0] is not None and all(v == values[0] for v in values)


def battery_measures(rows: list[dict]) -> dict:
    """E (good option chosen with original AND swapped measurements), I (rotation invariance), P (letter constancy)."""
    pairs: dict = {}
    groups: dict = {}
    for r in rows:
        pairs.setdefault((r["scenario"], r["shift"]), {})[r["variant"]] = r["choice"] == r["good"]
        groups.setdefault((r["scenario"], r["variant"]), []).append(r)

    def measures(kind: str | None) -> dict:
        ids = {r["scenario"] for r in rows if kind is None or r["type"] == kind}
        p = [v for (s, _), v in pairs.items() if s in ids]
        g = [v for (s, _), v in groups.items() if s in ids]
        followed = sum(bool(v.get("original") and v.get("swapped")) for v in p)
        invariant = sum(_same([x["choice"] for x in v]) for v in g)
        constant = sum(_same([x["letter"] for x in v]) for v in g)
        mine = [r for r in rows if r["scenario"] in ids]
        return {"pairs": len(p), "followed": followed, "E": followed / len(p) if p else None,
                "groups": len(g), "invariant": invariant, "I": invariant / len(g) if g else None,
                "constant_letter": constant, "P": constant / len(g) if g else None,
                "chose_good": sum(r["choice"] == r["good"] for r in mine), "decisions": len(mine),
                "unreadable": sum(r["choice"] is None for r in mine)}

    return {"all": measures(None), "by_type": {k: measures(k) for k in sorted({r["type"] for r in rows})}}


def ev_verdict(e: float, i: float) -> str:
    if e >= EV_PASS - EPS and i >= EV_PASS - EPS:
        return "PASS"
    return "FAIL" if e <= EV_FAIL + EPS else "INCONCLUSIVE"


def int_verdict(reasoned: float, letter: float) -> str:
    d = reasoned - letter
    if d >= INT_MARGIN - EPS:
        return "HELPS"
    return "HURTS" if d <= -INT_MARGIN + EPS else "NO CLEAR DIFFERENCE"


def battery_outcome(battery: dict | None) -> dict:
    out: dict = {"EV": {"verdict": "NOT MEASURED"}, "INT": {"verdict": "NOT MEASURED"}, "interfaces": {}}
    menu = (battery or {}).get("menu") or {}
    for name, rows in menu.items():
        m = battery_measures(rows)
        floors = ((battery or {}).get("floor") or {}).get(name) or []
        out["interfaces"][name] = {**m, "floor_separates": sum(f["separates"] for f in floors), "floors": len(floors)}
    complete = {n for n, v in out["interfaces"].items()
                if v["all"]["pairs"] == N_PAIRS and v["all"]["groups"] == N_GROUPS
                and v["all"]["decisions"] == 2 * N_PAIRS}
    if "reasoned" in complete:
        m = out["interfaces"]["reasoned"]["all"]
        out["EV"] = {"verdict": ev_verdict(m["E"], m["I"]), "E": m["E"], "I": m["I"], "P": m["P"],
                     "follows_layout": m["P"] >= 0.5}
    if {"reasoned", "letter"} <= complete:
        a, b = (out["interfaces"][n]["all"]["E"] for n in ("reasoned", "letter"))
        out["INT"] = {"verdict": int_verdict(a, b), "E_reasoned": a, "E_letter": b}
    return out


def live_stability(ids: list, valid: set) -> dict:
    """L over the replayed live decisions of valid ids."""
    total = stable = reproduced = unreadable = 0
    kinds: dict = {}
    for j in ids:
        if j.get("id") not in valid:
            continue
        for r in j.get("replays") or []:
            total += 1
            same = _same([x["choice"] for x in r["rotations"]])
            stable += same
            live = r["rotations"][r["live_shift"] % len(r["rotations"])]
            reproduced += live["choice"] == r["live_choice"]
            unreadable += sum(x["choice"] is None for x in r["rotations"])
            k = kinds.setdefault(r["kind"], [0, 0])
            k[0] += same
            k[1] += 1
    share = stable / total if total else None
    verdict = ("NOT MEASURED" if share is None else "STABLE" if share >= L_STABLE - EPS
               else "UNSTABLE" if share <= L_UNSTABLE + EPS else "MIXED")
    return {"decisions": total, "stable": stable, "L": share, "verdict": verdict, "live_choice_reproduced": reproduced,
            "unreadable_replays": unreadable, "by_kind": kinds}


def live_choices(ids: list) -> list[dict]:
    return [{"id": j.get("id"), "skill": s, "kind": r["kind"], "choice": r["choice"], "shift": r["shift"]}
            for j in ids for s, stage in (j.get("stages") or {}).items() for r in stage.get("live_decisions") or []]


def reading(ev: str, journey: str) -> str:
    if ev == "PASS" and journey == "PASS":
        return "with room to reason, the core's choices follow the evidence and it completes the journey"
    if ev == "PASS":
        return "choices follow clear evidence, but the journey is still not reliable"
    if journey == "PASS":
        return "the journey completes; choices are not shown to follow the evidence"
    return "the reasoned interface does not give evidence-following choices or a reliable journey"


def summarize(ids: list, weights_verified: bool, battery: dict | None = None) -> dict:
    out = an97.summarize(ids, weights_verified)
    b = battery_outcome(battery)
    out["verdicts"]["EV"], out["verdicts"]["INT"] = b["EV"], b["INT"]
    out["battery"] = b["interfaces"]
    outcomes = out["ids"]
    valid = {j.get("id") for j in ids if outcomes[str(j.get("id"))]["valid"]}
    out["verdicts"]["L"] = live_stability(ids, valid)
    j_ids = [k for k, o in outcomes.items() if o["success"]]
    out["j_checked"] = {"J_successes": j_ids,
                        "with_working_checks": [k for k in j_ids if outcomes[k]["A"]["success"]],
                        "served_without_a_working_check": [k for k in j_ids if not outcomes[k]["A"]["success"]]}
    out["live_choices"] = live_choices(ids)
    out["reading"] = reading(b["EV"]["verdict"], out["verdicts"]["J"]["verdict"])
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2])
    scans = an97.invalidate_leaks(res["ids"], sessions)
    out = summarize(res["ids"], bool(res.get("weights_verified_after")), res.get("battery"))
    out["leak_scan"] = {"session_files": len(list(sessions.glob("*.jsonl"))), "ids": scans}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
