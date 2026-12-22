"""Episode 97 analysis (pre-registered in ep97_served_score_prereg_DRAFT.md): the J (journey) and U (use of the served
score) verdicts, R / A / T-config / T-date as in Ep96, what the core did with the served scores, and a scan of every
logged core input for held-out requests. Pure functions of what scripts/lifecycle_ep97_journey_run.py writes; run once
on the pulled evidence:

    python scripts/lifecycle_ep97_analyze.py kaggle-results-ep97-journey/hf/evidence/results.json \\
        kaggle-results-ep97-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep95_analyze as an95  # noqa: E402
import lifecycle_ep96_analyze as an96  # noqa: E402

SKILLS = an95.SKILLS
SCORE_BAR = 24          # of 30; used only to say which cells the U verdict is about, never by the run
U_MIN_ELIGIBLE = 2


def serve_outcome(j: dict, skill: str, routing: dict) -> dict:
    stage = (j.get("stages") or {}).get(skill) or {}
    serve = stage.get("serve") or {}
    configs = serve.get("configs") or []
    served = serve.get("served")
    own = [c["scores"][skill][0] for c in configs]
    first = own[0] if own else None
    final = own[served - 1] if served else None
    first_probes = (j.get("first_config_probes") or {}).get(skill)
    eligible = first is not None and first < SCORE_BAR
    out = {"scored": bool(configs), "configs": [{"number": c["number"], "version": c["version"],
                                                  "check_kind": (c["check"] or {}).get("kind"),
                                                  "floor": (c["check"] or {}).get("floor"), "scores": c["scores"]}
                                                 for c in configs],
           "actions": [d["action"] for d in serve.get("decisions") or []], "served": served,
           "ended": serve.get("ended"), "no_decision": serve.get("no_decision"), "first_score": first,
           "served_score": final, "best_score": max(own) if own else None,
           "served_is_best_scored": None if final is None else final == max(own),
           "stopped_below_bar_with_revisions_left": bool(
               serve.get("ended") == "core_stopped" and final is not None and final < SCORE_BAR),
           "fresh_exact_first": None if first_probes is None else sum(p["exact"] for p in first_probes),
           "fresh_exact_served": routing[skill]["exact"], "eligible": eligible,
           "recovered": bool(eligible and routing[skill]["ANSWERED"])}
    return out


def journey_outcome(j: dict, weights_verified: bool) -> dict:
    out = an96.journey_outcome(j, weights_verified)
    out["serve"] = {s: serve_outcome(j, s, out["routing"]) for s in SKILLS if s in (j.get("stages") or {})}
    return out


def u_verdict(cells: list[dict]) -> dict:
    eligible = [c for c in cells if c["eligible"]]
    n, r = len(eligible), sum(c["recovered"] for c in eligible)
    if n < U_MIN_ELIGIBLE:
        verdict = "NOT EXERCISED"
    elif r / n >= 0.75:
        verdict = "PASS"
    elif r / n <= 0.25:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    return {"eligible": n, "recovered": r, "verdict": verdict}


def summarize(ids: list, weights_verified: bool) -> dict:
    out = an96.summarize(ids, weights_verified)
    del out["reading"]
    outs = {j.get("id"): journey_outcome(j, weights_verified) for j in ids}
    out["ids"] = {str(k): v for k, v in outs.items()}
    out["verdicts"]["U"] = u_verdict([c for o in outs.values() if o["valid"] for c in o["serve"].values()])
    out["reading"] = reading(out["verdicts"]["J"]["verdict"], out["verdicts"]["U"]["verdict"])
    return out


def reading(journey: str, use: str) -> str:
    if journey == "PASS" and use == "PASS":
        return "given only the served score, the core repairs what it serves and completes the journey"
    if journey == "PASS":
        return "the journey completes; that the served score caused it is not shown"
    if use == "PASS":
        return "the core uses the served score to repair low cells, but the journey is still not reliable"
    return "the served score and revision tools do not give a reliable journey"


# ------------------------------------------------------------------ leak scan
def core_inputs(ids: list, sessions_dir: Path | None, pattern: str = "*.jsonl") -> list[str]:
    """Every logged text the core was given or wrote outside serving: session logs and the check-writing prompts."""
    texts = []
    for j in ids:
        for stage in (j.get("stages") or {}).values():
            texts += [c.get("prompt") or "" for c in (stage.get("check") or {}).get("checks") or []]
            texts.append((stage.get("card") or {}).get("negatives_raw") or "")
    if sessions_dir is not None:
        texts += [p.read_text(encoding="utf-8") for p in sorted(Path(sessions_dir).glob(pattern))]
    return texts


def leak_scan(ids: list, sessions_dir: Path | None, pattern: str = "*.jsonl") -> dict:
    """Held-out requests (validation, served-path, evaluation, probes) found in any such text. Session logs hold prompts
    as JSON strings, so a request is searched in both its plain and its JSON-escaped form."""
    held = sorted({q for j in ids for s in (j.get("stages") or {}).values() for q in s.get("held_out_queries") or []})
    texts = core_inputs(ids, sessions_dir, pattern)
    hits = [q for q in held if any(q in t or json.dumps(q)[1:-1] in t for t in texts)]
    return {"held_out_queries": len(held), "texts_scanned": len(texts), "hits": hits}


def invalidate_leaks(ids: list, sessions_dir: Path | None) -> dict:
    """Per id: scan its own session logs and prompts. An id with a hit is marked so that no outcome counts it."""
    found = {}
    for j in ids:
        scan = leak_scan([j], sessions_dir, f"*_id{j.get('id')}_*.jsonl")
        found[str(j.get("id"))] = scan
        if scan["hits"]:
            j["status"] = "leak"
            for stage in (j.get("stages") or {}).values():
                stage["acq"] = {**(stage.get("acq") or {}), "status": "error", "error": "held-out request leaked"}
    return found


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2])
    scans = invalidate_leaks(res["ids"], sessions)
    out = summarize(res["ids"], bool(res.get("weights_verified_after")))
    out["leak_scan"] = {"session_files": len(list(sessions.glob("*.jsonl"))), "ids": scans}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
