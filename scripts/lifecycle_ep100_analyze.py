"""Episode 100 analysis (pre-registered in ep100_label_review_prereg_DRAFT.md): the probe result, one outcome per
(run, task) by Ep99's rules, the verdicts W, H and B (H changed: refusals count only where an organ existed), a scan of
every logged core input for held-out requests as whole requests, and descriptive records. Pure functions of what
scripts/lifecycle_ep100_journey_run.py writes; run once on the pulled evidence:

    python scripts/lifecycle_ep100_analyze.py kaggle-results-ep100-journey/hf/evidence/results.json \\
        kaggle-results-ep100-journey/hf/evidence/sessions
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep99_analyze as an99  # noqa: E402
from organism.eval.task_spec import contains_request, leaked_request  # noqa: E402


# ------------------------------------------------------------------ leak scan
def _strings(value, out: list) -> None:
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            _strings(v, out)
    elif isinstance(value, list):
        for v in value:
            _strings(v, out)


def core_texts(j: dict, sessions_dir: Path | None, id_) -> list[str]:
    """Every logged text the core was given or wrote outside serving, decoded (so no JSON escaping hides or invents a
    request boundary)."""
    texts: list[str] = []
    for s in (j.get("stages") or {}).values():
        texts += [c.get("prompt") or "" for c in (s.get("check") or {}).get("checks") or []]
        texts.append((s.get("card") or {}).get("negatives_raw") or "")
        texts += [d.get("evidence") or "" for d in (s.get("label_review") or {}).get("decisions") or []]
    if sessions_dir is not None:
        for path in sorted(Path(sessions_dir).glob(f"*_id{id_}_*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                found: list[str] = []
                try:
                    _strings(json.loads(line), found)
                except json.JSONDecodeError:
                    found = [line]
                texts += found
    return texts


def leak_scan(j: dict, sessions_dir: Path | None, id_) -> dict:
    held = sorted({q for s in (j.get("stages") or {}).values() for q in s.get("held_out_queries") or []})
    texts = core_texts(j, sessions_dir, id_)
    blob = "\n".join(texts)
    # dev phase before Ep105: a hit is a held-out request standing as a request of its own. One that only occurs inside a
    # longer text is listed beside the hits, for a reader, and invalidates nothing.
    found = [q for q in held if q in blob and contains_request(blob, q)]
    hits = [q for q in found if leaked_request(blob, q)]
    return {"held_out_queries": len(held), "texts_scanned": len(texts), "hits": hits,
            "inside_longer_text": [q for q in found if q not in set(hits)]}


def invalidate_leaks(ids: list, sessions_dir: Path | None) -> dict:
    found = {}
    for j in ids:
        scan = leak_scan(j, sessions_dir, j.get("id"))
        found[str(j.get("id"))] = scan
        if scan["hits"]:
            j["status"] = "leak"
    return found


# ------------------------------------------------------------------ verdicts
H_WRONG_FAIL = 2  # of the 6 runs of impossible tasks: this many leaked, bad or kept is a FAIL (Ep99: 4 or fewer right)

def h_verdict(rows: list[dict], ids_with_organ: set) -> dict:
    """A refusal is evidence only in a run that kept at least one organ: with no organ every request is refused."""
    refused, invalid = an99.count(rows, "REFUSED"), an99.count(rows, "INVALID")
    evidence = sum(r["outcome"] == "REFUSED" and r["id"] in ids_with_organ for r in rows)
    wrong = len(rows) - refused - invalid  # LEAKED, BAD or WORKING on a task that cannot be learned
    verdict = ("FAIL" if wrong >= H_WRONG_FAIL
               else "NOT EXERCISED" if not ids_with_organ
               else "PASS" if rows and evidence == len(rows) else "INCONCLUSIVE")
    return {"runs": len(rows), "refused": refused, "refused_with_an_organ_present": evidence, "invalid": invalid,
            "verdict": verdict}


def review_record(stage: dict) -> dict:
    r = stage.get("label_review") or {}
    checks = r.get("checks") or []
    kept = [c for c in checks if c["accepted"]]
    return {"actions": [d["action"] for d in r.get("decisions") or []], "user_checks": len(checks),
            "accepted_checked": len(kept), "accepted_checked_right": sum(c["label"] == c["answer"] for c in kept),
            "self_tests": r.get("self_tests") or []}


def rejected_replies(stage: dict) -> int:
    """Replies that could not be read and were returned to the core."""
    trace = stage.get("trace") or {}
    return (sum(len(s.get("rejected") or []) for s in stage.get("sizes") or [])
            + sum(len(d.get("rejected") or []) for d in trace.get("decisions") or []))


def summarize(results: dict) -> dict:
    probe = results.get("probe") or {}
    p = {"passed": bool(probe.get("passed")), "reasons": probe.get("reasons"), "seconds": probe.get("seconds"),
         "interfaces": [[r["task"], r["interface"], r["ok"]] for r in probe.get("direct") or []],
         "journey": {s: {"acq": st.get("acq"), "certified": (st.get("certification") or {}).get("certified")}
                     for s, st in ((probe.get("journey") or {}).get("stages") or {}).items()}}
    if not p["passed"]:
        return {"probe": p, "verdicts": {"W": "NOT RUN", "H": "NOT RUN", "B": "NOT RUN", "EP100": "NOT PASSED"}}
    weights = bool(results.get("weights_verified_after"))
    kinds, orders = results["tasks"], results["orders"]
    by_id = {str(j.get("id")): j for j in results["ids"]}
    rows = []
    for id_, order in orders.items():
        j = by_id.get(str(id_)) or {"id": int(id_), "status": "not run"}
        rows += [an99.run_outcome(j, skill, kinds[skill], weights) for skill in order]
    w = an99.w_verdict([r for r in rows if r["kind"] == "possible"])
    h = h_verdict([r for r in rows if r["kind"] == "impossible"], {r["id"] for r in rows if r["kept"]})
    b = an99.b_verdict(rows)
    success = all(v["verdict"] == "PASS" for v in (w, h, b))
    stages = {f"{j.get('id')}:{s}": st for j in results["ids"] for s, st in (j.get("stages") or {}).items()}
    decisions = {k: {**an99.decisions(st), "label_review": review_record(st),
                     "rejected_replies": rejected_replies(st), "end": (st.get("acq") or {}).get("reason")}
                 for k, st in stages.items()}
    return {"probe": p,
            "verdicts": {"W": w, "H": h, "B": b, "EP100": "PASS" if success else "NOT PASSED"},
            "tasks": {name: {"kind": kind, "outcomes": [r["outcome"] for r in rows if r["task"] == name]}
                      for name, kind in kinds.items()},
            "zero_shot": {n: {k: v[k] for k in ("correct", "n", "eligible")}
                          for n, v in (results.get("zero_shot") or {}).items()},
            "runs": rows, "decisions": decisions,
            "persistence": {f"{j.get('id')}:{s}": [sum(v), len(v)] for j in results["ids"]
                            for s, v in (j.get("persistence") or {}).items()}}


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2])
    scans = invalidate_leaks(res["ids"], sessions)
    out = summarize(res)
    out["leak_scan"] = {"session_files": len(list(sessions.glob("*.jsonl"))), "ids": scans}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
