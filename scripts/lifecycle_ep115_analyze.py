"""Episode 115 analysis (pre-registered in ep115_decision_point_prereg_DRAFT.md): Ep108's verdicts (W: 2 of the 4 possible
tasks working; H; B) and, per task, what the core did with the knowledge and the new tools.

    python scripts/lifecycle_ep115_analyze.py <results.json> [<sessions dir>] > analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep108_analyze as an108  # noqa: E402

LEARN_ID = 350
W_PASS, W_FAIL = 2, 1


def task_facts(stage: dict) -> dict:
    """What one task's learning shows about the core's use of the Ep115 tools (counts and numbers, no judgement)."""
    review = stage.get("label_review") or {}
    recipes = stage.get("recipes") or []
    actions = [a for r in recipes for a in r.get("actions") or []]
    trials = [t for r in recipes for t in r.get("trials") or []]
    curves = [c for r in recipes for c in r.get("curves") or []]
    review_actions = [d.get("action") for d in review.get("decisions") or []]
    amounts = [d.get("choice") for d in (stage.get("trace") or {}).get("decisions") or [] if d.get("kind") == "data_amount"]
    audit = stage.get("label_audit") or {}
    return {
        "label_review_actions": review_actions,
        "loop_actions": actions,
        "kept_back": len(review.get("holdout_checks") or []) > 0,
        "holdout_checks": review.get("holdout_checks"),
        "user_checks": review.get("checks") and len(review["checks"]),
        "method_checks": review.get("method_checks"),
        "curve_points": [{k: c.get(k) for k in ("recipe", "n_train", "right", "n_scored", "user_right", "n_user", "epochs",
                                                "seconds", "stop")} for c in curves],
        "trials": [{k: t.get(k) for k in ("number", "params", "right", "n_scored", "user_right", "n_user", "seconds",
                                          "n_train_trial", "label_version")} for t in trials],
        "data_amounts_chosen": amounts,
        "label_audit": audit,
        "pool_at_training": [(p or {}).get("pool_size") for p in ((stage.get("trace") or {}).get("trainings") or [])],
        "acq": stage.get("acq"),
        "user_validation": [r.get("user_val_accuracy") for r in stage.get("rounds") or []],
        "passed_gate": stage.get("registered"),
        "certification": (stage.get("certification") or {}).get("new"),
        "certified": (stage.get("certification") or {}).get("certified"),
        "audit_status": stage.get("audit_status"),
        "label_review_seconds": None,
    }


def summarize(results: dict, sessions: Path | None = None) -> dict:
    before = an108.LEARN_ID, an108.W_PASS, an108.W_FAIL
    an108.LEARN_ID, an108.W_PASS, an108.W_FAIL = LEARN_ID, W_PASS, W_FAIL
    try:
        out = an108.summarize(results, sessions)
    finally:
        an108.LEARN_ID, an108.W_PASS, an108.W_FAIL = before
    j = next((x for x in results.get("ids") or [] if x.get("id") == LEARN_ID), {})
    out["per_task"] = {name: task_facts(st) for name, st in (j.get("stages") or {}).items()}
    out["model_calls"] = results.get("model_calls")
    out["EP115"] = out["verdicts"].pop("EP108")
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(summarize(res, sessions), indent=1, default=str))


if __name__ == "__main__":
    main()
