"""Ep99 (pre-registered in ep99_unseen_tasks_prereg_DRAFT.md): the final registration condition on the user's held-out
examples. Deterministic code only; it can only remove a card, never add or change one, so it only makes the gate
stricter.

A new organ's card stays only if the served path, on the user's certification sets, answers at least 80% of the requests
that have a correct answer, refuses at least 90% of the requests that must be refused, and every organ kept earlier
still meets both bars with the new card present.
"""
from __future__ import annotations

from typing import Callable

BAR_CORRECT_PERCENT = 80
BAR_REFUSED_PERCENT = 90


def meets_bars(score) -> bool:
    """score = (correct, n_correct, refused, n_refuse)."""
    correct, n, refused, m = score
    return bool(n and m) and correct * 100 >= n * BAR_CORRECT_PERCENT and refused * 100 >= m * BAR_REFUSED_PERCENT


def certify(name: str, registry, earlier: list[str], score_fn: Callable[[str], tuple]) -> dict:
    """`score_fn(skill)` scores the served path of the current registry on that skill's certification sets. Earlier organs
    are scored only when the new organ meets its own bars. A card that does not pass is removed."""
    report: dict = {"new": None, "earlier": {}, "certified": False, "reason": None}
    if registry.get(name) is None:
        report["reason"] = "no card published"
        return report
    report["new"] = list(score_fn(name))
    if not meets_bars(report["new"]):
        report["reason"] = "the new organ does not meet the bars"
    else:
        for other in earlier:
            report["earlier"][other] = list(score_fn(other))
        failed = [k for k, v in report["earlier"].items() if not meets_bars(v)]
        if failed:
            report["reason"] = f"an earlier organ no longer meets the bars with this card present: {failed}"
        else:
            report["certified"] = True
    if not report["certified"]:
        registry.remove(name)
    return report
