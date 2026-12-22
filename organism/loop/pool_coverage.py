"""Task-agnostic coverage of an amplified pool (Ep89 treatment T2 and the manipulation check).

A query's structural signature is computed only from the seeds' own vocabulary: tokens (split on whitespace and
`= ; , :`) that appear in at least 2 of the seed queries are "shared"; the signature is (the shared tokens in the
order they appear, the length bucket of each non-shared token in order). For a key=value task the shared tokens
are the fixed words and keys, so the shared-token order separates key orders, and the buckets separate value
lengths, without the code knowing either. No ground truth and no task generator are used.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Hashable, Iterable, Sequence

_SPLIT = re.compile(r"[\s=;,:]+")


def tokens(query: str) -> list[str]:
    return [t for t in _SPLIT.split(query) if t]


def shared_vocab(seed_queries: Iterable[str]) -> frozenset:
    """Tokens occurring in at least 2 of the seed queries (each query counts a token once)."""
    counts: Counter = Counter()
    for q in seed_queries:
        counts.update(set(tokens(q)))
    return frozenset(t for t, c in counts.items() if c >= 2)


def length_bucket(token: str) -> int:
    n = len(token)
    return 1 if n <= 2 else 2 if n <= 4 else 3


def order(query: str, shared: frozenset) -> tuple:
    return tuple(t for t in tokens(query) if t in shared)


def signature(query: str, shared: frozenset) -> tuple:
    toks = tokens(query)
    return (tuple(t for t in toks if t in shared), tuple(length_bucket(t) for t in toks if t not in shared))


def coverage_report(queries: Sequence[str], shared: frozenset) -> dict:
    n = len(queries)
    if n == 0:
        return {"n": 0, "distinct_signatures": 0, "distinct_orders": 0, "top_order_share": None,
                "top_signature_share": None, "mean_value_len": None}
    orders = Counter(order(q, shared) for q in queries)
    sigs = Counter(signature(q, shared) for q in queries)
    vals = [len(t) for q in queries for t in tokens(q) if t not in shared]
    return {"n": n, "distinct_signatures": len(sigs), "distinct_orders": len(orders),
            "top_order_share": round(max(orders.values()) / n, 4),
            "top_signature_share": round(max(sigs.values()) / n, 4),
            "mean_value_len": round(sum(vals) / len(vals), 3) if vals else None}


def manipulation_ok(report: dict, min_orders: int = 4, max_top_share: float = 0.4) -> bool:
    """Pre-registered manipulation check: >= 4 distinct shared-token orders and the top order <= 40% of the pool."""
    return bool(report.get("n") and report["distinct_orders"] >= min_orders
                and report["top_order_share"] <= max_top_share)


def select_round_robin(items: Sequence, key_of, n_target: int) -> list:
    """Choose `n_target` items round-robin across groups (groups ordered by first appearance, items within a group in
    their original order). Fewer than `n_target` items: all returned unchanged."""
    if len(items) <= n_target:
        return list(items)
    groups: dict[Hashable, list] = {}
    for it in items:
        groups.setdefault(key_of(it), []).append(it)
    queues = [list(g) for g in groups.values()]
    out: list = []
    i = 0
    while len(out) < n_target:
        for qu in queues:
            if i < len(qu):
                out.append(qu[i])
                if len(out) == n_target:
                    break
        i += 1
    return out
