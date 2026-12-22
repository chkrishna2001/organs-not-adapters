"""Training-free, decode-time correction for `copy`-kind fields -- Episode
47's offline test of the remedy Episode 46 proposed for the
`near_lexical_competition` frequency_bias sub-mechanism (see
docs/analysis/phase3-remediation-experiments/FINDINGS.md's Episode 46/47
sections).

The motivating observation (Episode 46's Finding 3): for every one of the
4 `near_lexical_competition` cells diagnosed in Episode 45, BOTH the
correct value and the organ's wrong output are literal substrings of the
query text, for a field `failure_classifier._pool_field_kinds` already
classifies as `"copy"`. That means the organ isn't failing to recognize a
valid token -- the right answer is sitting in the query every time -- so a
post-hoc, training-free re-ranking of copy-kind fields toward the query's
own literal spans directly targets this mechanism with zero risk of the
cross-example interference Episode 46 found in Episode 45's data-level fix
(no gradient update happens here at all).

`copy_aware_correct` is the whole remedy: prefer the LONGEST candidate
value (from a per-field vocabulary built from the training pool) that is a
literal substring of the query, narrowing first to candidates inside a
quoted span when the query contains one and at least one candidate is
quoted (resolves `monitor`/`monitoring`, Episode 46's one case where
length alone picks wrong -- `monitor` is the quoted identifier being
assigned, `monitoring` a longer but unquoted type descriptor earlier in
the same sentence).

This module is intentionally offline-only: it operates on already-captured
(query, got) pairs and a static pool vocabulary, never touches a model or
a GPU. See organism/tests/test_copy_aware_decode.py for the offline
validation against Episodes 40/43/45's real captured failures.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from organism.loop.failure_classifier import _pool_to_dicts, _try_parse_json_obj

_QUOTE_RE = re.compile(r"'([^']+)'|\"([^\"]+)\"")


def find_quoted_spans(query: str) -> set:
    """Every substring of `query` enclosed in single or double quotes."""
    spans = set()
    for m in _QUOTE_RE.finditer(query):
        spans.add(m.group(1) or m.group(2))
    return spans


def build_field_vocabularies(pool: list, fields: set) -> dict:
    """`field -> {every distinct string value ever observed for that field
    across pool's JSON-object answers}` -- the same closed-vocabulary
    source failure_classifier's OUT_OF_POOL_GARBLE bucket already relies
    on, reused here as the candidate set for decode-time correction rather
    than post-hoc classification."""
    vocab = {f: set() for f in fields}
    for e in _pool_to_dicts(pool):
        d = _try_parse_json_obj(e["answer"])
        if d is None:
            continue
        for f in fields:
            v = d.get(f)
            if isinstance(v, str) and v:
                vocab[f].add(v)
    return vocab


def copy_aware_correct(query: str, got_value: str, vocabulary: set) -> str:
    """Post-hoc, training-free correction for one copy-kind field's
    generated value.

    1. Find every value in `vocabulary` that is a literal (case-
       insensitive) substring of `query`. No match at all -> return
       `got_value` unchanged (nothing to correct toward).
    2. If `query` contains a quoted span AND at least one match falls
       inside a quoted span, narrow to quoted matches only -- a quoted
       span is a much stronger identifier signal than incidental
       substring presence (Episode 46's `monitor`/`monitoring` case).
    3. Among the remaining candidates, prefer the LONGEST (ties broken by
       keeping `got_value` if it's among the tied longest, else
       alphabetically, for determinism).
    """
    if not got_value:
        return got_value
    query_lower = query.lower()
    matches = [v for v in vocabulary if v and v.lower() in query_lower]
    if not matches:
        return got_value

    quoted = {q.lower() for q in find_quoted_spans(query)}
    quoted_matches = [v for v in matches if v.lower() in quoted]
    candidates = quoted_matches if quoted_matches else matches

    max_len = max(len(v) for v in candidates)
    best = [v for v in candidates if len(v) == max_len]
    if got_value in best:
        return got_value
    return sorted(best)[0]


def correct_answer_json(
    query: str,
    got_answer_json: str,
    field_vocabularies: dict,
) -> str:
    """Apply `copy_aware_correct` to every key in `got_answer_json` that
    has a precomputed vocabulary in `field_vocabularies` (i.e., every
    copy-kind field). Returns a JSON string; returns `got_answer_json`
    unchanged if it doesn't parse as a JSON object at all (garbled output
    is out of this correction's scope -- it only re-ranks among real
    candidates, never invents one)."""
    d = _try_parse_json_obj(got_answer_json)
    if d is None:
        return got_answer_json
    corrected = dict(d)
    for field, vocabulary in field_vocabularies.items():
        if field in corrected and isinstance(corrected[field], str):
            corrected[field] = copy_aware_correct(query, corrected[field], vocabulary)
    return json.dumps(corrected)
