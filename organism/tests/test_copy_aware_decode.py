"""Unit tests for organism/loop/copy_aware_decode.py -- Episode 47's
offline test of the decode-time remedy Episode 46 proposed for
`near_lexical_competition`.

Two kinds of coverage:
1. Small synthetic-vocabulary tests pinning `copy_aware_correct`'s exact
   mechanics (longest-match, quoted-span override, no-match fallback).
2. Real-data reproduction against Episode 45's actual captured failures
   and the real training pool -- including the DECISIVE negative finding
   this episode exists to report: applying the correction independently
   per copy-kind field, with no cross-field exclusivity constraint, breaks
   the majority of ALREADY-CORRECT val examples (71/130, replicated
   identically across every checkpoint tested: Episode 40, both of Episode
   43's conditions, and Episode 45's condition B) because `agent` and
   `resource` share a substantially overlapping vocabulary in this pool
   (e.g. "developer", "billing", "analytics" are each valid values for
   BOTH fields on different examples). This is pinned as a regression test
   deliberately, not asserted away -- it is the actual, verified behavior
   of the proposed remedy, not a hoped-for one. See FINDINGS.md's Episode
   47 section for the full report.
"""
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organism.loop.copy_aware_decode import (
    build_field_vocabularies,
    copy_aware_correct,
    correct_answer_json,
    find_quoted_spans,
)
from organism.loop.failure_classifier import _pool_field_kinds, _pool_to_dicts

POOL_PATH = REPO_ROOT / "docs/analysis/examples_pool_cleaned_snapshot_2026-08-15.json"
EP23_PATH = REPO_ROOT / "scripts/targeted_seeds_episode23.json"
EP25_PATH = REPO_ROOT / "scripts/sequential_phase2_episode25.json"
EP37_PATH = REPO_ROOT / "scripts/targeted_seeds_episode37.json"
EP43_PATH = REPO_ROOT / "scripts/targeted_seeds_episode43.json"


def _phase4_pool_and_val():
    """The real Episode 45 checkpoint pool (current best + Episode 43's
    fix) and its held-out val split -- same construction used throughout
    the Episode 43/45/46 test suites."""
    from agent_scope_test import SEEDS

    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    train_examples = pool[:1184]
    val_examples = pool[1184:1316]
    seed_queries = {s.query for s in SEEDS}
    val_examples = [e for e in val_examples if e["query"] not in seed_queries]
    train_examples = train_examples + [{"query": s.query, "answer": s.answer} for s in SEEDS]

    ep23 = json.loads(EP23_PATH.read_text(encoding="utf-8"))
    ep25 = json.loads(EP25_PATH.read_text(encoding="utf-8"))
    ep37 = json.loads(EP37_PATH.read_text(encoding="utf-8"))
    ep43 = json.loads(EP43_PATH.read_text(encoding="utf-8"))
    phase4_pool = train_examples + ep23 + ep25 + ep37 + ep43
    return phase4_pool, val_examples


# --- small synthetic-vocabulary mechanics -----------------------------------


def test_find_quoted_spans():
    assert find_quoted_spans("add a monitoring agent with name 'monitor' to the logs repo") == {"monitor"}
    assert find_quoted_spans('the "billing" repo') == {"billing"}
    assert find_quoted_spans("no quotes here") == set()


def test_copy_aware_correct_prefers_longest_literal_substring():
    vocab = {"admin", "administrator"}
    corrected = copy_aware_correct("enable the administrator agent write access to the database", "admin", vocab)
    assert corrected == "administrator"


def test_copy_aware_correct_quoted_span_overrides_length():
    # "monitoring" (10 chars) is longer than "monitor" (7), so a pure
    # longest-match rule would pick wrong here -- the quoted span must win.
    vocab = {"monitor", "monitoring"}
    query = "add a monitoring agent with name 'monitor' to the logs repo"
    corrected = copy_aware_correct(query, "monitoring", vocab)
    assert corrected == "monitor"


def test_copy_aware_correct_no_match_returns_got_unchanged():
    vocab = {"completely", "unrelated", "values"}
    assert copy_aware_correct("some query", "whatever the model said", vocab) == "whatever the model said"


def test_copy_aware_correct_keeps_got_value_on_length_tie():
    vocab = {"alpha", "delta"}  # both length 5
    assert copy_aware_correct("alpha or delta agent", "delta", vocab) == "delta"


# --- real-data reproduction: Episode 45's 4 targeted probes -----------------


def test_administrator_cell_mostly_resolves_via_longest_match():
    """The one cell (of the 4 diagnosed in Episode 45) with no competing
    same-or-longer vocabulary word in its probe query -- correction should
    resolve `admin` -> `administrator` cleanly."""
    phase4_pool, _val = _phase4_pool_and_val()
    copy_fields = {k for k, v in _pool_field_kinds(_pool_to_dicts(phase4_pool)).items() if v.get("kind") == "copy"}
    vocab = build_field_vocabularies(phase4_pool, copy_fields)

    query = "enable the administrator agent write access to the database"
    got = '{"action": "grant_scope", "agent": "admin", "resource": "database", "access": "write"}'
    corrected = json.loads(correct_answer_json(query, got, vocab))
    assert corrected["agent"] == "administrator"


def test_monitor_cell_does_not_resolve_due_to_resource_field_collision():
    """Documents the actual (not hoped-for) behavior: even with the
    quoted-span override, the `resource` field's OWN vocabulary also
    happens to contain "monitor" (a valid resource value elsewhere in the
    pool), so correcting `resource` independently overwrites the ALREADY-
    CORRECT `logs` with `monitor` -- the agent field's quoted-span win is
    real, but it doesn't net out to a resolved answer."""
    phase4_pool, _val = _phase4_pool_and_val()
    copy_fields = {k for k, v in _pool_field_kinds(_pool_to_dicts(phase4_pool)).items() if v.get("kind") == "copy"}
    vocab = build_field_vocabularies(phase4_pool, copy_fields)
    assert "monitor" in vocab["resource"], "test's premise requires 'monitor' to be a real resource value elsewhere in the pool"

    query = "add a monitoring agent with name 'monitor' to the logs repo"
    got = '{"action": "grant_scope", "agent": "monitoring", "resource": "logs", "access": "write"}'
    expected = '{"action": "grant_scope", "agent": "monitor", "resource": "logs", "access": "read"}'
    corrected = correct_answer_json(query, got, vocab)
    corrected_d = json.loads(corrected)
    assert corrected_d["agent"] == "monitor"  # the agent field DOES resolve correctly
    assert corrected_d["resource"] != "logs"  # but the resource field gets broken as a side effect
    assert corrected != expected  # net: still not the expected answer


def test_tester_cell_does_not_resolve_due_to_testing_vocabulary_collision():
    """`testing` is a real value in the `agent` field's own vocabulary
    elsewhere in the pool, and it is a LONGER literal substring of the
    probe query than the correct `tester` -- so the naive heuristic
    prefers it over both `tester` and the model's own wrong `test`."""
    phase4_pool, _val = _phase4_pool_and_val()
    copy_fields = {k for k, v in _pool_field_kinds(_pool_to_dicts(phase4_pool)).items() if v.get("kind") == "copy"}
    vocab = build_field_vocabularies(phase4_pool, copy_fields)

    query = "deactivate the tester agent's testing access"
    got = '{"action": "revoke_scope", "agent": "test", "resource": "test"}'
    corrected_d = json.loads(correct_answer_json(query, got, vocab))
    assert corrected_d["agent"] == "testing"  # not "tester" -- the decoy wins on pure length


# --- the decisive negative finding: cross-field vocabulary overlap ---------


def test_correction_breaks_majority_of_already_correct_val_examples():
    """THE central finding of Episode 47, pinned as a regression test: for
    every checkpoint tested (this one included), applying
    `correct_answer_json` independently per copy-kind field -- with no
    constraint that a token already explaining one field cannot also
    explain a different field in the same example -- changes 71 of 130
    (54.6%) ALREADY-CORRECT val answers into something else. `agent` and
    `resource` share a substantially overlapping vocabulary in this pool
    (e.g. "developer", "billing", "analytics" are each a valid value for
    BOTH fields on different real examples), so the token that correctly
    explains `agent` routinely also "wins" the `resource` field's
    independent correction. This is the reason Episode 47 concludes the
    proposed remedy, as specified, does NOT close near_lexical_competition
    and is not safe to deploy -- not a hoped-for safety property being
    confirmed, but the actual measured failure rate."""
    phase4_pool, val_examples = _phase4_pool_and_val()
    copy_fields = {k for k, v in _pool_field_kinds(_pool_to_dicts(phase4_pool)).items() if v.get("kind") == "copy"}
    vocab = build_field_vocabularies(phase4_pool, copy_fields)

    n_broken = sum(
        1 for e in val_examples
        if correct_answer_json(e["query"], e["answer"], vocab) != e["answer"]
    )
    assert n_broken == 71
    assert len(val_examples) == 130


def test_correct_answer_json_leaves_non_json_answers_unchanged():
    vocab = {"agent": {"foo"}}
    assert correct_answer_json("some query", "not valid json at all", vocab) == "not valid json at all"
