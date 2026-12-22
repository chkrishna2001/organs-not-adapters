"""Unit tests for organism/loop/pool_frequency_audit.py.

Two kinds of coverage, per the module's own docstring:

1. `_classify_mechanism` checked directly against every one of Episode 41's
   12 hand-classified recurring frequency_bias rows (FINDINGS.md, "Part 2:
   near-lexical frequency_bias, real-content diagnosis") -- a faithful
   reproduction of that hand classification, not a new one.
2. `audit_pool_frequency` and `synthesize_targeted_examples` run against
   Episode 43's OWN real inputs (the actual pre-fix pool files and the
   actual frequency_bias field failures pulled from
   episode40_classification_report.json -- the same checkpoint Episode 41's
   diagnosis and Episode 43's pilot fix both used) -- confirming the
   refactored functions reproduce Episode 43's own diagnosis (rows 3/7,
   the never-trained-value gaps) and a materially equivalent example set to
   the one hand-built in build_targeted_seeds_episode43.py.
"""
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organism.loop.failure_classifier import _build_value_index, _pool_field_kinds, _pool_to_dicts
from organism.loop.pool_frequency_audit import (
    FrequencyBiasMechanism,
    RECURRENCE_THRESHOLD,
    _ACTION_REQUIRED_KEYS,
    _DEFAULT_FILLERS,
    _build_query,
    _classify_mechanism,
    audit_pool_frequency,
    synthesize_targeted_examples,
)

POOL_PATH = REPO_ROOT / "docs/analysis/examples_pool_cleaned_snapshot_2026-08-15.json"
EP23_PATH = REPO_ROOT / "docs/analysis/phase3-remediation-experiments/scripts/targeted_seeds_episode23.json"
EP25_PATH = REPO_ROOT / "docs/analysis/phase3-remediation-experiments/scripts/sequential_phase2_episode25.json"
EP37_PATH = REPO_ROOT / "docs/analysis/phase3-remediation-experiments/scripts/targeted_seeds_episode37.json"

# The exact resource=metric / resource=product val failures (full query +
# full expected/got answer JSON + seed), pulled verbatim from the real
# results file classify_episode40_residual_failures.py itself classified
# (agent_scope_organ2m_seedmerge_sequential3_valfailures_seeds_0_4_ep40_gpu_results.json's
# per-seed "val_failures") -- the same checkpoint Episode 41's diagnosis and
# Episode 43's pilot fix were both built from (FINDINGS.md's Episode 41
# "Part 2" and Episode 43 sections). Not invented: these are the actual
# (query, expected, got, seed) tuples that drove the real diagnosis. Seed
# 4's `got` also carries a spurious "access" key the others don't (a
# separate, real spurious_field failure on that same example) -- kept
# verbatim to exercise that audit_pool_frequency correctly ignores
# non-frequency_bias field failures rather than assuming clean input.
EPISODE40_METRIC_PRODUCT_FAILURES = [
    ("disable the analytics agent's read access to the metric repo",
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metric"}',
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metrics"}',
     "0"),
    ("give the developer access to the product repo for 7d",
     '{"action": "grant_scope", "agent": "developer", "resource": "product", "access": "read", "ttl": "7d"}',
     '{"action": "grant_scope", "agent": "developer", "resource": "production", "access": "read", "ttl": "7d"}',
     "1"),
    ("disable the analytics agent's read access to the metric repo",
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metric"}',
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metrics"}',
     "1"),
    ("give the developer access to the product repo for 7d",
     '{"action": "grant_scope", "agent": "developer", "resource": "product", "access": "read", "ttl": "7d"}',
     '{"action": "grant_scope", "agent": "developer", "resource": "production", "access": "read", "ttl": "7d"}',
     "2"),
    ("give the developer access to the product repo for 7d",
     '{"action": "grant_scope", "agent": "developer", "resource": "product", "access": "read", "ttl": "7d"}',
     '{"action": "grant_scope", "agent": "developer", "resource": "production", "access": "read", "ttl": "7d"}',
     "3"),
    ("disable the analytics agent's read access to the metric repo",
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metric"}',
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metrics"}',
     "3"),
    ("disable the analytics agent's read access to the metric repo",
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metric"}',
     '{"action": "revoke_scope", "agent": "analytics", "resource": "metrics", "access": "read"}',
     "4"),
]


def _episode43_pre_fix_pool():
    """Reproduces build_targeted_seeds_episode43.py's own `existing_train`
    and `val_examples` construction exactly: the seed-merged pool +
    Episode 23's targeted seeds + Episode 25's pool expansion + Episode 37's
    already-validated got-side positive-only fix -- the CURRENT BEST
    checkpoint Episode 43 built its pilot fix on top of."""
    from agent_scope_test import SEEDS

    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    train_examples = pool[:1184]
    val_examples = pool[1184:1316]
    seed_queries = {seed.query for seed in SEEDS}
    val_examples = [e for e in val_examples if e["query"] not in seed_queries]
    train_examples = train_examples + [{"query": s.query, "answer": s.answer} for s in SEEDS]

    ep23 = json.loads(EP23_PATH.read_text(encoding="utf-8"))
    ep25 = json.loads(EP25_PATH.read_text(encoding="utf-8"))
    ep37 = json.loads(EP37_PATH.read_text(encoding="utf-8"))
    existing_train = train_examples + ep23 + ep25 + ep37
    return existing_train, val_examples


# --- _classify_mechanism vs. Episode 41's 12 hand-classified rows ----------

# (field, expected, got, expected_total_occurrences, frequency_direction, expected_mechanism)
# Verbatim from FINDINGS.md's Episode 41 "Part 2" table (rows 1-12), using
# each row's own "exp/got freq (direction)" and lexical-shape columns.
# expected_total_occurrences is 0 for rows 3/7 (the never-trained-value
# gaps -- the expected value's only pool occurrence is the held-out val
# example itself, per FINDINGS.md's row 3/7 discussion) and nonzero
# (the row's own "exp" count) for every other row.
_EPISODE41_ROWS = [
    (1, "agent", "monitor", "monitoring", 2, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    (2, "agent", "administrator", "admin", 1, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    (3, "resource", "metric", "metrics", 0, "higher", FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP),
    (4, "agent", "review", "reviewer", 12, "lower", FrequencyBiasMechanism.INVERTED_LEXICAL_PREFERENCE),
    (5, "access", "read", "write", 166, "lower", FrequencyBiasMechanism.SEMANTIC_CONFUSION),
    (6, "ttl", "60d", "6h", 2, "higher", FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION),
    (7, "resource", "product", "production", 0, "higher", FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP),
    (8, "resource", "reporting", "repo", 1, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    (9, "agent", "analysis", "analyst", 1, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    (10, "agent", "devops", "devOps", 1, "tied", FrequencyBiasMechanism.CASING_LABELING_ARTIFACT),
    (11, "ttl", "1w", "15min", 1, "tied", FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION),
    (12, "ttl", "18h", "15h", 1, "tied", FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION),
]


@pytest.mark.parametrize("row_num,field,expected,got,total,direction,mechanism", _EPISODE41_ROWS)
def test_classify_mechanism_matches_episode41_row(row_num, field, expected, got, total, direction, mechanism):
    assert _classify_mechanism(field, expected, got, total, direction) is mechanism


# --- _classify_mechanism's low-frequency generalization (Episode 61) -------

# Real, distinct (field, action, expected, got, expected_total_occurrences,
# got_total_occurrences) cells pulled verbatim from this project's own
# stored data -- the actual dispatch_decision events logged across Episodes
# 50/53/55/59's real GPU runs, plus Episode 45's full 10-cell hand-verified
# audit report. Every one of these is checked against BOTH the pre-Episode-
# 61 behavior (call with got_total_occurrences omitted -- the exact 5-arg
# signature every prior call site used) and the new behavior (got_total_
# occurrences passed), per FINDINGS.md Episode 61's own label-change audit:
# exactly ONE of these real cells changes label (`resource="repo"` vs.
# `"logs"` under `set_ttl`) and every other one -- including the near-
# lexical cells with the lowest counts (`administrator`/`admin` at just 2)
# -- is unaffected.
_EPISODE61_REAL_CELLS = [
    # (field, action, expected, got, expected_total, got_total, expected_mechanism_before_and_after)
    ("resource", "revoke_scope", "metric", "metrics", 0, 30, "higher", FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP),
    ("resource", "revoke_scope", "metric", "metrics", 1, 30, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    ("agent", "write|grant_scope", "administrator", "admin", 2, 74, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    ("agent", "read|grant_scope", "monitor", "monitoring", 32, 46, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    ("agent", "grant_scope", "review", "reviewer", 110, 21, "lower", FrequencyBiasMechanism.INVERTED_LEXICAL_PREFERENCE),
    ("agent", "revoke_scope", "tester", "test", 17, 57, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    ("resource", "revoke_scope", "staging-repo", "staging", 3, 82, "higher", FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION),
    ("resource", "read|grant_scope", "data", "billing", 17, 119, "higher", FrequencyBiasMechanism.SEMANTIC_CONFUSION),
    ("access", "grant_scope", "read", "write", 178, 164, "lower", FrequencyBiasMechanism.SEMANTIC_CONFUSION),
]


@pytest.mark.parametrize(
    "field,action,expected,got,exp_total,got_total,direction,mechanism",
    _EPISODE61_REAL_CELLS,
)
def test_classify_mechanism_stable_for_real_cells_with_and_without_got_total(
    field, action, expected, got, exp_total, got_total, direction, mechanism
):
    """None of these real, already-diagnosed cells changes label whether or
    not `got_total_occurrences` is supplied -- confirming the new parameter
    is additive, not a behavior change for anything except the one
    genuinely-reclassified cell tested separately below."""
    assert _classify_mechanism(field, expected, got, exp_total, direction) is mechanism
    assert _classify_mechanism(field, expected, got, exp_total, direction, got_total) is mechanism


def test_classify_mechanism_generalizes_never_trained_value_gap_for_low_nonzero_count():
    """The actual cell that motivated this generalization (FINDINGS.md
    Episodes 59/60/61): `resource="repo"` (5 total occurrences) vs.
    `"logs"` (104) under `set_ttl`, from agent_scope's own real end-to-end
    run. Without `got_total_occurrences` (the old call shape), this cell
    fell through the exact-`==0` check to the SEMANTIC_CONFUSION catch-all.
    With it, the generalized low-frequency criterion now correctly
    classifies it as NEVER_TRAINED_VALUE_GAP -- the same, already-validated
    (Episode 43) mechanism as metric/product, not a new unpiloted one."""
    old = _classify_mechanism("resource", "repo", "logs", 5, "higher")
    assert old is FrequencyBiasMechanism.SEMANTIC_CONFUSION

    new = _classify_mechanism("resource", "repo", "logs", 5, "higher", got_total_occurrences=104)
    assert new is FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP


def test_classify_mechanism_low_frequency_threshold_does_not_sweep_in_boundary_semantic_confusion_cell():
    """`resource="data"` vs. `"billing"` (Episode 45, 17 total occurrences /
    12.5% share) is the real cell numerically closest to the reclassified
    `repo`/`logs` cell (5 occurrences / 4.6% share) that must NOT flip --
    it's a genuinely well-represented semantic confusion (17 real train
    occurrences), not a coverage gap, and Episode 45 never validated a fix
    for it. LOW_FREQUENCY_ABSOLUTE_THRESHOLD (5) and LOW_FREQUENCY_SHARE_
    THRESHOLD (0.05) are calibrated tightly around the one real diagnosed
    cell (Episode 62's guard-test found a looser 10/0.08 calibration too
    permissive), so this boundary case is excluded with even more margin
    than the original calibration needed."""
    result = _classify_mechanism("resource", "data", "billing", 17, "higher", got_total_occurrences=119)
    assert result is FrequencyBiasMechanism.SEMANTIC_CONFUSION


# --- Guard test: is the threshold itself too permissive? (Episode 62) ------

# NOT real diagnosed cells -- plausible HYPOTHETICAL lexically-distinct,
# low-frequency (field, expected, got) pairs, modeled on realistic
# agent_scope-shaped fields, constructed to land inside a threshold this
# episode considered (10 total occurrences / 8% share) before tightening
# it. Two represent real, documented-precedent risk shapes rather than
# invented worst cases: `restricted`/`read` mimics a rare branch of an
# otherwise-common enum field (the same procedural fix -- positive-only
# reinforcement of the rarer value -- that Episodes 45/47 found to be a
# net regression for near_lexical_competition); `temp`/`staging` mimics a
# single mislabeled pool example (c.f. Episode 40 Part 1's real
# `access`->`schedule` labeling-artifact finding) -- a frequency-only
# signal cannot distinguish "rare but genuinely correct" from "typo" at
# any threshold. At the loose (10, 0.08) calibration ALL FIVE guard cells
# auto-applied; this test locks in the tightened (5, 0.05) result instead:
# only the cell numerically closest to the one real diagnosed case
# (`temp`/`staging`, comparable count/share to `repo`/`logs` itself)
# still auto-applies -- the others fall back to manual review.
_GUARD_CELLS_NOT_REAL_DIAGNOSES = [
    # (field, action, expected, got, expected_total, got_total, expect_auto_apply)
    ("resource", "set_ttl", "key", "secret", 8, 95, False),
    ("agent", "grant_scope", "auditor", "inspector", 6, 70, False),
    ("resource", "revoke_scope", "config", "database", 9, 110, False),
    ("access", "grant_scope", "restricted", "read", 4, 60, False),
    ("resource", "read|grant_scope", "temp", "staging", 3, 90, True),
]


@pytest.mark.parametrize(
    "field,action,expected,got,exp_total,got_total,expect_auto_apply",
    _GUARD_CELLS_NOT_REAL_DIAGNOSES,
)
def test_low_frequency_threshold_guard_hypothetical_cells(
    field, action, expected, got, exp_total, got_total, expect_auto_apply
):
    mechanism = _classify_mechanism(field, expected, got, exp_total, "higher", got_total)
    auto_applies = mechanism is FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP
    assert auto_applies == expect_auto_apply, (
        f"{field}={expected!r}(n={exp_total}) vs {got!r}(n={got_total}) classified {mechanism.value}, "
        f"expected auto_apply={expect_auto_apply}"
    )


def test_six_mechanisms_all_reachable():
    """Sanity check that the 12 rows above exercise all six named
    sub-mechanisms, not a subset -- if a future edit collapses two
    mechanisms together this test catches it even though the per-row
    parametrized test above would still individually pass."""
    covered = {mechanism for *_, mechanism in _EPISODE41_ROWS}
    assert covered == set(FrequencyBiasMechanism)


# --- audit_pool_frequency vs. Episode 43's actual pre-fix diagnosis --------


def test_audit_pool_frequency_reproduces_episode43_never_trained_value_diagnosis():
    train_pool, _val_pool = _episode43_pre_fix_pool()

    report = audit_pool_frequency("agent_scope", train_pool, EPISODE40_METRIC_PRODUCT_FAILURES)

    assert report.n_frequency_bias_field_failures == len(EPISODE40_METRIC_PRODUCT_FAILURES)
    assert len(report.thin_cells) == 2

    by_value = {cell.expected: cell for cell in report.thin_cells}
    assert set(by_value) == {"metric", "product"}

    metric_cell = by_value["metric"]
    assert metric_cell.field == "resource"
    assert metric_cell.action == "revoke_scope"
    assert metric_cell.got == "metrics"
    assert metric_cell.expected_total_occurrences == 0
    assert metric_cell.mechanism is FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP
    assert set(metric_cell.seeds) == {"0", "1", "3", "4"}

    product_cell = by_value["product"]
    assert product_cell.field == "resource"
    assert product_cell.action == "read|grant_scope"
    assert product_cell.got == "production"
    assert product_cell.expected_total_occurrences == 0
    assert product_cell.mechanism is FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP
    assert set(product_cell.seeds) == {"1", "2", "3"}


def test_audit_pool_frequency_drops_single_seed_patterns():
    train_pool, _val_pool = _episode43_pre_fix_pool()
    single_seed_only = [EPISODE40_METRIC_PRODUCT_FAILURES[0]]  # metric, seed "0" only

    report = audit_pool_frequency("agent_scope", train_pool, single_seed_only)

    assert report.n_frequency_bias_field_failures == 1
    assert report.thin_cells == []
    assert RECURRENCE_THRESHOLD == 2


# --- synthesize_targeted_examples vs. Episode 43's actual built examples ---


def test_synthesize_targeted_examples_reproduces_episode43_example_set():
    train_pool, val_pool = _episode43_pre_fix_pool()
    report = audit_pool_frequency("agent_scope", train_pool, EPISODE40_METRIC_PRODUCT_FAILURES)
    by_value = {cell.expected: cell for cell in report.thin_cells}

    metric_result = synthesize_targeted_examples(by_value["metric"], train_pool, val_pool)
    product_result = synthesize_targeted_examples(by_value["product"], train_pool, val_pool)

    for result, expected_value, expected_action in (
        (metric_result, "metric", "revoke_scope"),
        (product_result, "product", "grant_scope"),
    ):
        assert result.verification.all_checks_pass, result.verification
        assert result.verification.cell_count_before == 0
        assert result.verification.cell_count_after >= 1
        assert len(result.examples) == 1
        answer = json.loads(result.examples[0]["answer"])
        assert answer["resource"] == expected_value
        assert answer["action"] == expected_action

    # Materially the same example SET as build_targeted_seeds_episode43.py's
    # hand-built NEW_EXAMPLES: 2 new positive-only examples, one per
    # targeted cell, each a new agent (not the val example's own "analytics"
    # / "developer"), each adding exactly the missing coverage and nothing
    # else. Combine both and re-verify against the pool together, the same
    # way Episode 43's script checked its combined NEW_EXAMPLES set.
    combined_new = metric_result.examples + product_result.examples
    assert len(combined_new) == 2
    combined_queries = [e["query"] for e in combined_new]
    assert len(set(combined_queries)) == 2  # no duplicate between the two synthesized examples

    train_queries = {e["query"] for e in _pool_to_dicts(train_pool)}
    val_queries = {e["query"] for e in _pool_to_dicts(val_pool)}
    for example in combined_new:
        answer = json.loads(example["answer"])
        assert {"resource", "action"} <= set(answer)
        assert example["query"] not in train_queries
        assert example["query"] not in val_queries


def test_synthesize_targeted_examples_rejects_unvalidated_action():
    train_pool, _val_pool = _episode43_pre_fix_pool()
    with pytest.raises(ValueError):
        synthesize_targeted_examples(("agent", "frontend", "create_agent"), train_pool, ())


def test_synthesize_targeted_examples_passes_when_cell_is_already_nonzero():
    """Regression test for a real bug Episode 45 caught on genuinely new
    data: `all_checks_pass` originally required `cell_count_before == 0`,
    which is only true for the never-trained-value-gap mechanism Episode 43
    targeted. A near_lexical_competition cell is, BY DEFINITION (Episode
    41's own taxonomy), already nonzero before the fix -- both values are
    trained, the competing one is just more frequent -- so requiring
    before==0 silently reported `all_checks_pass=False` for every one of
    the 4 real near-lexical cells Episode 45 found, even though the
    synthesis itself was correct (0 dup, 0 leak, coverage increased). Fixed
    to require a strict increase (cell_count_after > cell_count_before)
    instead. Uses `agent=monitor` under `read|grant_scope` -- a real cell
    from the checkpoint's own training pool, which has 2 pre-existing
    occurrences under that action (not 0)."""
    train_pool, _val_pool = _episode43_pre_fix_pool()
    train_dicts = _pool_to_dicts(train_pool)
    field_kinds = _pool_field_kinds(train_dicts)
    enum_fields = {k for k, v in field_kinds.items() if v.get("kind") == "enum"}
    value_index = _build_value_index(train_dicts, enum_fields)
    before = value_index.get("agent", {}).get("monitor", {}).get("read|grant_scope", 0)
    assert before > 0, "this test's premise requires a cell that is already nonzero, not never-trained"

    result = synthesize_targeted_examples(("agent", "monitor", "read|grant_scope"), train_pool, ())

    assert result.verification.cell_count_before == before
    assert result.verification.cell_count_after > before


# --- _build_query template-collision audit (Episode 62) --------------------

# "Known" resource values: every resource value that appears anywhere in
# this project's real, checkable data -- the seed spec (agent_scope_test.py
# SEED_DATA), the synthesizer's own default fillers, and every distinct
# resource value observed in Episode 59's real agent_scope val-failure data
# (both expected and got sides) -- plus the two nouns hard-coded into the
# templates themselves ("repo", "file") and one value that already ENDS in
# a template noun ("project-repo") -- the three cases FINDINGS.md Episode
# 62's audit actually found colliding before the fix. Not every value ever
# generated by a live amplify() run (never persisted), but every value this
# project can independently verify, per the module's own "hand-verify
# against real content" standing rule.
def _known_resource_values():
    from agent_scope_test import SEED_DATA

    seed_resources = {v["resource"] for _, v in SEED_DATA if "resource" in v}
    ep59 = json.loads(
        (REPO_ROOT / "docs/analysis/phase3-remediation-experiments"
         / "agent_scope_organ2m_ep59_real_e2e_retry_gpu_results.json").read_text(encoding="utf-8")
    )
    ep59_resources = set()
    for _q, exp, got in ep59["agent_scope"]["gate_failed_val_examples"]:
        for side in (exp, got):
            d = json.loads(side)
            if "resource" in d:
                ep59_resources.add(d["resource"])
    return sorted(
        seed_resources
        | set(_DEFAULT_FILLERS["resource"])
        | ep59_resources
        | {"repo", "file", "project-repo"}
    )


_ADJACENT_DUP_WORD_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)


@pytest.mark.parametrize("action_value", sorted(_ACTION_REQUIRED_KEYS))
def test_build_query_no_adjacent_duplicate_words_for_any_known_resource(action_value):
    """No rendered query should ever contain an exact adjacent duplicate
    word (case-insensitive) -- the bug Episode 59/60/61 found for
    `resource="repo"` under `set_ttl` ("...the repo repo grant..."), which
    Episode 62's audit found affects ALL FOUR templates (grant_scope/
    revoke_scope/set_ttl via their hard-coded "repo" suffix, rotate_key via
    "file"), plus `resource="project-repo"` (already ends in the "repo"
    noun) and the always-present "{agent} agent" pattern. Every one of
    these is checked here, for every action, against every known real
    resource value."""
    for resource in _known_resource_values():
        values = {"agent": "testagent", "resource": resource, "access": "read", "ttl": "12h"}
        query = _build_query(action_value, values)
        assert not _ADJACENT_DUP_WORD_RE.search(query), (
            f"adjacent duplicate word in query for action={action_value!r} resource={resource!r}: {query!r}"
        )


def test_build_query_no_adjacent_duplicate_words_for_agent_equal_to_agent_noun():
    """Secondary collision Episode 62's audit also found: every template
    has a fixed "{agent} agent" pattern, so agent="agent" would double the
    word too (no real seed currently uses this value, but the fix is
    general -- not specific to the resource field -- so this must also be
    covered, not just assumed safe)."""
    for action_value in sorted(_ACTION_REQUIRED_KEYS):
        values = {"agent": "agent", "resource": "billing", "access": "read", "ttl": "12h"}
        query = _build_query(action_value, values)
        assert not _ADJACENT_DUP_WORD_RE.search(query), (
            f"adjacent duplicate word in query for action={action_value!r} agent='agent': {query!r}"
        )


def test_build_query_set_ttl_repo_matches_real_failing_pattern_shape():
    """The specific motivating case: after the fix, `resource="repo"`
    under `set_ttl` should render as a natural, ungrammatical-word-free
    query -- and it should closely match the real shape of the val
    failures this is meant to fix ("extend the ops-agent's repo grant to
    last 12h", FINDINGS.md Episode 59/60), not just avoid the doubled word
    by accident."""
    query = _build_query("set_ttl", {"agent": "ops", "resource": "repo", "ttl": "12h"})
    assert query == "update the ops agent's repo grant to expire in 12h"
