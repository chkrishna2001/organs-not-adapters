"""Unit tests for organism/loop/remediation_dispatch.py.

Dispatch-logic only -- no GPU run, per explicit instruction. Tested against
the same real captured data test_pool_frequency_audit.py already uses:

- Episode 43's real pre-fix pool + Episode 40's real
  EPISODE40_METRIC_PRODUCT_FAILURES (imported directly from
  test_pool_frequency_audit, not re-typed) -- two real
  never_trained_value_gap thin cells, the one mechanism this registry
  marks validated=True.
- A near_lexical_competition thin cell built from real raw failures pulled
  directly from the actual GPU results file
  docs/analysis/phase3-remediation-experiments/agent_scope_organ2m_ep45_diagnostic_seeds_0_4_gpu_results.json
  (condition_b_phase3's val_failures, all 5 seeds' occurrence of "add a
  monitoring agent with name 'monitor' to the logs repo"). Run against
  Episode 43's pre-fix pool, this reproduces the exact monitor/monitoring
  near_lexical_competition cell reported in
  docs/analysis/phase3-remediation-experiments/scripts/episode45_audit_pool_frequency_report.json
  (expected_total_occurrences=32, expected_occurrences_under_action=2,
  action="read|grant_scope") -- confirmed by hand before being pinned here,
  not assumed.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organism.loop import remediation_dispatch
from organism.loop.pool_frequency_audit import (
    FrequencyBiasMechanism,
    PoolFrequencyAuditReport,
    ThinCell,
)
from organism.loop.remediation_dispatch import (
    DispatchOutcome,
    _MECHANISM_VALIDATION_REGISTRY,
    dispatch_remediation,
)
from organism.tests.test_pool_frequency_audit import (
    EPISODE40_METRIC_PRODUCT_FAILURES,
    _episode43_pre_fix_pool,
)

# Real raw (query, expected, got, seed) failures, pulled verbatim from
# condition_b_phase3's val_failures in the actual Episode 45 diagnostic
# results file, all 5 seeds' occurrence of the exact same query -- the same
# real cell episode45_audit_pool_frequency_report.json reports as
# near_lexical_competition (agent field, expected="monitor", got="monitoring",
# action="read|grant_scope"). Seeds 3/4's `got` differs only in `access`
# (still "logs"/"monitoring" on the relevant field), kept verbatim.
NEAR_LEXICAL_MONITOR_FAILURES = [
    ("add a monitoring agent with name 'monitor' to the logs repo",
     '{"action": "grant_scope", "agent": "monitor", "resource": "logs", "access": "read"}',
     '{"action": "grant_scope", "agent": "monitoring", "resource": "logs", "access": "write"}',
     "0"),
    ("add a monitoring agent with name 'monitor' to the logs repo",
     '{"action": "grant_scope", "agent": "monitor", "resource": "logs", "access": "read"}',
     '{"action": "grant_scope", "agent": "monitoring", "resource": "logs", "access": "write"}',
     "1"),
    ("add a monitoring agent with name 'monitor' to the logs repo",
     '{"action": "grant_scope", "agent": "monitor", "resource": "logs", "access": "read"}',
     '{"action": "grant_scope", "agent": "monitoring", "resource": "logs", "access": "write"}',
     "2"),
    ("add a monitoring agent with name 'monitor' to the logs repo",
     '{"action": "grant_scope", "agent": "monitor", "resource": "logs", "access": "read"}',
     '{"action": "grant_scope", "agent": "monitoring", "resource": "logs", "access": "read"}',
     "3"),
    ("add a monitoring agent with name 'monitor' to the logs repo",
     '{"action": "grant_scope", "agent": "monitor", "resource": "logs", "access": "read"}',
     '{"action": "grant_scope", "agent": "monitoring", "resource": "logs", "access": "read"}',
     "4"),
]


# --- registry shape ----------------------------------------------------


def test_registry_covers_all_six_frequency_bias_mechanisms_plus_cross_action_gap():
    expected_keys = {m.value for m in FrequencyBiasMechanism} | {"cross_action_gap"}
    assert set(_MECHANISM_VALIDATION_REGISTRY) == expected_keys


def test_registry_validation_status_matches_instructed_table():
    validated = {k for k, v in _MECHANISM_VALIDATION_REGISTRY.items() if v.validated}
    assert validated == {
        FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value,
        "cross_action_gap",
    }


def test_near_lexical_competition_is_registered_unvalidated():
    entry = _MECHANISM_VALIDATION_REGISTRY[FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value]
    assert entry.validated is False
    assert "45" in entry.validated_by and "47" in entry.validated_by


# --- dispatch_remediation vs. real never_trained_value_gap data --------


def test_never_trained_value_gap_cells_auto_apply():
    train_pool, _val_pool = _episode43_pre_fix_pool()

    report = dispatch_remediation("agent_scope", train_pool, EPISODE40_METRIC_PRODUCT_FAILURES)

    assert len(report.dispatched) == 2
    assert len(report.auto_applied()) == 2
    assert len(report.needs_manual_review()) == 0
    for d in report.auto_applied():
        assert d.mechanism == FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value
        assert d.validated is True
        assert d.validated_by == "Episode 43"
        assert d.synthesis is not None
        assert d.synthesis.verification.all_checks_pass


def test_validated_mechanism_degrades_to_manual_review_when_action_unsynthesizable(monkeypatch):
    """Regression test for the real crash a real GPU run hit (FINDINGS.md
    Episode 58): a genuine `never_trained_value_gap` cell (validated=True
    in the registry) diagnosed under `action='create_agent'` -- an action
    `synthesize_targeted_examples` deliberately has no query template for
    (`_ACTION_REQUIRED_KEYS` only covers grant_scope/revoke_scope/
    rotate_key/set_ttl). Before the fix, the ValueError it raises was
    uncaught and crashed the entire acquisition loop. Now it must degrade
    to NEEDS_MANUAL_REVIEW instead -- the mechanism-level validation claim
    and this cell's specific synthesizability are different things, and a
    gap in the second must never escalate into a crash of the whole loop."""
    cell = ThinCell(
        field="agent",
        action="create_agent",
        expected="frontend",
        got="validator",
        seeds=["0", "1"],
        expected_occurrences_under_action=0,
        expected_total_occurrences=0,
        got_occurrences_under_action=2,
        got_total_occurrences=5,
        frequency_direction="higher",
        mechanism=FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP,
        example_query="register a new agent called frontend",
    )
    fake_audit = PoolFrequencyAuditReport(
        skill_name="agent_scope",
        n_frequency_bias_field_failures=1,
        n_distinct_patterns=1,
        thin_cells=[cell],
    )
    monkeypatch.setattr(remediation_dispatch, "audit_pool_frequency", lambda *a, **k: fake_audit)

    report = dispatch_remediation("agent_scope", pool=[], failures=[])

    assert len(report.dispatched) == 1
    d = report.dispatched[0]
    assert d.outcome is DispatchOutcome.NEEDS_MANUAL_REVIEW
    # the MECHANISM is still validated in general -- only this cell's
    # specific action couldn't be synthesized -- so `validated` stays True
    # and the reason names exactly why, not just "unvalidated".
    assert d.validated is True
    assert "create_agent" in d.validated_by
    assert "Episode 43" in d.validated_by  # the mechanism's own real validation citation preserved
    assert d.synthesis is None
    assert report.needs_manual_review() == [d]
    assert report.auto_applied() == []


# --- the Episode 45/47 regression test: near_lexical_competition must  ---
# --- never be routed to auto-apply, even though synthesis would succeed --


def test_near_lexical_competition_cell_reproduces_episode45_diagnosis():
    """Confirms the fixture itself before trusting the dispatch assertion
    below: these 5 real raw failures, run through the real pre-fix pool,
    must produce the exact monitor/monitoring cell
    episode45_audit_pool_frequency_report.json actually recorded. (Seeds
    0/1/2's `got` also carries a real, separate access=write field failure
    on the same query -- that legitimately produces a second,
    semantic_confusion thin cell alongside this one; kept, not filtered
    out, since the fixture is the real captured data verbatim.)"""
    train_pool, _val_pool = _episode43_pre_fix_pool()

    report = dispatch_remediation("agent_scope", train_pool, NEAR_LEXICAL_MONITOR_FAILURES)

    by_mechanism = {d.mechanism: d.cell for d in report.dispatched}
    assert FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value in by_mechanism
    cell = by_mechanism[FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value]
    assert cell.field == "agent"
    assert cell.action == "read|grant_scope"
    assert cell.expected == "monitor"
    assert cell.got == "monitoring"
    assert cell.mechanism is FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION
    assert cell.expected_total_occurrences == 32
    assert cell.expected_occurrences_under_action == 2


def test_near_lexical_competition_cell_never_auto_applies():
    """The regression test protecting Episode 45's finding: a
    near_lexical_competition cell must always come back NEEDS_MANUAL_REVIEW,
    with synthesis left untouched -- never routed to auto-apply. (The
    fixture's real access=write side-failure also produces a second,
    semantic_confusion cell -- also unvalidated, so nothing here auto-
    applies either way; asserted explicitly by mechanism, not by count,
    so this test isn't accidentally satisfied by that second cell.)"""
    train_pool, _val_pool = _episode43_pre_fix_pool()

    report = dispatch_remediation("agent_scope", train_pool, NEAR_LEXICAL_MONITOR_FAILURES)

    assert len(report.auto_applied()) == 0

    by_mechanism = {d.mechanism: d for d in report.needs_manual_review()}
    assert FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value in by_mechanism
    d = by_mechanism[FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value]
    assert d.validated is False
    assert d.outcome is DispatchOutcome.NEEDS_MANUAL_REVIEW
    assert d.synthesis is None


def test_near_lexical_competition_cell_never_auto_applies_even_though_synthesis_would_succeed():
    """Stronger version of the above: prove this isn't merely "we didn't
    call it" by chance -- synthesize_targeted_examples DOES successfully
    build examples for this exact cell (real, nonzero-before cell, same
    shape test_pool_frequency_audit.py's own
    test_synthesize_targeted_examples_passes_when_cell_is_already_nonzero
    already confirmed), yet dispatch_remediation still routes it to
    NEEDS_MANUAL_REVIEW rather than auto-applying that successful synthesis.
    """
    from organism.loop.pool_frequency_audit import synthesize_targeted_examples

    train_pool, _val_pool = _episode43_pre_fix_pool()
    report = dispatch_remediation("agent_scope", train_pool, NEAR_LEXICAL_MONITOR_FAILURES)
    cell = report.dispatched[0].cell

    direct_synthesis = synthesize_targeted_examples(cell, train_pool)
    assert direct_synthesis.verification.all_checks_pass  # synthesis itself is capable of succeeding

    assert report.dispatched[0].outcome is DispatchOutcome.NEEDS_MANUAL_REVIEW
    assert report.dispatched[0].synthesis is None


# --- mixed report: one validated, one not, in the same call ------------


def test_mixed_report_auto_applies_only_the_validated_cell():
    train_pool, _val_pool = _episode43_pre_fix_pool()
    mixed_failures = EPISODE40_METRIC_PRODUCT_FAILURES + NEAR_LEXICAL_MONITOR_FAILURES

    report = dispatch_remediation("agent_scope", train_pool, mixed_failures)

    # 2 never_trained_value_gap (metric/product, Episode 40) + 1
    # near_lexical_competition (monitor/monitoring) + 1 semantic_confusion
    # (read/write, the real access-field side-failure on the same monitor
    # query) -- 4 distinct recurring patterns total.
    assert len(report.dispatched) == 4
    assert len(report.auto_applied()) == 2
    assert len(report.needs_manual_review()) == 2
    mechanisms_auto_applied = {d.mechanism for d in report.auto_applied()}
    assert mechanisms_auto_applied == {FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value}
    mechanisms_manual_review = {d.mechanism for d in report.needs_manual_review()}
    assert mechanisms_manual_review == {
        FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value,
        FrequencyBiasMechanism.SEMANTIC_CONFUSION.value,
    }


def test_no_thin_cells_dispatches_nothing():
    train_pool, _val_pool = _episode43_pre_fix_pool()
    single_seed_only = [EPISODE40_METRIC_PRODUCT_FAILURES[0]]  # below RECURRENCE_THRESHOLD

    report = dispatch_remediation("agent_scope", train_pool, single_seed_only)

    assert report.dispatched == []
    assert report.auto_applied() == []
    assert report.needs_manual_review() == []
