from organism.loop.failure_classifier import ClassifierReport, FailureBucket
from organism.loop.remediation_policy import (
    RemediationAction,
    decide_remediation,
)


def _report(counts: dict, n_failure_examples: int = 1) -> ClassifierReport:
    full = {b: counts.get(b, 0) for b in FailureBucket}
    n = sum(full.values())
    fractions = {b: (c / n if n else 0.0) for b, c in full.items()}
    return ClassifierReport(
        skill_name="test_skill",
        n_failure_examples=n_failure_examples,
        n_field_failures=n,
        bucket_counts=full,
        bucket_fractions=fractions,
        field_failures=[],
    )


def test_contamination_hard_stops_even_if_not_the_plurality_bucket():
    # OUT_OF_POOL_GARBLE has more raw count, but ANY nonzero contamination
    # must still override it -- bad ground truth invalidates the rest.
    report = _report({
        FailureBucket.CONTAMINATION: 1,
        FailureBucket.OUT_OF_POOL_GARBLE: 10,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.HARD_STOP_CONTAMINATION


def test_out_of_pool_garble_plurality_requires_manual_review():
    report = _report({
        FailureBucket.OUT_OF_POOL_GARBLE: 5,
        FailureBucket.CROSS_ACTION_GAP: 2,
        FailureBucket.FREQUENCY_BIAS: 1,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NEEDS_MANUAL_REVIEW
    assert decision.dominant_bucket is FailureBucket.OUT_OF_POOL_GARBLE


def test_cross_action_gap_plurality_adds_targeted_seeds():
    report = _report({
        FailureBucket.CROSS_ACTION_GAP: 6,
        FailureBucket.OUT_OF_POOL_GARBLE: 2,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.ADD_TARGETED_SEEDS


def test_frequency_bias_plurality_needs_manual_review_not_escalate_or_reweight():
    # frequency_bias is advisory-only: its one hand-tested reweighting fix
    # attempt was voided by a since-fixed seeding bug (not confirmed or
    # refuted -- see module docstring), so it stays on the same untested
    # footing as the other three advisory buckets. A dominant frequency_bias
    # must yield NEEDS_MANUAL_REVIEW, never silently fall through to
    # ESCALATE_ORGAN_SIZE, and there is no more FLAG_FOR_LOSS_REWEIGHT
    # action to return at all -- it was removed, not just unused.
    report = _report({
        FailureBucket.FREQUENCY_BIAS: 8,
        FailureBucket.OUT_OF_POOL_GARBLE: 3,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NEEDS_MANUAL_REVIEW
    assert decision.action is not RemediationAction.ESCALATE_ORGAN_SIZE
    assert decision.dominant_bucket is FailureBucket.FREQUENCY_BIAS
    assert not hasattr(RemediationAction, "FLAG_FOR_LOSS_REWEIGHT")


def test_tied_buckets_produce_no_action_ambiguous():
    report = _report({
        FailureBucket.OUT_OF_POOL_GARBLE: 5,
        FailureBucket.CROSS_ACTION_GAP: 5,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NO_ACTION_AMBIGUOUS
    assert decision.dominant_bucket is None


def test_unclassified_plurality_is_ambiguous_not_actionable():
    report = _report({
        FailureBucket.UNCLASSIFIED: 7,
        FailureBucket.OUT_OF_POOL_GARBLE: 3,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NO_ACTION_AMBIGUOUS
    assert decision.dominant_bucket is FailureBucket.UNCLASSIFIED


def test_no_field_failures_is_a_distinct_no_action_outcome():
    report = _report({})
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NO_ACTION_NO_FAILURES


def test_decision_carries_full_bucket_breakdown_for_transparency():
    report = _report({
        FailureBucket.OUT_OF_POOL_GARBLE: 5,
        FailureBucket.CROSS_ACTION_GAP: 2,
    })
    decision = decide_remediation(report)
    assert decision.bucket_counts[FailureBucket.OUT_OF_POOL_GARBLE] == 5
    assert decision.bucket_counts[FailureBucket.CROSS_ACTION_GAP] == 2
    assert abs(sum(decision.bucket_fractions.values()) - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Advisory buckets (FIELD_SWAP / SPURIOUS_FIELD / ACTION_MISMATCH /
# FREQUENCY_BIAS / OUT_OF_POOL_GARBLE): no validated automatic fix exists
# yet for any of them -- all five
# are either unvalidated or heterogeneous (frequency_bias has a diagnosis but
# no uniform remedy; out_of_pool_garble has two negative size tests) -- so none
# of them may ever
# drive an automatic action. Either they lose the plurality to a real
# actionable bucket (in which case they still show up as advisory_flags),
# or they WIN the plurality, in which case the result must be
# NEEDS_MANUAL_REVIEW, not a guessed action.
# ---------------------------------------------------------------------------


def test_field_swap_plurality_yields_needs_manual_review_not_a_guessed_action():
    report = _report({
        FailureBucket.FIELD_SWAP: 6,
        FailureBucket.OUT_OF_POOL_GARBLE: 3,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NEEDS_MANUAL_REVIEW
    assert decision.dominant_bucket is FailureBucket.FIELD_SWAP


def test_spurious_field_plurality_yields_needs_manual_review():
    report = _report({
        FailureBucket.SPURIOUS_FIELD: 6,
        FailureBucket.FREQUENCY_BIAS: 3,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NEEDS_MANUAL_REVIEW
    assert decision.dominant_bucket is FailureBucket.SPURIOUS_FIELD


def test_action_mismatch_plurality_yields_needs_manual_review():
    report = _report({
        FailureBucket.ACTION_MISMATCH: 6,
        FailureBucket.CROSS_ACTION_GAP: 3,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NEEDS_MANUAL_REVIEW
    assert decision.dominant_bucket is FailureBucket.ACTION_MISMATCH


def test_advisory_flags_surfaced_even_when_actionable_bucket_wins():
    # out_of_pool_garble wins the plurality outright, but all five advisory
    # buckets are nonzero and must still show up as advisory flags
    # -- a caller must not lose visibility into them just because they
    # weren't the majority. Counts loosely mirror a real residual-failure
    # distribution.
    report = _report({
        FailureBucket.OUT_OF_POOL_GARBLE: 34,
        FailureBucket.FREQUENCY_BIAS: 30,
        FailureBucket.FIELD_SWAP: 4,
        FailureBucket.SPURIOUS_FIELD: 5,
        FailureBucket.ACTION_MISMATCH: 10,
        FailureBucket.CROSS_ACTION_GAP: 3,
    })
    decision = decide_remediation(report)
    assert decision.action is RemediationAction.NEEDS_MANUAL_REVIEW
    assert decision.dominant_bucket is FailureBucket.OUT_OF_POOL_GARBLE
    assert set(decision.advisory_flags) == {
        RemediationAction.FLAG_STRUCTURAL_REVIEW,
        RemediationAction.FLAG_SCHEMA_ENFORCEMENT,
        RemediationAction.FLAG_FOR_REVIEW,
    }


def test_out_of_pool_garble_surfaces_manual_review_flag():
    report = _report({
        FailureBucket.OUT_OF_POOL_GARBLE: 5,
    })
    decision = decide_remediation(report)
    assert decision.advisory_flags == [RemediationAction.FLAG_FOR_REVIEW]


def test_advisory_bucket_competes_in_the_same_plurality_as_actionable_buckets():
    # field_swap (5) must be able to outrank out_of_pool_garble (4) for
    # dominance purposes, even though only out_of_pool_garble is actionable
    # -- computing plurality over the actionable set alone would hide this.
    report = _report({
        FailureBucket.FIELD_SWAP: 5,
        FailureBucket.OUT_OF_POOL_GARBLE: 4,
    })
    decision = decide_remediation(report)
    assert decision.dominant_bucket is FailureBucket.FIELD_SWAP
    assert decision.action is RemediationAction.NEEDS_MANUAL_REVIEW


def test_advisory_flags_deduplicated_when_two_buckets_share_an_action():
    # action_mismatch and frequency_bias both map to FLAG_FOR_REVIEW -- a
    # report with both nonzero must surface it once, not twice.
    report = _report({
        FailureBucket.OUT_OF_POOL_GARBLE: 20,
        FailureBucket.ACTION_MISMATCH: 5,
        FailureBucket.FREQUENCY_BIAS: 3,
    })
    decision = decide_remediation(report)
    assert decision.advisory_flags == [RemediationAction.FLAG_FOR_REVIEW]


def test_frequency_bias_and_action_mismatch_share_flag_for_review_action():
    # Both buckets map to the SAME advisory action (flag_for_review), both
    # untested (action_mismatch: never diagnosed; frequency_bias: its one
    # test attempt was voided by a since-fixed seeding bug, not confirmed
    # or refuted) -- dominant_bucket is what disambiguates which, not the
    # action value itself.
    report_freq = _report({FailureBucket.FREQUENCY_BIAS: 5, FailureBucket.OUT_OF_POOL_GARBLE: 2})
    report_mismatch = _report({FailureBucket.ACTION_MISMATCH: 5, FailureBucket.OUT_OF_POOL_GARBLE: 2})

    decision_freq = decide_remediation(report_freq)
    decision_mismatch = decide_remediation(report_mismatch)

    # Both are NEEDS_MANUAL_REVIEW as the primary action (advisory buckets
    # never drive the primary action even when dominant)...
    assert decision_freq.action is RemediationAction.NEEDS_MANUAL_REVIEW
    assert decision_mismatch.action is RemediationAction.NEEDS_MANUAL_REVIEW
    # ...but the underlying advisory mapping (visible via dominant_bucket)
    # is the shared flag_for_review action for both.
    assert decision_freq.dominant_bucket is FailureBucket.FREQUENCY_BIAS
    assert decision_mismatch.dominant_bucket is FailureBucket.ACTION_MISMATCH
