"""Deterministic remediation-action selection from a failure_classifier.py
report. CORE-DECISION(v2) per ORGANISM-SPEC.md section 10, same as
failure_classifier.py: plain Python standing in for a future core judgment
call, not a model call -- see that module's docstring for the classifier
this consumes.

decide_remediation() is a pure function: ClassifierReport in, one
RemediationDecision out. It never trains, never re-amplifies, never touches
the registry -- the orchestrator (organism/loop/orchestrator.py) is what
acts on the returned RemediationAction; this module only decides which
action, and why.

Buckets split into two tiers, deliberately not treated the same way:

- ACTIONABLE (`_ACTIONABLE_BUCKETS`): CROSS_ACTION_GAP only. Its targeted-
  seed remediation is validated and may compete for the ONE automatic
  action taken.
- ADVISORY (`_ADVISORY_BUCKETS`): FIELD_SWAP, SPURIOUS_FIELD,
  ACTION_MISMATCH, FREQUENCY_BIAS, OUT_OF_POOL_GARBLE. Each gets a
  descriptive flag whenever
  its count is nonzero (`RemediationDecision.advisory_flags`), because each
  is a real, mechanically distinct failure mode worth surfacing -- but NONE
  of them has a validated fix yet:
    - field_swap: constrained decoding by field, or slot-disambiguation in
      the loss, are candidates, untested.
    - spurious_field: a post-generation schema validator would plausibly
      fix it without touching the organ at all, but that validator doesn't
      exist yet.
    - action_mismatch: root cause not yet diagnosed at all.
    - frequency_bias: the latest diagnosis shows several distinct
      sub-mechanisms rather than one uniform fix; an inverse-
      frequency loss reweighting (organism/loop/loss_reweighting.py) was
      hand-tested once, but that test's single training run predates a
      since-fixed bug where model weight initialization was never actually
      controlled by the training seed (see
      organism.organs.trainer.seed_everything's docstring) -- so its
      apparent regression could not be distinguished from ordinary
      initialization noise and is VOID, not evidence either way. A
      properly-seeded re-test (n=3 replicates against a 9-seed baseline
      distribution) came back with the reweighted mean comfortably inside
      normal baseline variance -- genuinely inconclusive, not confirmatory
      of harm or benefit. frequency_bias stays advisory on the same footing
      as the other three: untested, not refuted.
  Guessing an action for any of these four buckets would repeat the exact
  mistake this module's bucket taxonomy was built to stop making.

Decision policy, in order:

1. CONTAMINATION nonzero at all -> HARD_STOP_CONTAMINATION, regardless of
   its share of the failures and regardless of every other bucket's count.
   Bad ground truth invalidates any conclusion drawn from the rest of the
   classification, so nothing else is trustworthy until it's fixed.
2. Otherwise, find the bucket with a STRICT plurality (see _dominant_bucket)
   among ALL non-contamination buckets -- actionable, advisory, AND
   unclassified together in one competition. This is deliberate: an
   advisory bucket must be allowed to outrank the actionable ones, because
   silently computing plurality over only the actionable set would let a
   minority-explained action look decisive even when an unvalidated
   mechanism explains a comparable or larger share that an actionable-only
   view can't see.
   - No strict plurality at all -> NO_ACTION_AMBIGUOUS: surface the full
     breakdown, require explicit sign-off.
   - UNCLASSIFIED dominant -> NO_ACTION_AMBIGUOUS: an unexplained majority,
     same "we don't have a defined answer" outcome as a tie, distinct from
     the advisory case below (there, we DO have an explanation, just not
     yet a validated fix for it).
   - An ADVISORY bucket dominant (FIELD_SWAP / SPURIOUS_FIELD /
     ACTION_MISMATCH / FREQUENCY_BIAS) -> NEEDS_MANUAL_REVIEW. Distinct
     from NO_ACTION_AMBIGUOUS: this is not a tie and not an unexplained
     majority -- it's a majority we understand mechanically but have no
     validated automatic response for, so auto-remediation must not proceed
     even though the classification itself is confident.
   - An ACTIONABLE bucket dominant -> its mapped action
     (CROSS_ACTION_GAP -> ADD_TARGETED_SEEDS).

`advisory_flags` is populated independently of which branch above fires --
even when an actionable bucket wins the plurality outright, any nonzero
advisory bucket still shows up there, so a caller never loses visibility
into e.g. "4 field_swap failures also present" just because they weren't
the majority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from organism.loop.failure_classifier import ClassifierReport, FailureBucket

_ACTIONABLE_BUCKETS = (
    FailureBucket.CROSS_ACTION_GAP,
)

_ADVISORY_BUCKETS = (
    FailureBucket.FIELD_SWAP,
    FailureBucket.SPURIOUS_FIELD,
    FailureBucket.ACTION_MISMATCH,
    FailureBucket.FREQUENCY_BIAS,
    FailureBucket.OUT_OF_POOL_GARBLE,
)


class RemediationAction(Enum):
    ESCALATE_ORGAN_SIZE = "escalate_organ_size"
    ADD_TARGETED_SEEDS = "add_targeted_seeds"
    HARD_STOP_CONTAMINATION = "hard_stop_contamination"
    # Advisory-only actions -- see module docstring. Never chosen as the
    # primary `.action` for a bucket that's merely nonzero; only surfaced
    # via `advisory_flags`, OR as the primary `.action` in the specific case
    # where NEEDS_MANUAL_REVIEW's underlying dominant_bucket names one of
    # these (the caller can read dominant_bucket to know which).
    FLAG_STRUCTURAL_REVIEW = "flag_structural_review"      # field_swap
    FLAG_SCHEMA_ENFORCEMENT = "flag_schema_enforcement"    # spurious_field
    # flag_for_review is shared by two buckets, both advisory-only because
    # neither has a validated fix yet (action_mismatch: root cause never
    # diagnosed; frequency_bias: same -- its one hand-tested fix attempt
    # was voided by a since-fixed seeding bug, not confirmed or refuted) --
    # see module docstring. `dominant_bucket` on the returned decision
    # disambiguates which.
    FLAG_FOR_REVIEW = "flag_for_review"                    # action_mismatch, frequency_bias
    NEEDS_MANUAL_REVIEW = "needs_manual_review"
    NO_ACTION_AMBIGUOUS = "no_action_ambiguous"
    NO_ACTION_NO_FAILURES = "no_action_no_failures"


_BUCKET_TO_ACTION = {
    FailureBucket.CROSS_ACTION_GAP: RemediationAction.ADD_TARGETED_SEEDS,
}

_ADVISORY_BUCKET_TO_ACTION = {
    FailureBucket.FIELD_SWAP: RemediationAction.FLAG_STRUCTURAL_REVIEW,
    FailureBucket.SPURIOUS_FIELD: RemediationAction.FLAG_SCHEMA_ENFORCEMENT,
    FailureBucket.ACTION_MISMATCH: RemediationAction.FLAG_FOR_REVIEW,
    FailureBucket.FREQUENCY_BIAS: RemediationAction.FLAG_FOR_REVIEW,
    FailureBucket.OUT_OF_POOL_GARBLE: RemediationAction.FLAG_FOR_REVIEW,
}


@dataclass
class RemediationDecision:
    action: RemediationAction
    reasoning: str
    dominant_bucket: Optional[FailureBucket]
    bucket_counts: dict  # FailureBucket -> int, same as the report's, kept for a self-contained log entry
    bucket_fractions: dict  # FailureBucket -> float
    # Descriptive flags for any ADVISORY bucket that's nonzero in this report,
    # regardless of which
    # bucket won the plurality -- see module docstring.
    advisory_flags: list[RemediationAction] = field(default_factory=list)


def _dominant_bucket(counts: dict) -> Optional[FailureBucket]:
    """The bucket with a STRICT plurality among `counts` (dict of bucket ->
    count restricted to the buckets under consideration): its count must be
    the single highest, no ties. Returns None if every count is 0, or if the
    top count is shared by 2+ buckets."""
    nonzero = {b: c for b, c in counts.items() if c > 0}
    if not nonzero:
        return None
    max_count = max(nonzero.values())
    leaders = [b for b, c in nonzero.items() if c == max_count]
    return leaders[0] if len(leaders) == 1 else None


def _advisory_flags(report: ClassifierReport) -> list[RemediationAction]:
    """Deduplicated, order-preserving -- ACTION_MISMATCH and FREQUENCY_BIAS
    both map to FLAG_FOR_REVIEW (see module docstring), so a report with
    both nonzero must surface that action once, not twice."""
    seen: list[RemediationAction] = []
    for b in _ADVISORY_BUCKETS:
        if report.bucket_counts.get(b, 0) > 0:
            action = _ADVISORY_BUCKET_TO_ACTION[b]
            if action not in seen:
                seen.append(action)
    return seen


def decide_remediation(report: ClassifierReport) -> RemediationDecision:
    if report.n_field_failures == 0:
        return RemediationDecision(
            action=RemediationAction.NO_ACTION_NO_FAILURES,
            reasoning="classifier report has zero field failures -- nothing to remediate",
            dominant_bucket=None,
            bucket_counts=dict(report.bucket_counts),
            bucket_fractions=dict(report.bucket_fractions),
        )

    if report.contamination_detected:
        n = report.bucket_counts[FailureBucket.CONTAMINATION]
        return RemediationDecision(
            action=RemediationAction.HARD_STOP_CONTAMINATION,
            reasoning=(
                f"{n} field failure(s) classified as CONTAMINATION (bad ground truth in the "
                "training/val pool, not a model failure) -- surfacing to the user immediately; "
                "no other remediation may proceed until this is resolved"
            ),
            dominant_bucket=FailureBucket.CONTAMINATION,
            bucket_counts=dict(report.bucket_counts),
            bucket_fractions=dict(report.bucket_fractions),
        )

    advisory_flags = _advisory_flags(report)

    all_considered_counts = {
        b: report.bucket_counts.get(b, 0)
        for b in (*_ACTIONABLE_BUCKETS, *_ADVISORY_BUCKETS, FailureBucket.UNCLASSIFIED)
    }
    dominant = _dominant_bucket(all_considered_counts)

    if dominant is None:
        return RemediationDecision(
            action=RemediationAction.NO_ACTION_AMBIGUOUS,
            reasoning=(
                "no bucket has a clear (strict, untied) plurality among "
                f"{ {b.value: c for b, c in all_considered_counts.items()} } -- "
                "requires explicit sign-off before remediating"
            ),
            dominant_bucket=None,
            bucket_counts=dict(report.bucket_counts),
            bucket_fractions=dict(report.bucket_fractions),
            advisory_flags=advisory_flags,
        )

    if dominant is FailureBucket.UNCLASSIFIED:
        return RemediationDecision(
            action=RemediationAction.NO_ACTION_AMBIGUOUS,
            reasoning=(
                f"UNCLASSIFIED is the dominant bucket ({all_considered_counts[dominant]}/"
                f"{report.n_field_failures} field failures) -- no defined remediation for "
                "an unexplained majority; requires manual review"
            ),
            dominant_bucket=dominant,
            bucket_counts=dict(report.bucket_counts),
            bucket_fractions=dict(report.bucket_fractions),
            advisory_flags=advisory_flags,
        )

    if dominant in _ADVISORY_BUCKETS:
        return RemediationDecision(
            action=RemediationAction.NEEDS_MANUAL_REVIEW,
            reasoning=(
                f"{dominant.value} is the dominant bucket ({all_considered_counts[dominant]}/"
                f"{report.n_field_failures} field failures), but it has no validated automatic "
                f"remediation yet (would map to {_ADVISORY_BUCKET_TO_ACTION[dominant].value}, "
                "advisory-only) -- auto-remediation must not proceed on an unvalidated majority"
            ),
            dominant_bucket=dominant,
            bucket_counts=dict(report.bucket_counts),
            bucket_fractions=dict(report.bucket_fractions),
            advisory_flags=advisory_flags,
        )

    action = _BUCKET_TO_ACTION[dominant]
    return RemediationDecision(
        action=action,
        reasoning=(
            f"{dominant.value} is the dominant bucket ({all_considered_counts[dominant]}/"
            f"{report.n_field_failures} field failures) -> {action.value}"
        ),
        dominant_bucket=dominant,
        bucket_counts=dict(report.bucket_counts),
        bucket_fractions=dict(report.bucket_fractions),
        advisory_flags=advisory_flags,
    )
