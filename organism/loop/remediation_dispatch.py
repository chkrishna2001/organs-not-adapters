"""Dispatch layer on top of pool_frequency_audit.py: decides, per diagnosed
cell, whether its mechanism has a validated remedy and only auto-applies
`synthesize_targeted_examples` when it does. Everything else comes back as
`NEEDS_MANUAL_REVIEW` with the diagnosis attached -- never silently
skipped, never auto-applied on the strength of "synthesis would probably
work."

This exists because "diagnosed" and "safe to auto-fix" are not the same
claim. Episode 41 named six frequency_bias sub-mechanisms; only one of them
(never_trained_value_gap, Episode 43) has ever been piloted and shown to
help. near_lexical_competition has been tried twice and failed twice, in
two different ways: Episode 45's data-level positive-only reinforcement was
a net regression, and Episode 47's decode-time correction was actively
unsafe (broke 71/130 already-correct val answers via cross-field
vocabulary collision). A dispatcher that ran `synthesize_targeted_examples`
for every thin cell `audit_pool_frequency` found, on the theory that
"the synthesis checks pass, so it's fine," would auto-apply exactly the
remedy Episode 45 already measured as harmful. That is the failure mode
this module is built to make structurally impossible: the routing decision
lives in one explicit table, keyed by mechanism name, not in ad hoc
if/else branches that could quietly grow a case for an unvalidated
mechanism.

`_MECHANISM_VALIDATION_REGISTRY` is that table. Its keys are mechanism
name strings -- the six `FrequencyBiasMechanism` values `audit_pool_frequency`
actually produces, plus `cross_action_gap` (`FailureBucket.CROSS_ACTION_GAP`,
validated by Episodes 23/30/32 via `remediation_policy.py`'s
`ADD_TARGETED_SEEDS` action). `cross_action_gap` cells never come out of
`audit_pool_frequency` (it only ever classifies FREQUENCY_BIAS field
failures into `ThinCell`s), so this entry cannot currently be looked up by
`dispatch_remediation`. It stays in the registry anyway, for two reasons:
it is a real validated mechanism this project has evidence for, and it
demonstrates the registry's whole point -- a validated mechanism from a
different diagnostic path is a one-line addition here, not a new code
path. Adding a real cross_action_gap diagnostic source later does not
require touching the routing logic, only adding a lookup that produces
cells tagged that way.

Adding a newly-validated mechanism is meant to be exactly one line: change
its `validated` bool (and `validated_by` citation) in
`_MECHANISM_VALIDATION_REGISTRY`. Nothing else in this module should need
to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from organism.loop.pool_frequency_audit import (
    FrequencyBiasMechanism,
    PoolFrequencyAuditReport,
    SynthesisResult,
    ThinCell,
    audit_pool_frequency,
    synthesize_targeted_examples,
)


class DispatchOutcome(Enum):
    AUTO_APPLIED = "auto_applied"
    NEEDS_MANUAL_REVIEW = "needs_manual_review"


@dataclass(frozen=True)
class MechanismValidation:
    """One registry entry: is this mechanism's remedy validated, and by what."""

    validated: bool
    validated_by: str  # episode reference, e.g. "Episode 43" or "unpiloted"


# The single, explicit, auditable routing table -- see module docstring.
# Every mechanism `audit_pool_frequency` can produce MUST have an entry here;
# `dispatch_remediation` raises if one is missing rather than silently
# defaulting to either auto-apply or manual-review, since a missing entry is
# a bug in this table, not a legitimate "unvalidated" state.
_MECHANISM_VALIDATION_REGISTRY: dict[str, MechanismValidation] = {
    FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value: MechanismValidation(
        validated=True,
        validated_by="Episode 43",
    ),
    FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value: MechanismValidation(
        validated=False,
        validated_by=(
            "Episodes 45, 47 -- both failed: Episode 45's data-level positive-only "
            "reinforcement was a net regression; Episode 47's decode-time correction "
            "was actively unsafe (cross-field vocabulary contamination)"
        ),
    ),
    FrequencyBiasMechanism.INVERTED_LEXICAL_PREFERENCE.value: MechanismValidation(
        validated=False,
        validated_by="unpiloted",
    ),
    FrequencyBiasMechanism.SEMANTIC_CONFUSION.value: MechanismValidation(
        validated=False,
        validated_by="unpiloted",
    ),
    FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION.value: MechanismValidation(
        validated=False,
        validated_by="unpiloted",
    ),
    FrequencyBiasMechanism.CASING_LABELING_ARTIFACT.value: MechanismValidation(
        validated=False,
        validated_by="unpiloted",
    ),
    # Not reachable via audit_pool_frequency today -- see module docstring.
    "cross_action_gap": MechanismValidation(
        validated=True,
        validated_by="Episodes 23, 30, 32",
    ),
}


@dataclass
class CellDispatch:
    """The routing outcome for one diagnosed ThinCell."""

    cell: ThinCell
    mechanism: str
    validated: bool
    validated_by: str
    outcome: DispatchOutcome
    # Populated only when outcome is AUTO_APPLIED.
    synthesis: Optional[SynthesisResult] = None


@dataclass
class DispatchReport:
    skill_name: str
    audit: PoolFrequencyAuditReport
    dispatched: list = field(default_factory=list)  # list[CellDispatch]

    def auto_applied(self) -> list:
        return [d for d in self.dispatched if d.outcome is DispatchOutcome.AUTO_APPLIED]

    def needs_manual_review(self) -> list:
        return [d for d in self.dispatched if d.outcome is DispatchOutcome.NEEDS_MANUAL_REVIEW]


def dispatch_remediation(
    skill_name: str,
    pool: list,
    failures: list,
    n_examples: int = 1,
) -> DispatchReport:
    """1. Diagnose `failures` against `pool` via `audit_pool_frequency`.
    2. For each resulting ThinCell, look up its mechanism in
       `_MECHANISM_VALIDATION_REGISTRY`.
    3. Only a `validated=True` mechanism gets `synthesize_targeted_examples`
       called automatically (against `pool` as the train pool, no val pool --
       callers that need val-leakage checking should call
       `synthesize_targeted_examples` directly with both pools). Everything
       else comes back tagged NEEDS_MANUAL_REVIEW with the full diagnosis
       attached, and `synthesize_targeted_examples` is never called for it.

    A mechanism being `validated=True` is a claim about the MECHANISM in
    general, not a guarantee that `synthesize_targeted_examples` has a
    query template for THIS cell's specific `action` --
    `_ACTION_REQUIRED_KEYS` (pool_frequency_audit.py) only covers a subset
    of agent_scope's actions by design (its own docstring: "create_agent
    has no validated query template to reuse, so synthesize_targeted_
    examples raises rather than guessing one"). A real end-to-end run
    hit exactly this -- a genuine never_trained_value_gap cell under
    action='create_agent' -- and the uncaught ValueError crashed the
    entire acquisition loop instead of degrading gracefully (see
    FINDINGS.md's Episode 58). Caught here and routed to
    NEEDS_MANUAL_REVIEW instead: the mechanism-validation claim and the
    per-cell synthesizability claim are different things, and a gap in
    the second must never silently escalate into a crash of the whole
    loop -- the same "surfaced, never silently skipped" standing rule
    this module's docstring already states for genuinely unvalidated
    mechanisms.
    """
    audit = audit_pool_frequency(skill_name, pool, failures)

    dispatched = []
    for cell in audit.thin_cells:
        mechanism_key = cell.mechanism.value
        if mechanism_key not in _MECHANISM_VALIDATION_REGISTRY:
            raise KeyError(
                f"mechanism {mechanism_key!r} has no entry in _MECHANISM_VALIDATION_REGISTRY -- "
                "every mechanism audit_pool_frequency can produce must be explicitly registered "
                "as validated or unvalidated, never left to an implicit default"
            )
        validation = _MECHANISM_VALIDATION_REGISTRY[mechanism_key]

        if validation.validated:
            try:
                synthesis = synthesize_targeted_examples(cell, pool, n_examples=n_examples)
            except ValueError as exc:
                dispatched.append(
                    CellDispatch(
                        cell=cell,
                        mechanism=mechanism_key,
                        validated=True,
                        validated_by=(
                            f"{validation.validated_by} -- but synthesize_targeted_examples "
                            f"could not synthesize this specific cell (action={cell.action!r}): {exc}"
                        ),
                        outcome=DispatchOutcome.NEEDS_MANUAL_REVIEW,
                        synthesis=None,
                    )
                )
                continue
            dispatched.append(
                CellDispatch(
                    cell=cell,
                    mechanism=mechanism_key,
                    validated=True,
                    validated_by=validation.validated_by,
                    outcome=DispatchOutcome.AUTO_APPLIED,
                    synthesis=synthesis,
                )
            )
        else:
            dispatched.append(
                CellDispatch(
                    cell=cell,
                    mechanism=mechanism_key,
                    validated=False,
                    validated_by=validation.validated_by,
                    outcome=DispatchOutcome.NEEDS_MANUAL_REVIEW,
                    synthesis=None,
                )
            )

    return DispatchReport(skill_name=skill_name, audit=audit, dispatched=dispatched)
