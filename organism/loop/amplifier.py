"""Core-driven synthetic data generation from K seed examples, wrapped with the
user confirm-or-correct flow. See ORGANISM-SPEC.md section 7 step 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from organism.core.frozen_core import AmplifyResult, Example, FrozenCore
from organism.loop import elicitation


@dataclass
class AmplificationOutcome:
    result: Optional[AmplifyResult]  # None if the user rejected it twice (failed gracefully)
    confirmed: bool
    attempts: int


def amplify_with_confirmation(
    core: FrozenCore,
    seed_examples: list[Example],
    n_target: int,
    batch_size: int = 20,
    field_schema: Optional[dict[str, dict]] = None,
) -> AmplificationOutcome:
    """core.amplify(seeds) -> show 5 random pairs -> user confirms (y/n).

    On "n": show the core's stated rule, let the user correct it in plain
    language, re-amplify ONCE using the user's correction verbatim as the rule
    (not re-inferred -- see `FrozenCore.amplify`'s `rule_override`); if
    rejected again, fail gracefully (`result=None`) rather than loop forever.

    `field_schema` is forwarded to the underlying `core.amplify()` call --
    same shape as `FrozenCore.amplify()`'s own `field_schema` (an explicit
    per-JSON-key declaration of the skill's answer structure). Defaults to
    None so existing callers that don't declare a schema are unchanged.
    """
    result = core.amplify(
        seed_examples, n_target=n_target, batch_size=batch_size, field_schema=field_schema,
    )
    if elicitation.confirm_amplified_rule(result):
        return AmplificationOutcome(result=result, confirmed=True, attempts=1)

    correction = elicitation.collect_rule_correction()
    result2 = core.amplify(
        seed_examples, n_target=n_target, batch_size=batch_size,
        rule_override=correction, field_schema=field_schema,
    )
    if elicitation.confirm_amplified_rule(result2):
        return AmplificationOutcome(result=result2, confirmed=True, attempts=2)

    return AmplificationOutcome(result=None, confirmed=False, attempts=2)
