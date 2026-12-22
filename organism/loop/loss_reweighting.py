"""Minimal viable inverse-frequency loss reweighting for copy-field targets.

Exists to TEST `remediation_policy.RemediationAction.FLAG_FOR_LOSS_REWEIGHT`
by hand, per this project's standing discipline (the same discipline that
caught `escalate_organ_size` about to fire on a plurality that turned out to
be `frequency_bias`, not `out_of_pool_garble`, once the classifier stopped
conflating mechanisms): don't wire an unvalidated remediation into
automation, run it once, look at the real before/after bucket distribution,
and only then decide whether it's a real fix or another hypothesis that
needs correcting.

Scope, deliberately minimal (not a research project): one scalar weight per
TRAINING EXAMPLE (not per-token, not per-field), computed once before
training from the training pool alone. For an example whose answer is a
flat JSON object, the weight is the inverse SAME-ACTION frequency of its
RAREST copy-kind field value (agent_scope: `agent`/`resource`/`ttl` --
`action`/`access` are enum-kind and excluded, since inverse-frequency
weighting on a small closed set would just teach the organ to ignore how
common an action genuinely is, which is not the failure mode
`frequency_bias` describes). Examples with no copy-kind fields present (or
non-JSON answers) get weight 1.0 (neutral). Weights are normalized to mean
1.0 across the pool (so the overall loss scale, and therefore the existing
learning rate, doesn't need retuning) and clipped to `max_weight` (so a
literal singleton value doesn't get an unboundedly large weight and
destabilize training).

BUG FOUND AND FIXED (this session): the first version of this module
computed `freq[field][value]` as a flat POOL-WIDE count, ignoring action
entirely. But `failure_classifier.py`'s `FREQUENCY_BIAS` bucket -- the exact
mechanism this reweighting is meant to counteract -- is explicitly a
SAME-ACTION value-frequency confusion (`_build_value_index` buckets every
field's value counts by `_action_of_excluding`, not a pool-wide tally; see
that module's own docstring). The mismatch is not cosmetic: a copy-field
value that is common under one action and rare under another looked
IDENTICALLY common to the old pool-wide count, so an example where that
value's occurrence was actually rare-in-context never got upweighted.
Fixed by reusing `_build_value_index`/`_action_of_excluding` directly
(field -> value -> action -> count) instead of a second, now-provably-
divergent frequency computation -- same "reuse, don't reinvent" rule this
project already applies to `FrozenCore._json_value_is_copied`. Hand-tested
against the classifier's actual output before use (see
`test_loss_reweighting.py`'s same-action tests) -- same discipline as the
weight-identity check for the seeding bug.

Reuses failure_classifier.py's field-kind inference (`_pool_field_kinds`),
JSON-parsing helper (`_try_parse_json_obj`), and same-action value index
(`_build_value_index`, `_action_of_excluding`) rather than reimplementing
copy/enum classification or frequency counting a second time in this
project.
"""

from __future__ import annotations

from typing import Optional

from organism.loop.failure_classifier import (
    _action_of_excluding,
    _build_value_index,
    _pool_field_kinds,
    _try_parse_json_obj,
)

DEFAULT_MAX_WEIGHT = 10.0


def compute_example_weights(
    train_pairs: list[tuple[str, str]],
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> list[float]:
    """One weight per `train_pairs` entry, same order, mean-normalized to
    1.0. Pure function over the training pool -- no model, no I/O, safe to
    call before every training run regardless of skill."""
    pool_dicts = [{"query": q, "answer": a} for q, a in train_pairs]
    field_kinds = _pool_field_kinds(pool_dicts)
    copy_fields = {k for k, v in field_kinds.items() if v.get("kind") == "copy"}
    enum_fields = {k for k, v in field_kinds.items() if v.get("kind") == "enum"}

    if not copy_fields:
        return [1.0] * len(train_pairs)

    parsed: list[Optional[dict]] = [_try_parse_json_obj(a) for _q, a in train_pairs]

    # field -> value -> action -> count, SAME structure/bucketing the
    # classifier's FREQUENCY_BIAS uses -- not a pool-wide tally.
    value_index = _build_value_index(pool_dicts, enum_fields)

    raw_weights: list[float] = []
    for d in parsed:
        if d is None:
            raw_weights.append(1.0)
            continue
        field_freqs = []
        for f in copy_fields:
            v = d.get(f)
            if isinstance(v, str) and v:
                action = _action_of_excluding(d, enum_fields, f)
                field_freqs.append(value_index[f][v][action])
        # No copy-kind field present in THIS example's answer (e.g. an
        # action whose schema omits every copy field) -- neutral weight,
        # nothing to rebalance for this one.
        raw_weights.append(1.0 / min(field_freqs) if field_freqs else 1.0)

    mean_weight = sum(raw_weights) / len(raw_weights)
    if mean_weight <= 0:
        return [1.0] * len(train_pairs)
    return [min(w / mean_weight, max_weight) for w in raw_weights]
