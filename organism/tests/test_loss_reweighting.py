from organism.loop.failure_classifier import (
    _action_of_excluding,
    _build_value_index,
    _pool_field_kinds,
    _try_parse_json_obj,
)
from organism.loop.loss_reweighting import DEFAULT_MAX_WEIGHT, compute_example_weights


def test_rare_copy_field_value_gets_higher_weight_than_common():
    pairs = [
        (f"assign planner task {i}", '{"agent": "planner"}') for i in range(9)
    ] + [
        ("assign rareagent task", '{"agent": "rareagent"}'),
    ]
    weights = compute_example_weights(pairs)
    assert len(weights) == len(pairs)
    planner_weights = weights[:9]
    rare_weight = weights[9]
    assert rare_weight > max(planner_weights)


def test_weights_are_mean_normalized_to_one():
    pairs = [
        (f"assign planner task {i}", '{"agent": "planner"}') for i in range(9)
    ] + [
        ("assign rareagent task", '{"agent": "rareagent"}'),
    ]
    weights = compute_example_weights(pairs)
    assert abs(sum(weights) / len(weights) - 1.0) < 1e-6


def test_enum_only_field_never_triggers_reweighting():
    # "action" here repeats enough to classify as enum -- inverse-frequency
    # weighting must not apply to it (only copy-kind fields are targeted).
    pairs = [
        ("grant access", '{"action": "grant_scope"}'),
        ("grant access again", '{"action": "grant_scope"}'),
        ("revoke access", '{"action": "revoke_scope"}'),
        ("revoke access again", '{"action": "revoke_scope"}'),
    ]
    weights = compute_example_weights(pairs)
    assert weights == [1.0, 1.0, 1.0, 1.0]


def test_non_json_answers_get_neutral_weight():
    pairs = [("hello", "uryyb"), ("world", "jbeyq")]
    weights = compute_example_weights(pairs)
    assert weights == [1.0, 1.0]


def test_weights_respect_max_weight_clip():
    # 19 common + 1 singleton -- raw inverse-frequency ratio would exceed a
    # small max_weight, so the clip must visibly cap it.
    pairs = [
        (f"assign planner task {i}", '{"agent": "planner"}') for i in range(19)
    ] + [
        ("assign rareagent task", '{"agent": "rareagent"}'),
    ]
    weights = compute_example_weights(pairs, max_weight=2.0)
    assert max(weights) <= 2.0
    assert max(weights) == 2.0  # the rare example's raw weight does exceed the clip


def test_default_max_weight_is_ten():
    assert DEFAULT_MAX_WEIGHT == 10.0


def test_example_with_no_copy_field_present_is_neutral():
    # "action" is enum, "agent" is copy overall, but this ONE example's
    # answer only has "action" -- no copy field present in it at all, so it
    # must get a neutral weight rather than an arbitrary default.
    pairs = [
        ("create agent x", '{"action": "create_agent", "agent": "x"}'),
        ("create agent y", '{"action": "create_agent", "agent": "y"}'),
        ("revoke all", '{"action": "revoke_all"}'),
        ("revoke all again", '{"action": "revoke_all"}'),
    ]
    weights = compute_example_weights(pairs)
    # the revoke_all examples have no "agent" key at all
    assert weights[2] == weights[3]


# --- Hand-test for the per-field+action vs. per-field-only bug ---------
#
# The bug: the first version of compute_example_weights computed
# freq[field][value] as a flat POOL-WIDE count, ignoring action. But
# failure_classifier.py's FREQUENCY_BIAS bucket -- what this reweighting is
# meant to counteract -- is defined as a SAME-ACTION value-frequency
# confusion (_build_value_index buckets by _action_of_excluding, not a
# pool-wide tally). These tests cross-check compute_example_weights'
# internal frequency computation against the classifier's actual
# _build_value_index/_action_of_excluding output on the SAME synthetic
# pool, not just an independently hand-derived expectation.

_SAME_VALUE_DIFFERENT_ACTION_FREQUENCY_PAIRS = (
    [(f"grant search access {i}", '{"action": "grant_scope", "agent": "search"}') for i in range(9)]
    + [(f"revoke search access {i}", '{"action": "revoke_scope", "agent": "search"}') for i in range(2)]
)


def test_same_value_different_action_frequencies_are_computed_per_action():
    """"search" appears 11 times pool-wide (9x grant_scope, 2x revoke_scope)
    -- the OLD pool-wide-frequency bug would give every one of these 11
    examples the identical weight, since the value's pool-wide count never
    changes. The FIX must give the 2 revoke_scope-context examples a
    strictly higher weight than the 9 grant_scope-context examples, because
    "search" is rare (count=2) under revoke_scope but common (count=9)
    under grant_scope -- the same-action distinction FREQUENCY_BIAS is
    actually about."""
    pairs = _SAME_VALUE_DIFFERENT_ACTION_FREQUENCY_PAIRS
    weights = compute_example_weights(pairs)
    grant_scope_weights = weights[:9]
    revoke_scope_weights = weights[9:]
    assert min(revoke_scope_weights) > max(grant_scope_weights)
    # pool-wide, "search" is not a singleton (11 occurrences) -- if the old
    # bug were still present, ALL 11 weights would be identical (1.0 after
    # mean-normalization), which the strict inequality above already rules
    # out, but assert it explicitly too as a regression tripwire.
    assert len(set(round(w, 6) for w in weights)) == 2


def test_reweighting_frequency_matches_classifiers_own_value_index():
    """Direct cross-check: independently compute the same-action frequency
    via the classifier's OWN _build_value_index/_action_of_excluding on the
    identical pool, and confirm compute_example_weights' relative weight
    ordering agrees with it -- not a parallel hand-derived expectation."""
    pairs = _SAME_VALUE_DIFFERENT_ACTION_FREQUENCY_PAIRS
    pool_dicts = [{"query": q, "answer": a} for q, a in pairs]
    field_kinds = _pool_field_kinds(pool_dicts)
    assert field_kinds["agent"]["kind"] == "copy"
    assert field_kinds["action"]["kind"] == "enum"
    enum_fields = {k for k, v in field_kinds.items() if v.get("kind") == "enum"}
    value_index = _build_value_index(pool_dicts, enum_fields)

    expected_same_action_freq = []
    for _q, a in pairs:
        d = _try_parse_json_obj(a)
        action = _action_of_excluding(d, enum_fields, "agent")
        expected_same_action_freq.append(value_index["agent"]["search"][action])
    assert expected_same_action_freq == [9] * 9 + [2] * 2

    weights = compute_example_weights(pairs)
    # inverse-frequency ordering must match the classifier's own counts:
    # higher classifier-side frequency -> lower reweighting weight.
    for i in range(len(pairs)):
        for j in range(len(pairs)):
            if expected_same_action_freq[i] < expected_same_action_freq[j]:
                assert weights[i] > weights[j]
            elif expected_same_action_freq[i] == expected_same_action_freq[j]:
                assert abs(weights[i] - weights[j]) < 1e-9
