from organism.core.frozen_core import Example
from organism.loop.failure_classifier import (
    FailureBucket,
    classify_gate_failures,
)


def _json_pool():
    """A small synthetic agent_scope-shaped pool covering all five buckets
    deliberately, so each test can target one mechanism in isolation. Every
    action value repeats >=2x (the project's closed-vocabulary-coverage
    convention) so "action" classifies as an enum field, and every "agent"
    value except the deliberately contaminated one is a literal substring of
    its own query so "agent" classifies as a (majority) copy field."""
    return [
        Example("give the search agent read access to the billing repo for 24h",
                '{"action": "grant_scope", "agent": "search", "resource": "billing", "access": "read", "ttl": "24h"}'),
        Example("give the planner agent write access to the billing repo for 1h",
                '{"action": "grant_scope", "agent": "planner", "resource": "billing", "access": "write", "ttl": "1h"}'),
        Example("give the planner agent write access to the billing repo for 2h",
                '{"action": "grant_scope", "agent": "planner", "resource": "billing", "access": "write", "ttl": "2h"}'),
        Example("give the planner agent write access to the billing repo for 3h",
                '{"action": "grant_scope", "agent": "planner", "resource": "billing", "access": "write", "ttl": "3h"}'),
        Example("give the search agent write access to the billing repo for 5h",
                '{"action": "grant_scope", "agent": "search", "resource": "billing", "access": "write", "ttl": "5h"}'),
        Example("register a new agent called triage",
                '{"action": "create_agent", "agent": "triage"}'),
        Example("register a new agent called triage again",
                '{"action": "create_agent", "agent": "triage"}'),
        Example("rotate the api key for the planner agent",
                '{"action": "rotate_key", "agent": "planner"}'),
        Example("rotate the api key for the analyst agent",
                '{"action": "rotate_key", "agent": "analyst"}'),
        # deliberately contaminated: "audit-team" (hyphenated) is not a
        # literal substring of the query's "audit team" (space-separated) --
        # same shape as the real hyphen/space contamination incident this
        # project already hit once (frozen_core.py:641's docstring).
        Example("give the audit team agent write access to the secrets repo for 6h",
                '{"action": "grant_scope", "agent": "audit-team", "resource": "secrets", "access": "write", "ttl": "6h"}'),
    ]


def test_cross_action_gap_when_expected_value_seen_only_under_other_action():
    pool = _json_pool()
    # "triage" appears in the pool only under create_agent, never grant_scope.
    failures = [
        (
            "give the triage agent read access to the billing repo for 1h",
            '{"action": "grant_scope", "agent": "triage", "resource": "billing", "access": "read", "ttl": "1h"}',
            '{"action": "grant_scope", "agent": "search", "resource": "billing", "access": "read", "ttl": "1h"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    agent_field = [f for f in report.field_failures if f.field_name == "agent"][0]
    assert agent_field.bucket is FailureBucket.CROSS_ACTION_GAP


def test_out_of_pool_garble_when_got_value_matches_nothing_in_pool():
    pool = _json_pool()
    failures = [
        (
            "rotate the api key for the analyst agent",
            '{"action": "rotate_key", "agent": "analyst"}',
            '{"action": "rotate_key", "agent": "zzznever_seen_zzz"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    agent_field = [f for f in report.field_failures if f.field_name == "agent"][0]
    assert agent_field.bucket is FailureBucket.OUT_OF_POOL_GARBLE


def test_frequency_bias_when_got_is_more_frequent_pool_value_under_same_action():
    pool = _json_pool()
    # Under grant_scope, "planner" appears 3x, "search" appears 1x. A miss
    # that expected "search" but got the more frequent "planner" (both real
    # grant_scope values) should be FREQUENCY_BIAS.
    failures = [
        (
            "give the search agent write access to the billing repo for 5h",
            '{"action": "grant_scope", "agent": "search", "resource": "billing", "access": "write", "ttl": "5h"}',
            '{"action": "grant_scope", "agent": "planner", "resource": "billing", "access": "write", "ttl": "5h"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    agent_field = [f for f in report.field_failures if f.field_name == "agent"][0]
    assert agent_field.bucket is FailureBucket.FREQUENCY_BIAS
    assert agent_field.frequency_direction == "higher"


def test_contamination_when_expected_value_not_substring_of_its_own_query():
    pool = _json_pool()
    # The pool itself contains a contaminated example (agent="audit-team" not
    # a literal substring of its own query); a val failure using that SAME
    # bad ground truth as its `expected` must be flagged CONTAMINATION, not
    # treated as a normal model miss.
    failures = [
        (
            "give the audit team agent write access to the secrets repo for 6h",
            '{"action": "grant_scope", "agent": "audit-team", "resource": "secrets", "access": "write", "ttl": "6h"}',
            '{"action": "grant_scope", "agent": "audit", "resource": "secrets", "access": "write", "ttl": "6h"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    agent_field = [f for f in report.field_failures if f.field_name == "agent"][0]
    assert agent_field.bucket is FailureBucket.CONTAMINATION
    assert report.contamination_detected is True


def test_contamination_takes_priority_over_cross_action_gap():
    # Same setup as the cross-action-gap test, but the query itself doesn't
    # contain the expected value at all -- contamination must win even
    # though the value also happens to exist only under another action.
    pool = _json_pool()
    failures = [
        (
            "grant an agent access to billing for 1h",  # no agent name at all in the query
            '{"action": "grant_scope", "agent": "triage", "resource": "billing", "access": "read", "ttl": "1h"}',
            '{"action": "grant_scope", "agent": "search", "resource": "billing", "access": "read", "ttl": "1h"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    agent_field = [f for f in report.field_failures if f.field_name == "agent"][0]
    assert agent_field.bucket is FailureBucket.CONTAMINATION


def test_tied_frequency_is_frequency_bias_with_tied_direction():
    # Direction-agnostic FREQUENCY_BIAS: got and expected are both real
    # pool values under the same action, tied at frequency 1 each -- this
    # must still be FREQUENCY_BIAS (confused two real in-action values),
    # just carrying frequency_direction="tied" rather than "higher".
    pool = [
        Example("rotate the api key for the planner agent", '{"action": "rotate_key", "agent": "planner"}'),
        Example("rotate the api key for the search agent", '{"action": "rotate_key", "agent": "search"}'),
        # A second action value repeating >=2x, purely so "action" itself
        # classifies as enum (the closed-vocabulary bar) -- otherwise this
        # 1-distinct-action pool wouldn't group by action at all, which
        # would make the test pass for an unintended reason.
        Example("register a new agent called triage", '{"action": "create_agent", "agent": "triage"}'),
        Example("register a new agent called triage again", '{"action": "create_agent", "agent": "triage"}'),
    ]
    failures = [
        (
            "rotate the api key for the search agent",
            '{"action": "rotate_key", "agent": "search"}',
            '{"action": "rotate_key", "agent": "planner"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    agent_field = [f for f in report.field_failures if f.field_name == "agent"][0]
    assert agent_field.bucket is FailureBucket.FREQUENCY_BIAS
    assert agent_field.frequency_direction == "tied"


def test_frequency_bias_lower_direction_when_got_is_less_frequent():
    pool = [
        Example("rotate the api key for the planner agent", '{"action": "rotate_key", "agent": "planner"}'),
        Example("rotate the api key for the search agent 1", '{"action": "rotate_key", "agent": "search"}'),
        Example("rotate the api key for the search agent 2", '{"action": "rotate_key", "agent": "search"}'),
        Example("rotate the api key for the search agent 3", '{"action": "rotate_key", "agent": "search"}'),
        Example("register a new agent called triage", '{"action": "create_agent", "agent": "triage"}'),
        Example("register a new agent called triage again", '{"action": "create_agent", "agent": "triage"}'),
    ]
    failures = [
        (
            "rotate the api key for the search agent",
            '{"action": "rotate_key", "agent": "search"}',
            '{"action": "rotate_key", "agent": "planner"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    agent_field = [f for f in report.field_failures if f.field_name == "agent"][0]
    # expected="search" occurs 3x under rotate_key, got="planner" only 1x --
    # got is the LESS common of two real in-action values.
    assert agent_field.bucket is FailureBucket.FREQUENCY_BIAS
    assert agent_field.frequency_direction == "lower"


def test_flat_string_answer_skill_has_no_action_and_never_cross_action_gaps():
    pool = [
        Example("hello", "uryyb"),
        Example("world", "jbeyq"),
    ]
    failures = [("hello", "uryyb", "wrong")]
    report = classify_gate_failures("rot13_cipher", pool, failures)
    assert len(report.field_failures) == 1
    ff = report.field_failures[0]
    assert ff.field_name == "value"
    assert ff.action is None
    assert ff.bucket is FailureBucket.OUT_OF_POOL_GARBLE  # "wrong" never appears in the pool


def test_report_bucket_counts_and_fractions_sum_correctly():
    pool = _json_pool()
    failures = [
        (
            "rotate the api key for the analyst agent",
            '{"action": "rotate_key", "agent": "analyst"}',
            '{"action": "rotate_key", "agent": "zzznever_seen_zzz"}',
        ),
        (
            "register a new agent called triage",
            '{"action": "create_agent", "agent": "triage"}',
            '{"action": "create_agent", "agent": "triage"}',
        ),  # correct -- contributes zero field failures
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    assert report.n_failure_examples == 2
    assert report.n_field_failures == 1
    assert sum(report.bucket_counts.values()) == 1
    assert abs(sum(report.bucket_fractions.values()) - 1.0) < 1e-9


def test_accepts_pool_as_plain_dicts_not_just_example_objects():
    pool = [
        {"query": "hello", "answer": "uryyb"},
        {"query": "world", "answer": "jbeyq"},
    ]
    failures = [("hello", "uryyb", "totally_novel_output")]
    report = classify_gate_failures("rot13_cipher", pool, failures)
    assert report.n_field_failures == 1
    assert report.field_failures[0].bucket is FailureBucket.OUT_OF_POOL_GARBLE


def test_field_swap_when_got_matches_a_different_fields_expected_value():
    pool = _json_pool()
    # The model put "developer" (the correct AGENT value) into the
    # RESOURCE field instead, and something else into agent -- the resource
    # field's own miss should be FIELD_SWAP, not any same-action bucket.
    failures = [
        (
            "remove all privileges from developer on devrepo",
            '{"action": "revoke_scope", "agent": "developer", "resource": "devrepo"}',
            '{"action": "revoke_scope", "agent": "all", "resource": "developer"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    resource_field = [f for f in report.field_failures if f.field_name == "resource"][0]
    assert resource_field.bucket is FailureBucket.FIELD_SWAP
    assert resource_field.detail["swapped_from_field"] == "agent"


def test_field_swap_takes_priority_over_out_of_pool_garble():
    # "developer" as a resource value never appears in the pool at all (it's
    # only ever an agent name there) -- without the swap check this would
    # otherwise look like OUT_OF_POOL_GARBLE. The swap explanation is more
    # specific and must win.
    pool = [
        Example("give the developer agent write access to the billing repo for 1h",
                '{"action": "grant_scope", "agent": "developer", "resource": "billing", "access": "write", "ttl": "1h"}'),
        Example("remove the analyst agent's access to the billing repo",
                '{"action": "revoke_scope", "agent": "analyst", "resource": "billing"}'),
        Example("register a new agent called triage",
                '{"action": "create_agent", "agent": "triage"}'),
        Example("register a new agent called triage again",
                '{"action": "create_agent", "agent": "triage"}'),
    ]
    failures = [
        (
            "remove the developer agent's access to the billing repo",
            '{"action": "revoke_scope", "agent": "developer", "resource": "billing"}',
            '{"action": "revoke_scope", "agent": "billing", "resource": "developer"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    resource_field = [f for f in report.field_failures if f.field_name == "resource"][0]
    assert resource_field.bucket is FailureBucket.FIELD_SWAP


def test_spurious_field_when_model_adds_a_field_absent_from_expected_schema():
    pool = _json_pool()
    # revoke_scope answers never carry "access" in this pool -- a val
    # failure where the model hallucinated one must be SPURIOUS_FIELD, not
    # routed through the normal same-action value pipeline (which would
    # have no `expected` value to compare against at all).
    failures = [
        (
            "remove the search agent's access to the billing repo",
            '{"action": "revoke_scope", "agent": "search", "resource": "billing"}',
            '{"action": "revoke_scope", "agent": "search", "resource": "billing", "access": "write"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    access_field = [f for f in report.field_failures if f.field_name == "access"][0]
    assert access_field.bucket is FailureBucket.SPURIOUS_FIELD


def test_self_referential_bucketing_fixed_for_non_routing_enum_field():
    # Regression test for the bug found validating against real agent_scope
    # data: "access" is enum but NOT a routing field, yet its own value was
    # being folded into the SAME compound bucketing key used to count its
    # own occurrences, making every access-field frequency comparison
    # self-referential (every "read" trivially only ever counted under a
    # "read|..." bucket). Pool: under grant_scope, write occurs 3x, read
    # occurs 1x -- a miss expecting the rare "read" but getting the common
    # "write" should now correctly land in FREQUENCY_BIAS with a real
    # cross-value frequency comparison, not UNCLASSIFIED via a
    # self-referential zero.
    pool = [
        Example("give the planner agent write access to the billing repo for 1h",
                '{"action": "grant_scope", "agent": "planner", "access": "write", "resource": "billing", "ttl": "1h"}'),
        Example("give the search agent write access to the billing repo for 2h",
                '{"action": "grant_scope", "agent": "search", "access": "write", "resource": "billing", "ttl": "2h"}'),
        Example("give the triage agent write access to the billing repo for 3h",
                '{"action": "grant_scope", "agent": "triage", "access": "write", "resource": "billing", "ttl": "3h"}'),
        Example("give the analyst agent read access to the billing repo for 4h",
                '{"action": "grant_scope", "agent": "analyst", "access": "read", "resource": "billing", "ttl": "4h"}'),
        Example("remove the reviewer agent's access to the billing repo",
                '{"action": "revoke_scope", "agent": "reviewer", "resource": "billing"}'),
        Example("remove the coder agent's access to the billing repo",
                '{"action": "revoke_scope", "agent": "coder", "resource": "billing"}'),
    ]
    failures = [
        (
            "give the analyst agent read access to the billing repo for 9h",
            '{"action": "grant_scope", "agent": "analyst", "access": "read", "resource": "billing", "ttl": "9h"}',
            '{"action": "grant_scope", "agent": "analyst", "access": "write", "resource": "billing", "ttl": "9h"}',
        )
    ]
    report = classify_gate_failures("agent_scope", pool, failures)
    access_field = [f for f in report.field_failures if f.field_name == "access"][0]
    assert access_field.bucket is FailureBucket.FREQUENCY_BIAS
    assert access_field.frequency_direction == "higher"
