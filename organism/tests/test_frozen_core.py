import pytest
import torch

from organism.core import sandbox
from organism.core.frozen_core import AmplifyResult, Example, FrozenCore, WeightIntegrityError


def test_all_params_frozen(frozen_core: FrozenCore):
    assert not any(p.requires_grad for p in frozen_core.model.parameters())


def test_weight_hash_stable(frozen_core: FrozenCore):
    h1 = frozen_core._compute_state_dict_hash()
    h2 = frozen_core._compute_state_dict_hash()
    assert h1 == h2 == frozen_core.weight_hash


def test_assert_weights_unchanged_passes_when_untouched(frozen_core: FrozenCore):
    frozen_core.assert_weights_unchanged()  # must not raise


def test_assert_weights_unchanged_detects_mutation(frozen_core: FrozenCore):
    param = next(frozen_core.model.parameters())
    original = param.data.clone()
    try:
        param.data.add_(1.0)
        with pytest.raises(WeightIntegrityError):
            frozen_core.assert_weights_unchanged()
    finally:
        param.data.copy_(original)
    frozen_core.assert_weights_unchanged()  # restored -- must pass again


def test_generate_greedy_is_deterministic(frozen_core: FrozenCore):
    out1 = frozen_core.generate("Say the word 'hello' and nothing else.", temperature=0.0, max_new_tokens=8)
    out2 = frozen_core.generate("Say the word 'hello' and nothing else.", temperature=0.0, max_new_tokens=8)
    assert out1 == out2
    frozen_core.assert_weights_unchanged()  # generation must never mutate weights


_ROT13_CARD = {
    "name": "rot13_cipher",
    "description": "Encodes English text using the ROT13 letter substitution.",
    "example_queries": ["Encode 'hello' in the cipher", "Apply rot13 to 'attack at dawn'"],
    "io_format": "input: plain text instruction; output: encoded string only",
}

_REVERSE_WORD_CARD = {
    "name": "reverse_word",
    "description": "Reverses the letters within each word of the input text.",
    "example_queries": ["Reverse the letters in 'hello world'", "Flip each word in 'banana split'"],
    "io_format": "input: plain text instruction; output: reversed string only",
}


def test_route_to_known_organ_single_card(frozen_core: FrozenCore):
    # Same phrasing as the card-match few-shot example -- a safe bet the model
    # gets right, while still exercising the real generate+parse path end to end.
    decision = frozen_core.route("Encode the word 'banana' with rot13", cards=[_ROT13_CARD])
    assert decision.organ == "rot13_cipher"
    assert decision.ambiguous is False
    frozen_core.assert_weights_unchanged()


def test_route_unknown_for_out_of_scope_query(frozen_core: FrozenCore):
    decision = frozen_core.route("What's the capital of France?", cards=[_ROT13_CARD])
    assert decision.organ is None
    frozen_core.assert_weights_unchanged()


def test_route_empty_cards_is_unknown(frozen_core: FrozenCore):
    decision = frozen_core.route("anything", cards=[])
    assert decision.organ is None


def test_card_match_malformed_output_fails_safe_to_no(frozen_core: FrozenCore, monkeypatch):
    monkeypatch.setattr(frozen_core, "generate", lambda *a, **k: "YES, definitely")
    decision = frozen_core.route("Encode 'banana'", cards=[_ROT13_CARD])
    assert decision.organ is None  # only an exact "YES" counts

    monkeypatch.setattr(frozen_core, "generate", lambda *a, **k: "ORGAN: rot13_cipher")
    decision = frozen_core.route("Encode 'banana'", cards=[_ROT13_CARD])
    assert decision.organ is None


def test_route_multiple_matches_triggers_disambiguation(frozen_core: FrozenCore, monkeypatch):
    monkeypatch.setattr(frozen_core, "_card_matches", lambda q, c: True)
    monkeypatch.setattr(frozen_core, "generate", lambda *a, **k: f"ORGAN: {_REVERSE_WORD_CARD['name']}")
    decision = frozen_core.route("some query", cards=[_ROT13_CARD, _REVERSE_WORD_CARD])
    assert decision.ambiguous is True
    assert set(decision.candidates) == {"rot13_cipher", "reverse_word"}
    assert decision.organ == "reverse_word"


def test_route_ambiguous_falls_back_to_first_candidate_on_malformed_disambiguation(
    frozen_core: FrozenCore, monkeypatch
):
    monkeypatch.setattr(frozen_core, "_card_matches", lambda q, c: True)
    monkeypatch.setattr(frozen_core, "generate", lambda *a, **k: "not a valid line")
    cards = [_ROT13_CARD, _REVERSE_WORD_CARD]
    decision = frozen_core.route("some query", cards=cards)
    assert decision.ambiguous is True
    assert decision.organ == cards[0]["name"]  # falls back to first (highest retrieval sim)


def test_route_menu_still_available_for_phase4_ablation(frozen_core: FrozenCore):
    decision = frozen_core.route_menu("Encode the word 'banana' with rot13", cards=[_ROT13_CARD])
    assert decision.organ == "rot13_cipher"
    frozen_core.assert_weights_unchanged()


def test_verify_returns_bool_and_preserves_weights(frozen_core: FrozenCore):
    result = frozen_core.verify("Encode 'hello' in the cipher", "uryyb", card=_ROT13_CARD)
    assert isinstance(result, bool)
    frozen_core.assert_weights_unchanged()


def test_verify_malformed_output_fails_safe_to_false(frozen_core: FrozenCore, monkeypatch):
    monkeypatch.setattr(frozen_core, "generate", lambda *a, **k: "maybe?")
    assert frozen_core.verify("q", "a", card=_ROT13_CARD) is False

    monkeypatch.setattr(frozen_core, "generate", lambda *a, **k: "yes definitely")
    assert frozen_core.verify("q", "a", card=_ROT13_CARD) is False


_UPPERCASE_SEEDS = [
    Example(query="hello", answer="HELLO"),
    Example(query="world", answer="WORLD"),
    Example(query="test", answer="TEST"),
]


def test_amplify_infers_rule_and_produces_consistent_examples(frozen_core: FrozenCore):
    result = frozen_core.amplify(_UPPERCASE_SEEDS, n_target=3, batch_size=5)

    assert isinstance(result, AmplifyResult)
    assert result.rule  # non-empty -- the core stated something
    assert result.n_survived == len(result.examples)
    assert result.n_survived <= result.n_requested
    assert 0.0 <= result.survival_rate <= 1.0
    assert result.mode in ("code", "direct")
    # "uppercase" is trivially expressible as code, so code mode should win --
    # its validity guarantee is sandboxed re-execution, not self-consistency
    # (ORGANISM-SPEC.md section 4: code mode eliminates self-consistency
    # false negatives entirely by construction).
    if result.mode == "code":
        assert result.code
        fn = sandbox.compile_sandboxed_function(result.code, "transform")
        for ex in result.examples:
            assert sandbox.call_with_timeout(fn, ex.query) == ex.answer
    else:
        # direct mode's invariant: every survivor passed self-consistency
        seed_block = frozen_core._render_seed_block(_UPPERCASE_SEEDS)
        for ex in result.examples:
            assert frozen_core._self_consistency_check(result.rule, seed_block, ex)
    frozen_core.assert_weights_unchanged()


def test_parse_json_pairs_salvages_output_truncated_by_max_new_tokens():
    # Found via Phase 3 debugging: a batch generation with long query/answer
    # text got cut off by max_new_tokens mid-list, before the closing "]" --
    # the naive parse (find "[", find "]", json.loads) returned nothing even
    # though most of the list was valid. Salvage the complete objects instead.
    truncated = (
        '[{"query": "a", "answer": "A"}, {"query": "b", "answer": "B"}, '
        '{"query": "c", "answer": "unfinished tail with no closing brace'
    )
    assert FrozenCore._parse_json_pairs(truncated) == [
        Example(query="a", answer="A"),
        Example(query="b", answer="B"),
    ]


def test_amplify_parse_json_pairs_handles_malformed_output():
    assert FrozenCore._parse_json_pairs("not json at all") == []


# ---------------------------------------------------------------------------
# _build_structural_validator: deterministic, LLM-free self-consistency
# check for mechanical (pure-copy) skills. Pure logic, no model needed --
# see docs/plans/phase4-amplify-grounding-investigation.md for why this
# exists (a serial per-candidate LLM self-consistency check was the dominant
# cost of amplify() at large n_target).
# ---------------------------------------------------------------------------

_CONFIG_FORMAT_SEEDS = [
    Example(query="Build a config block from: flim=wnc zog=ywe quib=wm", answer="<zog=ywe;flim=wnc;quib=wm>"),
    Example(query="Build a config block from: zog=jt quib=ot flim=lsaj", answer="<zog=jt;flim=lsaj;quib=ot>"),
    Example(query="Build a config block from: zog=bsk quib=eugo flim=sdjp", answer="<zog=bsk;flim=sdjp;quib=eugo>"),
]

_DATE_FORMAT_SEEDS = [
    Example(query="Convert 2004-03-10 to the Krishna calendar format", answer="10-03-2004"),
    Example(query="Convert 1996-04-10 to the Krishna calendar format", answer="10-04-1996"),
    Example(query="Convert 1960-01-08 to the Krishna calendar format", answer="08-01-1960"),
]

_SMART_HOME_SEEDS = [
    Example(query="Turn on the lights in the qacw", answer='{"cmd": "LIGHT_ON", "loc": "qacw"}'),
    Example(query="Turn on the lights in the dxhcxca", answer='{"cmd": "LIGHT_ON", "loc": "dxhcxca"}'),
    Example(query="Lock the door in the hutgf", answer='{"cmd": "LOCK_DOOR", "loc": "hutgf"}'),
]


def test_structural_validator_builds_for_config_format_and_validates_correctly():
    validator = FrozenCore._build_structural_validator(_CONFIG_FORMAT_SEEDS)
    assert validator is not None

    good = Example(
        query="Build a config block from: zog=abc flim=def quib=ghi",
        answer="<zog=abc;flim=def;quib=ghi>",
    )
    assert validator(good) is True

    wrong_value = Example(
        query="Build a config block from: zog=abc flim=def quib=ghi",
        answer="<zog=xyz;flim=def;quib=ghi>",  # 'xyz' not in query -- not copied
    )
    assert validator(wrong_value) is False

    wrong_structure = Example(
        query="Build a config block from: zog=abc flim=def quib=ghi",
        answer="{zog:abc,flim:def,quib:ghi}",  # different delimiters entirely
    )
    assert validator(wrong_structure) is False


def test_structural_validator_builds_for_date_format_and_validates_correctly():
    validator = FrozenCore._build_structural_validator(_DATE_FORMAT_SEEDS)
    assert validator is not None

    good = Example(query="Convert 2021-07-29 to the Krishna calendar format", answer="29-07-2021")
    assert validator(good) is True

    bad = Example(query="Convert 2021-07-29 to the Krishna calendar format", answer="29-07-2099")
    assert validator(bad) is False


def test_structural_validator_declines_when_values_are_not_copied():
    # smart_home's "cmd" value (e.g. LIGHT_ON) is inferred from query phrasing
    # ("Turn on the lights"), never a literal substring of the query -- the
    # validator must decline (return None) rather than silently mis-validate,
    # so the caller falls back to the LLM-based self-consistency check.
    validator = FrozenCore._build_structural_validator(_SMART_HOME_SEEDS)
    assert validator is None


def test_structural_validator_declines_with_too_few_seeds():
    assert FrozenCore._build_structural_validator(_CONFIG_FORMAT_SEEDS[:1]) is None


def test_structural_validator_declines_when_answer_shapes_differ():
    mismatched = [
        Example(query="a", answer="short"),
        Example(query="b", answer="a much longer answer with more tokens"),
    ]
    assert FrozenCore._build_structural_validator(mismatched) is None
    assert FrozenCore._parse_json_pairs('[{"query": "a", "answer": "b"}]') == [
        Example(query="a", answer="b")
    ]
    # stray text around the JSON (despite instructions not to) should still parse
    wrapped = 'Sure, here you go:\n```json\n[{"query": "x", "answer": "y"}]\n```'
    assert FrozenCore._parse_json_pairs(wrapped) == [Example(query="x", answer="y")]
    # malformed items are dropped, not crashed on
    assert FrozenCore._parse_json_pairs('[{"query": "a"}, {"answer": "b"}]') == []


def test_consolidate_single_organ_passthrough(frozen_core: FrozenCore):
    assert frozen_core.consolidate("q", {"organ_a": "the answer"}) == "the answer"


# ---------------------------------------------------------------------------
# Declarable field_schema (A2 in docs/plans/agent-scope-demo-validation.md):
# pure-logic tests for the explicit schema path. No model calls, no GPU,
# no `amplify()` (which would load Qwen2.5-1.5B).
# ---------------------------------------------------------------------------

# Minimal 2-seed fixture matching the exact shape of agent_scope's `access`
# regression: one example with access="read" where "read" is also a literal
# substring of the query, and one with access="write" similarly. 2 seeds
# total, no repeats of any single value -- this is intentional, it's the
# pattern that defeats the inference path (which requires every distinct
# value to repeat >=2 times).
_ACCESS_AMBIGUOUS_SEEDS = [
    Example(
        query="give the search agent read access to the billing repo",
        answer='{"access": "read"}',
    ),
    Example(
        query="let the planner write to the secrets repo",
        answer='{"access": "write"}',
    ),
]


def test_without_field_schema_access_misclassified_as_copy_accepts_invalid_value():
    """Regression test for the A2 bug: without a declared schema, the
    inference path's repeat-statistic check fails (each of `read`/`write`
    appears only once across the 2 seeds), and the per-JSON-key
    classification then mislabels `access` as a `copy` field. A candidate
    whose answer has access="revoke" -- an out-of-set value that just
    happens to be a substring of the query -- is therefore wrongly ACCEPTED.

    Documenting today's gap: this asserts the buggy behavior is exactly what
    the inference path produces, so the fix (the next test) proves the
    declaration overrides it. If this test ever starts failing, that's
    evidence the inference path changed its mind (e.g. someone made the
    2-occurrence gate stricter), not evidence the bug got fixed."""
    inferred = FrozenCore._detect_json_field_kinds(_ACCESS_AMBIGUOUS_SEEDS)
    assert inferred is not None
    assert inferred["access"]["kind"] == "copy"  # the misclassification

    # No field_schema -> validator built from the inferred (buggy) kind
    validator = FrozenCore._build_json_field_validator(_ACCESS_AMBIGUOUS_SEEDS)
    assert validator is not None

    # The candidate's query contains "revoke" as a substring, and the
    # answer's access="revoke" is therefore a "copy" per the inferred
    # classification. This is the exact bug the declaration fixes.
    bad = Example(
        query="please revoke access now",
        answer='{"access": "revoke"}',
    )
    assert validator(bad) is True  # confirms the bug: accepted despite being out-of-set


def test_with_declared_field_schema_access_enum_rejects_invalid_value():
    """The fix: declaring `access` as a closed 2-value enum via the
    `field_kinds` parameter the validator accepts (which is exactly what
    `amplify(..., field_schema=...)` builds and forwards via the new
    `field_schema` plumbing). Now the same bad candidate is REJECTED, and
    in-set values are still accepted."""
    declared_kinds = FrozenCore._normalize_field_schema(
        {"access": {"kind": "enum", "values": {"read", "write"}}}
    )
    validator = FrozenCore._build_json_field_validator(
        _ACCESS_AMBIGUOUS_SEEDS, field_kinds=declared_kinds
    )
    assert validator is not None

    bad = Example(
        query="please revoke access now",
        answer='{"access": "revoke"}',
    )
    assert validator(bad) is False  # out-of-set -> rejected

    # In-set values still pass.
    good_read = Example(
        query="give the search agent read access to billing",
        answer='{"access": "read"}',
    )
    assert validator(good_read) is True

    good_write = Example(
        query="let the planner write to secrets",
        answer='{"access": "write"}',
    )
    assert validator(good_write) is True


def test_normalize_field_schema_accepts_lists_tuples_sets_and_rejects_bad_shape():
    """`_normalize_field_schema` is the single entry point for declared
    `field_schema` values -- so it must accept any iterable (list, tuple,
    set, generator) for enum `values` and store them as a set internally,
    AND must reject malformed input with a clear ValueError rather than
    silently passing garbage downstream."""
    # Lists/tuples/sets all accepted, all normalized to a set.
    norm_list = FrozenCore._normalize_field_schema(
        {"a": {"kind": "enum", "values": ["x", "y", "z"]}}
    )
    assert norm_list["a"]["values"] == {"x", "y", "z"}
    norm_tuple = FrozenCore._normalize_field_schema(
        {"a": {"kind": "enum", "values": ("x", "y")}}
    )
    assert norm_tuple["a"]["values"] == {"x", "y"}
    norm_set = FrozenCore._normalize_field_schema(
        {"a": {"kind": "enum", "values": {"x", "y"}}}
    )
    assert norm_set["a"]["values"] == {"x", "y"}

    # Copy fields pass through unchanged.
    norm_copy = FrozenCore._normalize_field_schema({"a": {"kind": "copy"}})
    assert norm_copy == {"a": {"kind": "copy"}}

    # Bad shape -> ValueError (fail fast, not silent garbage).
    with pytest.raises(ValueError):
        FrozenCore._normalize_field_schema({"a": {"kind": "enum"}})  # no values
    with pytest.raises(ValueError):
        FrozenCore._normalize_field_schema({"a": {"kind": "enum", "values": []}})  # empty
    with pytest.raises(ValueError):
        FrozenCore._normalize_field_schema({"a": {"kind": "wat"}})  # unknown kind
    with pytest.raises(ValueError):
        FrozenCore._normalize_field_schema({"a": "not a dict"})  # bad info


def test_build_structural_validator_field_kinds_none_falls_back_to_inference():
    """Behavior-preserving default: when `_build_structural_validator` is
    called with `field_kinds=None` (e.g. from `amplify()` without a
    `field_schema=...` argument), it must defer to inference for the
    JSON-field strategy exactly as before -- the same seeds that yielded a
    `copy` misclassification for `access` today still do. This is the
    narrower unit test of the wiring, not a full `amplify()` call."""
    validator = FrozenCore._build_structural_validator(
        _ACCESS_AMBIGUOUS_SEEDS, field_kinds=None
    )
    assert validator is not None
    bad = Example(
        query="please revoke access now",
        answer='{"access": "revoke"}',
    )
    assert validator(bad) is True  # inference still mis-labels as copy -> still buggy


def test_declared_copy_field_requires_verbatim_substring():
    """A declared `copy` field (e.g. `agent` in agent_scope's schema) must
    enforce the same verbatim-substring check the inferred one does -- the
    JSON-field validator does NOT silently widen declared `copy` to
    "any value past JSON parse" just because the caller names it. Non-
    substring values are rejected; substring values are accepted."""
    declared_kinds = FrozenCore._normalize_field_schema(
        {"name": {"kind": "copy"}}
    )
    validator = FrozenCore._build_json_field_validator(
        _ACCESS_AMBIGUOUS_SEEDS, field_kinds=declared_kinds
    )
    assert validator is not None

    # Substring -> accepted.
    assert validator(Example(query="find alice", answer='{"name": "alice"}')) is True
    # Not a substring -> rejected (the candidate's query doesn't contain "bob").
    assert validator(Example(query="find alice", answer='{"name": "bob"}')) is False


def test_declared_field_schema_skips_inference_for_covered_keys():
    """When `_build_json_field_validator` receives an explicit `field_kinds`,
    it must NOT consult `_detect_json_field_kinds` for any key covered by
    the declaration -- that's the whole point of the declaration (per A2:
    "declared beats inferred"). Verified by passing a schema that explicitly
    labels `access` as `enum {read, write}` while the seeds would have
    inferred it as `copy`: the validator must reject `access="revoke"`."""
    # Build the seeds so that `access` would be inferred as `copy` (the
    # A2-breaking pattern: each value only appears once).
    seeds = [
        Example(query="open the read pipe now", answer='{"access": "read"}'),
        Example(query="open the write pipe now", answer='{"access": "write"}'),
    ]
    # Sanity: inference would call it copy.
    inferred = FrozenCore._detect_json_field_kinds(seeds)
    assert inferred is not None
    assert inferred["access"]["kind"] == "copy"

    # With a declaration, that inference is bypassed entirely.
    declared = FrozenCore._normalize_field_schema(
        {"access": {"kind": "enum", "values": {"read", "write"}}}
    )
    validator = FrozenCore._build_json_field_validator(seeds, field_kinds=declared)
    assert validator is not None
    bad = Example(query="please revoke access now", answer='{"access": "revoke"}')
    assert validator(bad) is False  # declaration won, not inference


def test_unrecognized_key_in_declared_schema_rejects_candidate():
    """If a candidate's answer contains a key NOT in the declared
    `field_kinds` (whether declared or inferred), the validator must reject
    it -- same "unrecognized key -> unverifiable -> reject" rule the
    inference path applies. Verifies the declared schema plugs into the
    existing strict-against-unknown-field contract."""
    declared = FrozenCore._normalize_field_schema(
        {"access": {"kind": "enum", "values": {"read", "write"}}}
    )
    validator = FrozenCore._build_json_field_validator(
        _ACCESS_AMBIGUOUS_SEEDS, field_kinds=declared
    )
    assert validator is not None
    # `totally_new_field` is not in the declared schema -> reject.
    assert validator(
        Example(query="hi", answer='{"access": "read", "totally_new_field": "x"}')
    ) is False
    # Same, but the unrecognized field's value is itself a substring:
    # still rejected -- "substring" is not the bar; "in declared schema" is.
    assert validator(
        Example(query="hi", answer='{"access": "read", "hi": "hi"}')
    ) is False


# ------------------------------------------------------------------
# _classify_empty_batch_reason / skip-not-abort on empty batches
#
# Regression coverage for a real production bug: an escalated re-amplify
# (n_target=1500) stopped after only 61 generated candidates because the
# 4th generation batch came back unparseable and the old `if not batch:
# break` abandoned the ENTIRE remaining budget on one bad batch. See
# docs/plans/agent-scope-demo-validation.md.
# ------------------------------------------------------------------

def test_classify_empty_batch_reason_no_array_found():
    # The model produced no JSON array at all (prose, refusal, etc.).
    assert FrozenCore._classify_empty_batch_reason("Sorry, I can't do that.") == "no_array_found"


def test_classify_empty_batch_reason_truncated_unrecoverable():
    # Cut off mid-first-object -- no complete "},"  to salvage from either.
    raw = '[{"query": "abc", "answer": "d'
    assert FrozenCore._classify_empty_batch_reason(raw) == "truncated_unrecoverable"


def test_classify_empty_batch_reason_valid_json_no_usable_pairs():
    # Parses fine (fully, no truncation) but isn't a list of usable
    # {query, answer} objects -- a content/schema problem, not truncation.
    assert (
        FrozenCore._classify_empty_batch_reason("[]") == "valid_json_no_usable_pairs"
    )
    assert (
        FrozenCore._classify_empty_batch_reason('[{"foo": "bar"}]')
        == "valid_json_no_usable_pairs"
    )


def test_classify_empty_batch_reason_salvaged_but_no_usable_pairs():
    # Truncated mid-list, but the salvageable prefix parses to objects with
    # no valid query/answer strings -- still a content problem, not
    # truncation, since the salvage recovery itself succeeded.
    raw = '[{"foo": "bar"}, {"foo": "baz"}, {"query": "cu'
    assert (
        FrozenCore._classify_empty_batch_reason(raw) == "valid_json_no_usable_pairs"
    )


def _bare_frozen_core() -> FrozenCore:
    """A FrozenCore instance with __init__ (real model load) skipped --
    only for exercising pure control-flow logic (_amplify_direct_mode /
    _amplify_code_mode's batch loop) via a monkeypatched _generate_batch,
    never anything that touches self.model/self.tokenizer."""
    return object.__new__(FrozenCore)


def test_amplify_direct_mode_skips_single_empty_batch_not_fatal():
    core = _bare_frozen_core()
    calls = {"n": 0}

    def fake_generate_batch(rule, seed_block, batch_size, tokens_per_pair, closed_field_hints=None):
        calls["n"] += 1
        if calls["n"] == 2:
            return [], "not json at all"  # one transient bad batch
        return [Example(query=f"q{calls['n']}", answer="a")], "irrelevant"

    core._generate_batch = fake_generate_batch
    result = core._amplify_direct_mode(
        rule="r", seed_block="sb", n_target=3, batch_size=1, tokens_per_pair=10,
        max_overgeneration_factor=10.0, seen_queries=set(), synthesis_attempts=0,
        last_code=None, structural_validator=lambda ex: True,
    )

    # Despite one empty batch in the middle, generation continued and
    # reached n_target -- the old behavior would have aborted at batch 2
    # with only 1 survivor.
    assert len(result.examples) == 3
    assert len(result.batch_failures) == 1
    assert result.batch_failures[0]["reason"] == "no_array_found"
    assert result.batch_failures[0]["consecutive_count"] == 1


def test_amplify_direct_mode_gives_up_after_max_consecutive_empty_batches():
    core = _bare_frozen_core()

    def always_empty(rule, seed_block, batch_size, tokens_per_pair, closed_field_hints=None):
        return [], "[]"  # valid_json_no_usable_pairs, every single time

    core._generate_batch = always_empty
    result = core._amplify_direct_mode(
        rule="r", seed_block="sb", n_target=100, batch_size=1, tokens_per_pair=10,
        max_overgeneration_factor=10.0, seen_queries=set(), synthesis_attempts=0,
        last_code=None, structural_validator=lambda ex: True,
        max_consecutive_empty_batches=3,
    )

    # A PERSISTENT failure still terminates the loop -- doesn't spin forever
    # just because skip-not-abort no longer treats one bad batch as fatal.
    assert result.examples == []
    assert len(result.batch_failures) == 3
    assert [f["consecutive_count"] for f in result.batch_failures] == [1, 2, 3]


def test_amplify_code_mode_skips_single_empty_batch_not_fatal():
    core = _bare_frozen_core()
    calls = {"n": 0}

    def fake_generate_batch(rule, seed_block, batch_size, tokens_per_pair, closed_field_hints=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return [], "garbled"
        return [Example(query=f"q{calls['n']}", answer="ignored")], "irrelevant"

    core._generate_batch = fake_generate_batch
    result = core._amplify_code_mode(
        rule="r", seed_block="sb", fn=lambda q: q.upper(), code="def transform(q): return q.upper()",
        attempts=1, n_target=2, batch_size=1, tokens_per_pair=10,
        max_overgeneration_factor=10.0, seen_queries=set(),
    )

    assert len(result.examples) == 2
    assert result.examples[0].answer == "Q2"  # computed via fn, not the discarded batch answer
    assert len(result.batch_failures) == 1


# ------------------------------------------------------------------
# _json_value_is_copied: empty-string edge case
#
# Regression coverage for a real production bug: `"" in <any string>` is
# always True in Python, so a candidate whose answer has an empty-string
# value for a `copy`-kind JSON field was silently accepted as "verbatim
# substring of the query" against any query text. The agent_scope skill's
# last acquisition run produced 15 such pool examples (out of 1339) for
# `ttl` / `agent` / `resource`; this is the minimal guard so it can never
# happen again at the validator.
# ------------------------------------------------------------------

def test_json_value_is_copied_rejects_empty_value_against_any_query():
    """Direct unit test of the fix: an empty `value` must NEVER be
    considered "copied" from `query`, regardless of `query`'s content."""
    # The bug: previously this returned True for every call.
    assert FrozenCore._json_value_is_copied("", "any query text at all") is False
    assert FrozenCore._json_value_is_copied("", "") is False  # even against empty query
    assert FrozenCore._json_value_is_copied("", "x") is False


def test_json_value_is_copied_still_accepts_legitimate_substring():
    """Happy-path guard: non-empty values that are real substrings still
    pass (no regression on the existing behavior)."""
    assert FrozenCore._json_value_is_copied("alice", "find alice in the system") is True
    assert FrozenCore._json_value_is_copied("billing-repo", "use the billing-repo") is True
    # And a non-substring is still rejected.
    assert FrozenCore._json_value_is_copied("bob", "find alice in the system") is False


def test_build_json_field_validator_rejects_empty_value_for_declared_copy_field():
    """End-to-end guard through `_build_json_field_validator`: declare
    `agent` as a `copy` field (mirroring agent_scope's schema), feed a
    candidate whose answer has `agent=""`, and assert it's rejected
    regardless of the query text."""
    declared_kinds = FrozenCore._normalize_field_schema(
        {"action": {"kind": "copy"}, "agent": {"kind": "copy"}}
    )
    validator = FrozenCore._build_json_field_validator(
        _ACCESS_AMBIGUOUS_SEEDS, field_kinds=declared_kinds
    )
    assert validator is not None

    # Empty-string `agent` against a totally unrelated query -- previously
    # accepted because `"" in "..."` is always True; now must be rejected.
    bad = Example(
        query="please do the thing",
        answer='{"action": "do_the_thing", "agent": ""}',
    )
    assert validator(bad) is False

    # And against a query that literally contains the empty string as a
    # substring (trivially: every string does), still rejected.
    bad2 = Example(
        query="anything at all",
        answer='{"action": "anything", "agent": ""}',
    )
    assert validator(bad2) is False


def test_build_json_field_validator_empty_value_inference_path_also_rejected():
    """Same rejection must hold when `field_kinds=None` and the validator
    falls back to `_detect_json_field_kinds` (the inference path) -- the
    bare `_json_value_is_copied` fix has to flow through there too."""
    # Use a 3-seed fixture where the single observed value per key appears
    # 3 times -- enough for inference to label it `copy`.
    seeds = [
        Example(query="stage the build on worker alpha", answer='{"agent": "alpha"}'),
        Example(query="stage the build on worker beta", answer='{"agent": "beta"}'),
        Example(query="stage the build on worker gamma", answer='{"agent": "gamma"}'),
    ]
    validator = FrozenCore._build_json_field_validator(seeds)  # no field_kinds -> inference
    assert validator is not None
    # Sanity: inference indeed labeled `agent` as `copy`.
    inferred = FrozenCore._detect_json_field_kinds(seeds)
    assert inferred is not None and inferred["agent"]["kind"] == "copy"

    # Empty-string `agent` against any query -- must be rejected.
    bad = Example(query="anything", answer='{"agent": ""}')
    assert validator(bad) is False

    # And a legitimate (non-empty, substring) value still passes.
    good = Example(query="stage the build on worker alpha", answer='{"agent": "alpha"}')
    assert validator(good) is True


# ------------------------------------------------------------------
# Existing happy-path coverage for `_build_json_field_validator` with a
# declared `copy` field is in
# `test_declared_copy_field_requires_verbatim_substring` above -- it
# already asserts that a non-empty substring value passes (via the
# `agent`/`name` field on `_ACCESS_AMBIGUOUS_SEEDS`). No new happy-path
# test needed; the full suite run after the fix verifies no regression.
# ------------------------------------------------------------------
