"""Deterministic classification of organ gate-failure fields into mechanism
buckets. CORE-DECISION(v2) per ORGANISM-SPEC.md section 10: this constrained,
priority-ordered classification stands in for a future core judgment call --
today it is plain Python over concrete evidence (the pool + the failing
(query, expected, got) triples), never a model call, so it is cheap and
reproducible enough to run automatically on every gate failure.

Generalizes scripts/agent_scope_failure_audit.py's two-classifier pattern
(coarse failure type, then a separate unseen-entity mechanism audit) into one
seven-bucket classification applied per INCORRECT FIELD rather than per
whole example, and made generic for any registered skill's pool/answer shape
-- JSON-object answers (agent_scope's flat {"action": ..., "agent": ..., ...})
or flat single-value answers (rot13_cipher, date_format) -- rather than
hardcoded to agent_scope's schema. Do not add agent_scope-specific branches
here; agent_scope is this module's first validation case, not its target.

Three checks run BEFORE the priority-ordered same-action mechanism buckets
below, in this order, each structurally distinct from "is this value normal
or rare under this action" reasoning:

- ACTION_MISMATCH -- this field IS (part of) what defines the action/
  category bucketing key itself (a "routing field", see `_routing_fields`),
  so a same-action comparison for it is self-referential and meaningless.
- SPURIOUS_FIELD -- this field is entirely ABSENT from the expected answer
  for this example (it isn't part of that action's schema at all), but the
  model produced a value for it anyway -- a schema-boundary failure, not a
  wrong-value failure.
- FIELD_SWAP -- the model's output for this field exactly equals the
  EXPECTED value of a DIFFERENT field in the same example. The model
  extracted the right token but wrote it under the wrong key -- a
  positional/mapping failure, not a value-copy or frequency failure.

Priority order per remaining mismatch (first match wins -- see
classify_field_failure):

1. CONTAMINATION -- this field is normally copied verbatim from the query
   (per pool-wide evidence), but THIS failing example's own expected value
   isn't a literal substring of THIS example's own query. That means the
   ground truth itself is bad -- a training-data bug, not a model failure.
   Reuses FrozenCore._json_value_is_copied's exact semantics
   (frozen_core.py:641), the same check that caught a real 32%
   normalization-rescued contamination incident earlier in this project.
   Kept as a permanent, cheap check even though the most recent full-pool
   sweep came back clean.
2. CROSS_ACTION_GAP -- an exposure gap (the organ never saw a value paired
   with an action), not a capacity problem. Direction-agnostic, like
   mechanism 4: fires whether the gap is on the expected side (the correct
   value appears elsewhere in the pool under this field, but never under
   this example's own action) or the got side (the model's output IS a
   real pool value for this field, just never seen under this example's own
   action -- mechanically the same phenomenon, just the mirror direction).
   The result carries `gap_direction` ("expected_side" / "got_side").
3. OUT_OF_POOL_GARBLE -- the model's output value for this field doesn't
   match ANY pool value for this field, under ANY action. The organ
   invented something with no training precedent anywhere -- the capacity
   signature.
4. FREQUENCY_BIAS -- the model's output IS a real pool value for this field
   under this example's own action -- direction-agnostic: fires whether the
   organ picked a MORE common, LESS common, or EQUALLY common (tied) value
   than the correct one, since all three mean "confused two real in-action
   values", just with different implications for whether reweighting would
   plausibly help. The result carries `frequency_direction` ("higher" /
   "lower" / "tied") so a future remediation policy can distinguish them
   without this module deciding that policy itself.
5. UNCLASSIFIED -- none of the above matched; logged for manual review,
   never silently dropped.

Self-reference audit (the same bug class as ACTION_MISMATCH's motivation,
checked systematically rather than patched once): mechanisms 2 and 4 above
compare a field's occurrence count "under this example's own action" --
where "action" is the compound of every enum-kind field's value
(`_action_of`). If a field being classified is ITSELF one of the fields
folded into that compound key, its own value trivially determines part of
the bucket it gets counted under, making the comparison self-referential no
matter how the priority order is arranged. Fixed generically via
`_action_of_excluding`: every field's occurrence counts (in
`_build_value_index`) and every field's own bucketing key (in
`classify_gate_failures`) are computed with THAT field's own key excluded
from the enum-field compound -- not just for whichever field happened to be
audited first. A routing field never reaches this code path at all (it's
diverted to ACTION_MISMATCH above), so this exclusion only changes behavior
for non-routing enum fields (agent_scope: "access") and is a no-op for
copy-kind fields (excluding a key that was never in `enum_fields` changes
nothing).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union

from organism.core.frozen_core import Example, FrozenCore

# Sentinel bucketing key for skills whose pool has no enum/"action"-like
# field at all (e.g. a plain string-answer skill such as rot13_cipher) --
# there is only one implicit action, so CROSS_ACTION_GAP can never fire for
# them (there is no OTHER action a value could be missing from).
_NO_ACTION = "__no_action__"


class FailureBucket(Enum):
    CONTAMINATION = "contamination"
    ACTION_MISMATCH = "action_mismatch"
    SPURIOUS_FIELD = "spurious_field"
    FIELD_SWAP = "field_swap"
    CROSS_ACTION_GAP = "cross_action_gap"
    OUT_OF_POOL_GARBLE = "out_of_pool_garble"
    FREQUENCY_BIAS = "frequency_bias"
    UNCLASSIFIED = "unclassified"


@dataclass
class FieldFailure:
    query: str
    field_name: str
    action: Optional[str]  # None for skills with no enum/action-like field
    expected: str
    got: str
    bucket: FailureBucket
    detail: dict = field(default_factory=dict)
    # Only set (non-None) when bucket is FREQUENCY_BIAS: "higher" (got is
    # MORE common than expected under this action), "lower" (got is LESS
    # common), or "tied" (equally common). See module docstring's mechanism
    # 4 for why direction is tracked but not yet acted on.
    frequency_direction: Optional[str] = None
    # Only set (non-None) when bucket is CROSS_ACTION_GAP: "expected_side"
    # (the expected value is missing under this action) or "got_side" (the
    # model's output value is real elsewhere but missing under this action)
    # -- mechanically the same phenomenon from opposite sides.
    gap_direction: Optional[str] = None


@dataclass
class ClassifierReport:
    skill_name: str
    n_failure_examples: int
    n_field_failures: int
    bucket_counts: dict  # FailureBucket -> int
    bucket_fractions: dict  # FailureBucket -> float
    field_failures: list[FieldFailure]

    @property
    def contamination_detected(self) -> bool:
        return self.bucket_counts.get(FailureBucket.CONTAMINATION, 0) > 0

    def to_summary_dict(self) -> dict:
        """JSON-friendly bucket breakdown only (no per-field detail) -- what
        the orchestrator persists alongside the existing gate report."""
        return {
            "skill_name": self.skill_name,
            "n_failure_examples": self.n_failure_examples,
            "n_field_failures": self.n_field_failures,
            "bucket_counts": {b.value: c for b, c in self.bucket_counts.items()},
            "bucket_fractions": {b.value: r for b, r in self.bucket_fractions.items()},
        }


PoolExample = Union[Example, dict]


def _pool_to_dicts(pool: list[PoolExample]) -> list[dict]:
    return [{"query": e.query, "answer": e.answer} if isinstance(e, Example) else e for e in pool]


def _try_parse_json_obj(s: str) -> Optional[dict]:
    try:
        parsed = json.loads(s)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _action_of(answer_dict: Optional[dict], enum_fields: set[str]) -> str:
    """The categorical bucketing key for one example's answer: the value(s)
    of whichever declared enum-kind field(s) it contains (agent_scope:
    "action"). Falls back to _NO_ACTION when there's no enum field or the
    answer isn't a JSON object at all (flat single-value skills)."""
    if not answer_dict or not enum_fields:
        return _NO_ACTION
    parts = [str(answer_dict[k]) for k in sorted(enum_fields) if k in answer_dict]
    return "|".join(parts) if parts else _NO_ACTION


# Majority (not unanimous) bar for classifying a field as "copy" -- see
# _pool_field_kinds's docstring for why this must not be all-or-nothing.
_COPY_MAJORITY_THRESHOLD = 0.8


def _pool_field_kinds(pool: list[dict]) -> dict[str, dict]:
    """Pool-wide per-key copy/enum classification, INDEPENDENT per key --
    deliberately NOT FrozenCore._detect_json_field_kinds, which declines the
    WHOLE schema the instant ANY single key is ambiguous. That all-or-nothing
    behavior is correct for that function's original job (gating whether
    generated training data is trustworthy enough to keep as a training
    validator), but wrong here: this classifier's first job is to DETECT
    per-field contamination, so a handful of contaminated examples for one
    field must not blind it to every OTHER field's classification too --
    including the very enum/"action" field CROSS_ACTION_GAP depends on to
    group by. Still reuses FrozenCore._json_value_is_copied verbatim for the
    actual per-value substring check (frozen_core.py:641) -- only the
    all-or-nothing aggregation is replaced, not the semantics of "copied".

    ENUM is checked FIRST, copy second -- the reverse of
    FrozenCore._detect_json_field_kinds's order. Reason, found by running
    this against the real agent_scope pool: a genuinely closed enum field
    can have values that ALSO happen to be literal query substrings most of
    the time (e.g. agent_scope's `access` is declared enum={read,write} in
    AGENT_SCOPE_FIELD_SCHEMA, but queries routinely say "read access" /
    "write access" verbatim) -- copy-first would (and initially did)
    misclassify it as "copy", which then made every semantically-valid but
    non-copied access value look like CONTAMINATION. A true closed
    low-cardinality field (few distinct values, EVERY one repeating often)
    is a much stronger, harder-to-fake signal than incidental copy-majority,
    so it must win the tie. A true copy field (agent/resource names) is
    typically high-cardinality with many one-off values pool-wide, so it
    fails the strict "every distinct value repeats >=2" enum bar and falls
    through to the copy-majority check below, unaffected by this reordering.

    "enum" if every distinct observed value repeats at least twice (the same
    closed-vocabulary-coverage bar FrozenCore._detect_json_field_kinds
    uses). Else "copy" if at least _COPY_MAJORITY_THRESHOLD of observed
    values are a literal substring of their own query -- majority, not
    unanimous, so a handful of contaminated examples don't erase themselves
    from view by flipping the whole field to unclassifiable. Otherwise the
    key's kind is None -- unclassifiable, but only for that one key, not the
    whole pool."""
    occurrences: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for ex in pool:
        d = _try_parse_json_obj(ex["answer"])
        if d is None:
            continue
        for key, value in d.items():
            if isinstance(value, str) and value:
                occurrences[key].append((value, ex["query"]))

    field_kinds: dict[str, dict] = {}
    for key, obs in occurrences.items():
        value_counts: dict[str, int] = {}
        for value, _query in obs:
            value_counts[value] = value_counts.get(value, 0) + 1
        if len(value_counts) >= 2 and all(c >= 2 for c in value_counts.values()):
            field_kinds[key] = {"kind": "enum", "values": set(value_counts)}
            continue

        n_copied = sum(1 for value, query in obs if FrozenCore._json_value_is_copied(value, query))
        if obs and n_copied / len(obs) >= _COPY_MAJORITY_THRESHOLD:
            field_kinds[key] = {"kind": "copy"}
    return field_kinds


def _routing_fields(pool: list[dict], enum_fields: set[str]) -> set[str]:
    """Which of `enum_fields` are "routing" fields -- their value changes
    the MODAL set of other keys present in the answer (agent_scope:
    "action" -- grant_scope/revoke_scope/create_agent/rotate_key/set_ttl
    each have a different typical key-set) as opposed to an enum field
    that's simply a property within an otherwise-fixed key-set
    (agent_scope: "access" -- read and write both co-occur with the same
    modal key-set, so it's a value field, not a routing field).

    Generic and pool-only: does not hardcode a field named "action". Method:
    for each enum field, group the pool by its value and take the MODAL
    (most common) key-set observed for each value -- modal, not "every
    occurrence identical", because real amplified pools have noise (e.g. a
    handful of revoke_scope answers that spuriously carry an access key).
    If 2 or more of the field's values have a different modal key-set from
    each other, it's a routing field. Verified against the real agent_scope
    pool (docs/analysis/): "action" qualifies (5 distinct modal key-sets
    across its 5 values), "access" does not (read and write share the same
    modal key-set, {action, access, agent, resource})."""
    per_value_keysets: dict[str, dict[str, Counter]] = {f: defaultdict(Counter) for f in enum_fields}
    for ex in pool:
        d = _try_parse_json_obj(ex["answer"])
        if d is None:
            continue
        key_set = frozenset(d.keys())
        for f in enum_fields:
            if f in d and isinstance(d[f], str):
                per_value_keysets[f][d[f]][key_set] += 1

    routing: set[str] = set()
    for f, by_value in per_value_keysets.items():
        modal_keysets = {value: counter.most_common(1)[0][0] for value, counter in by_value.items() if counter}
        if len(set(modal_keysets.values())) >= 2:
            routing.add(f)
    return routing


def _action_of_excluding(answer_dict: Optional[dict], enum_fields: set[str], exclude_field: str) -> str:
    """Same as `_action_of`, but with `exclude_field` removed from the
    compound bucketing key first -- see the module docstring's "Self-
    reference audit" section. A no-op (identical to `_action_of`) whenever
    `exclude_field` isn't itself an enum field (e.g. any copy-kind field),
    since it was never part of the compound key to begin with."""
    return _action_of(answer_dict, enum_fields - {exclude_field})


def _build_value_index(pool: list[dict], enum_fields: set[str]) -> dict[str, dict[str, Counter]]:
    """field -> value -> action -> count, across the whole pool. Powers
    CROSS_ACTION_GAP, OUT_OF_POOL_GARBLE, and FREQUENCY_BIAS.

    Each field `k` is bucketed by `_action_of_excluding(d, enum_fields, k)`,
    NOT a single shared `_action_of(d, enum_fields)` -- otherwise a field
    that is itself part of `enum_fields` would have its own value baked into
    the very bucket its occurrences get counted under, self-referentially
    inflating/fragmenting its own frequency comparisons. See the module
    docstring's "Self-reference audit" section."""
    index: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for ex in pool:
        d = _try_parse_json_obj(ex["answer"])
        if d is not None:
            for k, v in d.items():
                if not isinstance(v, str) or not v:
                    continue
                bucket = _action_of_excluding(d, enum_fields, k)
                index[k][v][bucket] += 1
        else:
            v = ex["answer"]
            if v:
                index["value"][v][_NO_ACTION] += 1
    return index


def _decompose_fields(expected: str, got: str) -> list[tuple[str, str, str]]:
    """Split an (expected, got) answer pair into per-field (name, expected,
    got) triples for every field that differs. JSON-object answers decompose
    by key (union of both sides' keys, so a field present on only one side
    still shows up); anything else (plain-string answers, or either side
    failing to parse as JSON) is a single field named "value"."""
    exp_d, got_d = _try_parse_json_obj(expected), _try_parse_json_obj(got)
    if exp_d is not None and got_d is not None:
        names = sorted(set(exp_d) | set(got_d))
        return [
            (k, str(exp_d.get(k, "")), str(got_d.get(k, "")))
            for k in names
            if exp_d.get(k) != got_d.get(k)
        ]
    if expected != got:
        return [("value", expected, got)]
    return []


def classify_field_failure(
    query: str,
    field_name: str,
    action: str,
    expected: str,
    got: str,
    field_kind: Optional[str],
    value_index: dict[str, dict[str, Counter]],
) -> tuple[FailureBucket, dict]:
    """Classify one incorrect field, in the fixed priority order documented
    at module level (mechanisms 1-4 only -- ACTION_MISMATCH/SPURIOUS_FIELD/
    FIELD_SWAP are decided by the caller, classify_gate_failures, before
    this function is even reached). `field_kind` is "copy", "enum", or None
    (undeclared/unclassifiable, e.g. flat single-value skills -- the
    contamination check simply never applies there, per decline-on-doubt).

    Returns (bucket, detail). `detail` carries "frequency_direction"
    ("higher"/"lower"/"tied") when bucket is FREQUENCY_BIAS, or
    "gap_direction" ("expected_side"/"got_side") when bucket is
    CROSS_ACTION_GAP -- see module docstring for what each direction means.
    """
    if field_kind == "copy" and not FrozenCore._json_value_is_copied(expected, query):
        return FailureBucket.CONTAMINATION, {
            "reason": "expected value is not a substring of its own training query",
        }

    occurrences_by_action = dict(value_index.get(field_name, {}).get(expected, {}))
    total_expected = sum(occurrences_by_action.values())
    seen_expected_under_action = occurrences_by_action.get(action, 0)

    if total_expected > 0 and seen_expected_under_action == 0 and action != _NO_ACTION:
        return FailureBucket.CROSS_ACTION_GAP, {
            "expected_occurrences_by_action": occurrences_by_action,
            "gap_direction": "expected_side",
        }

    got_occurrences_by_action = dict(value_index.get(field_name, {}).get(got, {}))
    total_got = sum(got_occurrences_by_action.values())
    if total_got == 0:
        return FailureBucket.OUT_OF_POOL_GARBLE, {
            "expected_occurrences_by_action": occurrences_by_action,
        }

    # The mirror of the expected-side check above: `got` IS a real pool
    # value for this field, just never seen under THIS example's own
    # action -- an exposure gap from the got side rather than the expected
    # side, but mechanically the same phenomenon (a value that's real
    # elsewhere but absent right here), so it folds into the same bucket
    # with a `gap_direction` distinguishing the two.
    got_freq_under_action = got_occurrences_by_action.get(action, 0)
    if got_freq_under_action == 0 and action != _NO_ACTION:
        return FailureBucket.CROSS_ACTION_GAP, {
            "expected_occurrences_by_action": occurrences_by_action,
            "got_occurrences_by_action": got_occurrences_by_action,
            "gap_direction": "got_side",
        }

    # Direction-agnostic: got just needs to be a real pool value seen under
    # THIS example's own action -- higher, lower, or tied frequency vs
    # expected are all "confused two real in-action values", just with
    # different implications for whether reweighting would plausibly help
    # (module docstring, mechanism 4). The direction is reported, not acted
    # on here.
    if got_freq_under_action > 0:
        if got_freq_under_action > seen_expected_under_action:
            direction = "higher"
        elif got_freq_under_action < seen_expected_under_action:
            direction = "lower"
        else:
            direction = "tied"
        return FailureBucket.FREQUENCY_BIAS, {
            "got_frequency": got_freq_under_action,
            "expected_frequency": seen_expected_under_action,
            "frequency_direction": direction,
        }

    return FailureBucket.UNCLASSIFIED, {
        "expected_occurrences_by_action": occurrences_by_action,
        "got_occurrences_by_action": got_occurrences_by_action,
    }


def classify_gate_failures(
    skill_name: str,
    pool: list[PoolExample],
    failures: list[tuple[str, str, str]],
) -> ClassifierReport:
    """Entry point: classify every incorrect field across `failures`
    ((query, expected, got) triples -- e.g. GateResult.failed_seed_examples,
    or a caller-assembled val-failure set, see collect_val_failures below)
    against `pool` (the accumulated training pool this run so far, as a list
    of Example or {"query":..., "answer":...} dicts).

    Meant to run automatically after every gate failure -- deterministic and
    pool-only, no model call, so it's cheap enough to always run.
    """
    pool_dicts = _pool_to_dicts(pool)
    field_kinds = _pool_field_kinds(pool_dicts)
    enum_fields = {k for k, v in field_kinds.items() if v.get("kind") == "enum"}
    routing_fields = _routing_fields(pool_dicts, enum_fields)
    value_index = _build_value_index(pool_dicts, enum_fields)

    field_failures: list[FieldFailure] = []
    for query, expected, got in failures:
        exp_d = _try_parse_json_obj(expected)
        got_d = _try_parse_json_obj(got)
        for name, exp_val, got_val in _decompose_fields(expected, got):
            action = _action_of_excluding(exp_d, enum_fields, name)

            if name in routing_fields:
                bucket, detail = FailureBucket.ACTION_MISMATCH, {
                    "reason": "field determines the answer's key-set (a routing field), "
                              "not a same-action value comparison",
                }
            elif (
                exp_d is not None and got_d is not None
                and name not in exp_d and name in got_d and got_val
            ):
                # This key isn't part of the TRUE answer's schema for this
                # example at all (absent from exp_d) -- the model produced a
                # value for it anyway. A schema-boundary failure, not a
                # wrong-value failure, so it must not be run through the
                # same-action value pipeline below.
                bucket, detail = FailureBucket.SPURIOUS_FIELD, {
                    "reason": "field is absent from the expected answer for this example "
                              "(not part of this action's schema), but the model produced a value",
                }
            elif (
                exp_d is not None and got_val
                and any(k != name and str(v) == got_val for k, v in exp_d.items())
            ):
                # The model's output for THIS field is exactly the correct
                # value of a DIFFERENT field in the same example -- it has
                # the right token, under the wrong key. Mechanically
                # distinct from garbling (the token isn't invented) and from
                # frequency confusion (this isn't about which value is more
                # common), so it must not fall through to that pipeline.
                swapped_from = next(k for k, v in exp_d.items() if k != name and str(v) == got_val)
                bucket, detail = FailureBucket.FIELD_SWAP, {
                    "swapped_from_field": swapped_from,
                }
            else:
                kind = field_kinds.get(name, {}).get("kind")
                bucket, detail = classify_field_failure(
                    query, name, action, exp_val, got_val, kind, value_index,
                )
            field_failures.append(
                FieldFailure(
                    query=query,
                    field_name=name,
                    action=None if action == _NO_ACTION else action,
                    expected=exp_val,
                    got=got_val,
                    bucket=bucket,
                    detail=detail,
                    frequency_direction=detail.get("frequency_direction"),
                    gap_direction=detail.get("gap_direction"),
                )
            )

    counts = Counter(ff.bucket for ff in field_failures)
    n = len(field_failures)
    bucket_counts = {b: counts.get(b, 0) for b in FailureBucket}
    bucket_fractions = {b: (c / n if n else 0.0) for b, c in bucket_counts.items()}

    return ClassifierReport(
        skill_name=skill_name,
        n_failure_examples=len(failures),
        n_field_failures=n,
        bucket_counts=bucket_counts,
        bucket_fractions=bucket_fractions,
        field_failures=field_failures,
    )


def collect_val_failures(
    model,
    tokenizer,
    val_examples: list[Example],
    device: str,
    equality_fn=None,
) -> list[tuple[str, str, str]]:
    """Regenerate predictions for `val_examples` and return the (query,
    expected, got) triples for every miss -- the same shape as
    GateResult.failed_seed_examples, but for the held-out val split, which
    the locked gate (organism/loop/gate.py) does NOT expose (only the
    aggregate val_accuracy float). gate.py is [LOCKED] and stays untouched;
    this is a separate, additive read of the same model, mirroring exactly
    what scripts/agent_scope_failure_audit.py's README documents for
    generating a frozen predictions file (deterministic at temperature=0.0).

    `equality_fn`, if given, overrides the default byte-exact comparison --
    pass a JSON-aware comparator (e.g. agent_scope_test.py's
    json_semantically_equal) for skills whose gate itself uses one, so the
    classifier's failure set matches what the gate actually treated as
    wrong.
    """
    from organism.organs.trainer import generate_answer

    eq = equality_fn or (lambda got, expected: got == expected)
    failures = []
    for ex in val_examples:
        pred = generate_answer(model, tokenizer, ex.query, device)
        if not eq(pred, ex.answer):
            failures.append((ex.query, ex.answer, pred))
    return failures
