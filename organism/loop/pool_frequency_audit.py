"""Standalone, reusable frequency_bias diagnosis and remediation-example
synthesis for agent_scope-shaped pools. Refactor only -- no new diagnostic
logic. Both functions here pull out method that was already built and
hand-validated, one episode at a time, directly in
docs/analysis/phase3-remediation-experiments/scripts/:

- `audit_pool_frequency` generalizes the real-content classification method
  Episode 35 used to separate "thin cell / frequency-imbalance" confusions
  from noise (FINDINGS.md's Episode 35 section, "Finding 1"), combined with
  the >=2-distinct-seed recurrence bar Episodes 35/39/41 all used to exclude
  single-seed occurrences as unconfirmed
  (classify_episode44_diagnostic_failures.py is the most recent worked
  example of that recurrence-grouping step), and the six-way frequency_bias
  sub-mechanism taxonomy Episode 41 derived by hand-inspecting the 12
  recurring patterns from Episode 40's classification report (FINDINGS.md,
  "Part 2: near-lexical frequency_bias, real-content diagnosis" and "The six
  identified sub-mechanisms are..."). `_classify_mechanism`'s priority order
  and heuristics were checked against all 12 of Episode 41's own worked rows
  (see test_pool_frequency_audit.py) before being trusted as a faithful
  reproduction of that hand classification, not a new one.

- `synthesize_targeted_examples` generalizes the positive-only,
  hand-verified targeted-seed construction pattern common to
  build_targeted_seeds_episode35.py, _episode37.py, and _episode43.py: build
  new (query, answer) pairs that add coverage for one specific thin cell, no
  contrastive/negative pairing (the Episode 37/38 standing rule, confirmed
  again for the never-trained-value pilot in Episode 43), then mechanically
  re-check the same four things those scripts always hand-checked before any
  GPU spend: no duplicate query within the new set, no duplicate against the
  existing train/val pool, no leakage into val, and the targeted cell's
  occurrence count is 0 before the new examples and >=1 after. The query
  TEMPLATES themselves (one per agent_scope action) are new code -- the
  episode scripts never had a template, they hand-wrote each query -- but
  every value plugged into a template and every verification check is
  reused, not invented.

Deliberately scoped to agent_scope's own field schema (action/agent/
resource/access/ttl), the same scope Episodes 35/37/43 operated in -- see
agent_scope_test.py's AGENT_SCOPE_FIELD_SCHEMA. Generalizing beyond
agent_scope is future work, not attempted here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union

from organism.loop.failure_classifier import (
    FailureBucket,
    FieldFailure,
    PoolExample,
    _build_value_index,
    _pool_field_kinds,
    _pool_to_dicts,
    classify_gate_failures,
)

# Episodes 35/39/41 bar: a pattern must recur on at least this many DISTINCT
# seeds to be treated as a confirmed, non-noise mechanism rather than a
# single-seed occurrence (FINDINGS.md, Episode 35's "Finding 1" and Episode
# 41's Part 2 "grouped by (query, field, expected, got) and required
# COUNT(DISTINCT seed) >= 2").
RECURRENCE_THRESHOLD = 2

# Generalization of the exact-`==0` never-trained-value-gap check
# (`_classify_mechanism` below): a genuinely near-zero, essentially-never-
# seen value doesn't always land at EXACTLY 0 real pool occurrences -- e.g.
# a real `agent_scope` run found `resource="repo"` (under `set_ttl`) at 5
# total occurrences out of a 1600-example pool (vs. its competing wrong
# value `"logs"` at 104), a case the original exact-zero check missed
# entirely and fell through to the SEMANTIC_CONFUSION catch-all instead
# (FINDINGS.md Episode 59/60). These two thresholds extend the
# never-trained-value-gap check to catch that shape too -- checked with AND
# for a double safety margin -- calibrated to sit as tightly as possible
# around the ONE real cell this project has actually hand-diagnosed (5
# occurrences, 4.6% share), not the widest margin that would still exclude
# the nearest known-safe boundary case. An earlier, looser calibration
# (10 / 0.08) was checked against a set of plausible hypothetical
# lexically-distinct low-frequency cells (FINDINGS.md Episode 62's guard-
# test) and found too permissive: ALL of them auto-applied, including two
# with real documented-precedent risk shapes -- a rare-but-real value
# competing against a dominant one (procedurally identical to the
# near_lexical_competition fix Episodes 45/47 found to be a net
# regression, just for a lexically-distinct pair instead of a near-lexical
# one) and a value indistinguishable in principle from a single mislabeled
# pool example (c.f. Episode 40 Part 1's real `access`->`schedule`
# labeling-artifact finding -- a frequency-only signal cannot tell "rare
# but genuinely correct" from "typo," at any threshold). Tightened to (5,
# 0.05): the target cell still barely qualifies (5<=5, 4.6%<=5%, minimal
# headroom by construction), and 4 of 5 guard cells no longer auto-apply.
# TRADEOFF, explicitly accepted: a future cell at 6-10 occurrences will now
# fall to SEMANTIC_CONFUSION (manual review) by default rather than
# auto-classifying -- less automatic coverage, but nothing wider than the
# one cell actually reasoned through gets auto-applied on the strength of
# an extrapolated margin alone. The mislabeled-example risk is NOT fully
# eliminated by tightening (one guard cell, count=3/3.2% share, still
# auto-applies even at this tighter bound) -- it is a structural limit of
# any frequency-only criterion, already inherited from the original exact-
# `==0` check (a single mislabeled seed can equally produce a spurious
# `==0` reading), not a new flaw this generalization introduced. Mitigated
# at the workflow level (every dispatch decision is logged and hand-
# reviewed, per this project's standing rule that no remediation auto-
# triggers without being hand-verified against real data), not eliminable
# at the threshold level. Near-lexical pairs (e.g. `administrator`/`admin`
# at as few as 1-2 occurrences, `staging-repo`/`staging` at 3) remain
# categorically unaffected regardless of this number, because
# `_is_near_lexical` is checked and returns FIRST -- this generalized
# check is only reached for lexically-DISTINCT pairs that fall through the
# near-lexical test, exactly like the original exact-zero check already
# did for `metric`/`product` (whose near-lexical shape didn't matter
# because they hit the zero-check first).
LOW_FREQUENCY_ABSOLUTE_THRESHOLD = 5
LOW_FREQUENCY_SHARE_THRESHOLD = 0.05

# agent_scope's own action->required-answer-keys shape, per
# AGENT_SCOPE_FIELD_SCHEMA (agent_scope_test.py) and every hand-written
# example across Episodes 22/23/35/37/43. Only the four actions that have
# ever appeared in a frequency_bias thin cell in this project's own findings
# are covered -- create_agent has no validated query template to reuse, so
# `synthesize_targeted_examples` raises rather than guessing one.
_ACTION_REQUIRED_KEYS = {
    "grant_scope": ("action", "agent", "resource", "access", "ttl"),
    "revoke_scope": ("action", "agent", "resource"),
    "rotate_key": ("action", "agent", "resource"),
    "set_ttl": ("action", "agent", "resource", "ttl"),
}
_KEY_ORDER = ("action", "agent", "resource", "access", "ttl")

CANONICAL_AGENT_FORBIDDEN_SUFFIX = "-agent"

_DEFAULT_FILLERS = {
    "agent": ("billing", "deployment", "auditor", "integration", "monitoring", "reporting", "analytics", "reviewer"),
    "resource": ("secrets", "logs", "database", "registry", "staging", "backups"),
    "access": ("read", "write"),
    "ttl": ("5d", "12h", "7d", "1w", "6h"),
}


class FrequencyBiasMechanism(Enum):
    """Episode 41's six-way split of the frequency_bias bucket (FINDINGS.md:
    "The six identified sub-mechanisms are: (1) near-lexical competition,
    (2) inverted lexical preference, (3) never-trained-value gaps, (4)
    read/write semantic confusion, (5) ttl numeric/unit confusion, and (6)
    casing/labeling artifacts.")."""

    NEAR_LEXICAL_COMPETITION = "near_lexical_competition"
    INVERTED_LEXICAL_PREFERENCE = "inverted_lexical_preference"
    NEVER_TRAINED_VALUE_GAP = "never_trained_value_gap"
    SEMANTIC_CONFUSION = "semantic_confusion"
    TTL_NUMERIC_CONFUSION = "ttl_numeric_confusion"
    CASING_LABELING_ARTIFACT = "casing_labeling_artifact"


@dataclass
class ThinCell:
    """One recurring (>=2-seed) frequency_bias confusion: the organ
    confused two real, in-pool values for `field` under `action`. Named
    "thin cell" per Episode 35's own language for this shape -- the correct
    (field, value, action) cell is sparse while a competing value is
    meaningfully more common (FINDINGS.md: "a clean thin-cell-vs-
    globally-common-value case")."""

    field: str
    action: Optional[str]
    expected: str  # the correct value -- the thin cell
    got: str  # the competing, higher-frequency value the organ picked instead
    seeds: list  # distinct seeds this exact (field, action, expected, got) pattern recurred on
    expected_occurrences_under_action: int
    expected_total_occurrences: int
    got_occurrences_under_action: int
    got_total_occurrences: int
    frequency_direction: Optional[str]  # "higher" / "lower" / "tied", from failure_classifier
    mechanism: FrequencyBiasMechanism
    example_query: str


@dataclass
class PoolFrequencyAuditReport:
    skill_name: str
    n_frequency_bias_field_failures: int
    n_distinct_patterns: int
    thin_cells: list  # list[ThinCell], recurring (>=2-seed) patterns only, sorted by seed count desc

    def by_mechanism(self) -> dict:
        """FrequencyBiasMechanism -> list[ThinCell], for a caller that wants
        to pilot one sub-mechanism at a time (Episode 41's own ranking did
        exactly this -- never-trained-value gaps first)."""
        grouped = defaultdict(list)
        for cell in self.thin_cells:
            grouped[cell.mechanism].append(cell)
        return dict(grouped)


def _is_near_lexical(a: str, b: str) -> bool:
    """True if `a`/`b` are a substring/plural/prefix/suffix relative of one
    another (Episode 35's `_is_morphological_relative`, extended with a
    shared-stem fallback for weaker cases like Episode 41's row 9,
    analysis/analyst, which isn't a substring pair but was still hand-
    classified as near-lexical -- "shared stem, weaker"). Case-insensitive,
    since a pure casing difference is its own mechanism
    (CASING_LABELING_ARTIFACT), checked and excluded before this is called."""
    a, b = a.lower(), b.lower()
    if a == b or not a or not b:
        return False
    if a in b or b in a:
        return True
    shorter = min(len(a), len(b))
    if shorter < 4:
        return False
    common_prefix = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        common_prefix += 1
    return common_prefix >= max(4, shorter * 0.6)


def _classify_mechanism(
    field_name: str,
    expected: str,
    got: str,
    expected_total_occurrences: int,
    frequency_direction: Optional[str],
    got_total_occurrences: Optional[int] = None,
) -> FrequencyBiasMechanism:
    """Priority order reproduces Episode 41's own hand-classification
    exactly (verified row-by-row against all 12 of its recurring patterns --
    see test_pool_frequency_audit.py), extended by one step (4a, Episode
    59/60/61) that does not change any of the original 12 rows' outcomes:

    1. `ttl` field -> TTL_NUMERIC_CONFUSION (rows 6/11/12): a token/numeric
       representation problem, unrelated to word-pair lexical similarity.
    2. Zero total train occurrences of `expected` (rows 3/7) ->
       NEVER_TRAINED_VALUE_GAP: this must be checked BEFORE the near-lexical
       test, because failure_classifier only reaches FREQUENCY_BIAS (rather
       than CROSS_ACTION_GAP) for a genuinely never-trained value when the
       gap is on the got side of a *different* field failure in the same
       report -- see failure_classifier.classify_field_failure's docstring.
       A frequency "direction" computed against zero real exposure isn't a
       frequency imbalance at all.
    3. Case-insensitive equal but not identical (row 10) ->
       CASING_LABELING_ARTIFACT: the organ reproduced a real, inconsistently
       -cased pool label, not a confusion between two distinct values.
    4. Near-lexical (rows 1/2/4/8/9) -> NEAR_LEXICAL_COMPETITION if the
       organ picked the more-frequent neighbor (matches the naive "prefers
       the more common value" story), else INVERTED_LEXICAL_PREFERENCE
       (row 4, review/reviewer: recurs but in the opposite direction). This
       MUST stay before step 4a: a near-lexical pair can have a very low
       `expected_total_occurrences` (row 2, administrator/admin, as low as
       1-2) without being a coverage gap -- both values are genuinely
       trained, one is just rare, and Episodes 45/47 already found treating
       that shape as never-trained-value-gap actively harmful. Step 4a must
       never override this.
    4a. Nonzero but very low total occurrences (relative to the competing
        `got` value) of a NON-near-lexical `expected`, e.g. `resource="repo"`
        (5 occurrences) vs. `"logs"` (104) under `set_ttl` -- a genuine
        coverage gap that just missed the exact-`==0` cliff because of one
        incidental non-train occurrence (Episode 59/60) -> also
        NEVER_TRAINED_VALUE_GAP. See LOW_FREQUENCY_ABSOLUTE_THRESHOLD /
        LOW_FREQUENCY_SHARE_THRESHOLD above for the exact bar and how it was
        calibrated (FINDINGS.md Episode 61).
    5. Otherwise (row 5, read/write) -> SEMANTIC_CONFUSION: lexically
       distinct values with no shared surface form, well-represented enough
       on both sides that this isn't a coverage gap either.
    """
    if field_name == "ttl":
        return FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION
    if expected_total_occurrences == 0:
        return FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP
    if expected.lower() == got.lower() and expected != got:
        return FrequencyBiasMechanism.CASING_LABELING_ARTIFACT
    if _is_near_lexical(expected, got):
        if frequency_direction == "lower":
            return FrequencyBiasMechanism.INVERTED_LEXICAL_PREFERENCE
        return FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION
    if got_total_occurrences is not None:
        share = expected_total_occurrences / (expected_total_occurrences + got_total_occurrences)
        if (
            expected_total_occurrences <= LOW_FREQUENCY_ABSOLUTE_THRESHOLD
            and share <= LOW_FREQUENCY_SHARE_THRESHOLD
        ):
            return FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP
    return FrequencyBiasMechanism.SEMANTIC_CONFUSION


def audit_pool_frequency(
    skill_name: str,
    pool: list,
    failures: list,
) -> PoolFrequencyAuditReport:
    """`failures`: list of (query, expected, got, seed) tuples -- the same
    per-seed val-failure shape classify_episode44_diagnostic_failures.py
    consumes (seed may be any hashable, e.g. an int or "0"). `pool` is the
    accumulated TRAINING pool (Example or {"query","answer"} dicts), same
    contract as failure_classifier.classify_gate_failures.

    Method (Episodes 35/37/43, generalized):
    1. Classify every (query, expected, got) triple with the project's own
       failure_classifier.classify_gate_failures, one triple at a time (the
       same per-triple invocation classify_episode44_diagnostic_failures.py
       uses to recover per-field, per-seed provenance from a batched
       classifier that doesn't track seed itself).
    2. Keep only FREQUENCY_BIAS field failures, grouped by the exact
       (field, action, expected, got) pattern.
    3. Drop any pattern that doesn't recur on >=RECURRENCE_THRESHOLD
       distinct seeds -- Episode 35/39/41's bar for excluding single-seed
       noise.
    4. For each surviving pattern (a "thin cell"), look up its real pool
       occurrence counts (expected/got, under this action and in total) via
       failure_classifier._build_value_index, and classify which of Episode
       41's six sub-mechanisms it matches.
    """
    pool_dicts = _pool_to_dicts(pool)

    pattern_seeds: dict = defaultdict(set)
    pattern_field_failure: dict = {}
    pattern_query: dict = {}
    n_frequency_bias = 0

    for query, expected, got, seed in failures:
        single = classify_gate_failures(skill_name, pool, [(query, expected, got)])
        for ff in single.field_failures:
            if ff.bucket is not FailureBucket.FREQUENCY_BIAS:
                continue
            n_frequency_bias += 1
            key = (ff.field_name, ff.action, ff.expected, ff.got)
            pattern_seeds[key].add(seed)
            pattern_field_failure[key] = ff
            pattern_query[key] = query

    field_kinds = _pool_field_kinds(pool_dicts)
    enum_fields = {k for k, v in field_kinds.items() if v.get("kind") == "enum"}
    value_index = _build_value_index(pool_dicts, enum_fields)

    thin_cells = []
    for key, seeds in pattern_seeds.items():
        if len(seeds) < RECURRENCE_THRESHOLD:
            continue
        field_name, action, expected, got = key
        ff = pattern_field_failure[key]

        expected_by_action = dict(value_index.get(field_name, {}).get(expected, {}))
        got_by_action = dict(value_index.get(field_name, {}).get(got, {}))
        expected_total = sum(expected_by_action.values())
        got_total = sum(got_by_action.values())

        mechanism = _classify_mechanism(
            field_name, expected, got, expected_total, ff.frequency_direction, got_total
        )

        thin_cells.append(
            ThinCell(
                field=field_name,
                action=action,
                expected=expected,
                got=got,
                seeds=sorted(seeds, key=str),
                expected_occurrences_under_action=expected_by_action.get(action, 0),
                expected_total_occurrences=expected_total,
                got_occurrences_under_action=got_by_action.get(action, 0),
                got_total_occurrences=got_total,
                frequency_direction=ff.frequency_direction,
                mechanism=mechanism,
                example_query=pattern_query[key],
            )
        )

    thin_cells.sort(key=lambda c: (-len(c.seeds), c.field, c.expected))

    return PoolFrequencyAuditReport(
        skill_name=skill_name,
        n_frequency_bias_field_failures=n_frequency_bias,
        n_distinct_patterns=len(pattern_seeds),
        thin_cells=thin_cells,
    )


# --- synthesize_targeted_examples -------------------------------------------


@dataclass
class SynthesisVerification:
    """The exact four checks build_targeted_seeds_episode35/37/43.py always
    ran by hand before any GPU spend, now automatic."""

    duplicates_within_new: list
    duplicates_vs_existing_pool: list
    val_leakage: list
    cell_count_before: int
    cell_count_after: int
    all_checks_pass: bool


@dataclass
class SynthesisResult:
    field: str
    action: Optional[str]
    value: str
    examples: list  # list[{"query": str, "answer": str}]
    verification: SynthesisVerification


def _cell_fields(cell: Union[ThinCell, dict, tuple]) -> tuple:
    """Accepts a ThinCell (from audit_pool_frequency), a
    {"field","value"/"expected","action"} dict, or a plain
    (field, value, action) tuple -- returns (field, value, action)."""
    if isinstance(cell, ThinCell):
        return cell.field, cell.expected, cell.action
    if isinstance(cell, dict):
        value = cell["value"] if "value" in cell else cell["expected"]
        return cell["field"], value, cell["action"]
    field_name, value, action = cell
    return field_name, value, action


def _parse_action(action: str) -> dict:
    """agent_scope has exactly two enum fields, "access" and "action",
    always joined in that order (sorted(["access","action"]) ==
    ["access","action"]) by failure_classifier._action_of when both are
    present -- e.g. "read|grant_scope" means access=read, action=grant_scope.
    A plain action string with no "|" (the common case: revoke_scope,
    rotate_key, set_ttl, or grant_scope with no access component recorded)
    is the "action" field value directly."""
    if "|" in action:
        access, action_value = action.split("|", 1)
        return {"access": access, "action": action_value}
    return {"action": action}


def _to_answer(d: dict) -> str:
    import json

    ordered = {k: d[k] for k in _KEY_ORDER if k in d}
    return json.dumps(ordered)


# Every template below hard-codes a trailing noun right after a copy-kind
# field's placeholder ("the {resource} repo", "{resource} file
# permissions") or "the {agent} agent" -- if the field's own VALUE happens
# to equal that noun (e.g. resource="repo", the exact cell this function
# was built to fix per FINDINGS.md Episode 59/60/61), or already ends with
# it (resource="project-repo"), the rendered query doubles the word
# ("the repo repo grant", "the project-repo repo"). Audited against every
# resource value in this project's own seed spec, the synthesizer's own
# default fillers, and every resource value seen in agent_scope's real
# Episode 59 val-failure data (FINDINGS.md Episode 62): all four action
# templates are affected (grant_scope/revoke_scope/set_ttl via their
# "repo" suffix, rotate_key via its "file" suffix), plus the always-present
# "{agent} agent" pattern in every template. Fixed generally, not per-noun,
# by collapsing any exact adjacent duplicate word post-render -- this
# also naturally produces the right grammatical shape for the motivating
# case (resource="repo" under set_ttl): "update the X agent's repo repo
# grant..." -> "update the X agent's repo grant...", which matches the
# real failing val pattern ("extend the ops-agent's repo grant to last
# 12h") far more closely than the un-deduped form ever could.
_ADJACENT_DUP_WORD_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)


def _dedupe_adjacent_words(text: str) -> str:
    return _ADJACENT_DUP_WORD_RE.sub(r"\1", text)


def _build_query(action_value: str, values: dict) -> str:
    if action_value == "grant_scope":
        if "ttl" in values:
            query = f"grant the {values['agent']} agent {values['access']} access to the {values['resource']} repo for {values['ttl']}"
        else:
            query = f"grant the {values['agent']} agent {values['access']} access to the {values['resource']} repo"
    elif action_value == "revoke_scope":
        query = f"remove the {values['agent']} agent's access to the {values['resource']} repo"
    elif action_value == "rotate_key":
        query = f"revise the {values['agent']} agent's {values['resource']} file permissions"
    elif action_value == "set_ttl":
        query = f"update the {values['agent']} agent's {values['resource']} repo grant to expire in {values['ttl']}"
    else:
        raise ValueError(
            f"synthesize_targeted_examples has no validated query template for action={action_value!r} "
            "(only grant_scope/revoke_scope/rotate_key/set_ttl are covered, per Episodes 35/37/43's own examples)"
        )
    return _dedupe_adjacent_words(query)


def synthesize_targeted_examples(
    cell: Union[ThinCell, dict, tuple],
    train_pool: list,
    val_pool: list = (),
    n_examples: int = 1,
) -> SynthesisResult:
    """Positive-only reinforcement for one diagnosed thin cell -- no
    contrastive/negative pairing, per the Episode 37/38 standing rule
    (Episode 35 tried contrastive pairs, Episode 37 ablated them out after
    finding they actively hurt one probe and were inert on the other).

    Generates `n_examples` new (query, answer) pairs that add coverage for
    the targeted (field, value, action) cell, using a new agent name each
    time (never reusing the val example's own agent, and never colliding
    with an existing query), then re-runs the same hand-verification
    build_targeted_seeds_episode35/37/43.py always did: no duplicate query
    within the new set, no duplicate against the existing train/val pool, no
    leakage into val, and the targeted cell's occurrence count strictly
    increases. Episode 43's own script additionally asserted the cell was
    exactly 0 before (correct for its never-trained-value-gap mechanism,
    where "0 before" IS the diagnosis) -- but that assumption does not hold
    for e.g. near_lexical_competition cells, where the whole point (Episode
    41's own definition) is that the cell is already thin but NONZERO
    (both values are trained; the competing one is just more frequent).
    Requiring a strict increase, not `before == 0`, is the version of this
    check that generalizes across mechanisms without weakening it for the
    never-trained-value-gap case (there, "increases" and "0 before, >=1
    after" are the same statement).
    """
    field_name, value, action = _cell_fields(cell)
    if field_name == "agent" and str(value).endswith(CANONICAL_AGENT_FORBIDDEN_SUFFIX):
        # Canonical agent names are bare ("qa", never "qa-agent"); a cell whose
        # target value carries the suffix is upstream label noise, not a real
        # coverage gap -- refuse rather than reinforce the non-canonical form
        # (dispatch_remediation routes ValueError to NEEDS_MANUAL_REVIEW).
        raise ValueError(
            f"refusing to synthesize agent={value!r}: non-canonical form "
            f"(agent names must not end with {CANONICAL_AGENT_FORBIDDEN_SUFFIX!r})"
        )
    parsed = _parse_action(action)
    action_value = parsed["action"]
    required_keys = _ACTION_REQUIRED_KEYS.get(action_value)
    if required_keys is None:
        raise ValueError(
            f"synthesize_targeted_examples has no validated schema for action={action_value!r}"
        )

    train_dicts = _pool_to_dicts(train_pool)
    val_dicts = _pool_to_dicts(list(val_pool))
    existing_queries = {e["query"] for e in train_dicts} | {e["query"] for e in val_dicts}
    val_queries = {e["query"] for e in val_dicts}

    field_kinds = _pool_field_kinds(train_dicts)
    enum_fields = {k for k, v in field_kinds.items() if v.get("kind") == "enum"}
    before_index = _build_value_index(train_dicts, enum_fields)
    cell_count_before = before_index.get(field_name, {}).get(value, {}).get(action, 0)

    new_examples = []
    used_agents = set()
    for _ in range(n_examples):
        values = dict(parsed)
        values[field_name] = value
        pending_keys = [k for k in required_keys if k != "action" and k not in values]

        # Seed every pending key with a placeholder default FIRST, so
        # `_build_query` below always receives a complete dict -- every
        # template needs ALL of its keys simultaneously to render (e.g.
        # `set_ttl` needs `ttl` just as much as `agent`/`resource`; unlike
        # `grant_scope`, its template has no branch for a missing key).
        # Checking uniqueness one partial key at a time against a dict
        # still missing a later key crashed for real the first time this
        # function was exercised with `action="set_ttl"` end to end
        # (FINDINGS.md Episode 62) -- every previously-tested cell either
        # didn't need `ttl` (revoke_scope/rotate_key) or already had
        # `access` pre-filled via the action string (e.g. "read|grant_scope"),
        # so the gap was never triggered before.
        for key in pending_keys:
            candidates = _DEFAULT_FILLERS.get(key, ())
            if not candidates:
                raise ValueError(f"no fillers registered for required key {key!r} (action={action_value!r})")
            values[key] = candidates[0]

        for key in pending_keys:
            candidates = _DEFAULT_FILLERS.get(key, ())
            chosen = None
            for candidate in candidates:
                if key == "agent" and candidate in used_agents:
                    continue
                trial = dict(values)
                trial[key] = candidate
                query = _build_query(action_value, trial)
                if query not in existing_queries and query not in {e["query"] for e in new_examples}:
                    chosen = candidate
                    break
            if chosen is None:
                raise ValueError(f"could not find a non-duplicate filler for {key!r} on action={action_value!r}")
            values[key] = chosen
            if key == "agent":
                used_agents.add(chosen)

        query = _build_query(action_value, values)
        answer_dict = {k: values[k] for k in _KEY_ORDER if k in values}
        new_examples.append({"query": query, "answer": _to_answer(answer_dict)})

    new_queries = [e["query"] for e in new_examples]
    duplicates_within_new = sorted({q for q in new_queries if new_queries.count(q) > 1})
    duplicates_vs_existing_pool = sorted(q for q in new_queries if q in existing_queries)
    val_leakage = sorted(q for q in new_queries if q in val_queries)

    after_train = train_dicts + new_examples
    after_index = _build_value_index(after_train, enum_fields)
    cell_count_after = after_index.get(field_name, {}).get(value, {}).get(action, 0)

    all_checks_pass = (
        not duplicates_within_new
        and not duplicates_vs_existing_pool
        and not val_leakage
        and cell_count_after > cell_count_before
    )

    return SynthesisResult(
        field=field_name,
        action=action,
        value=value,
        examples=new_examples,
        verification=SynthesisVerification(
            duplicates_within_new=duplicates_within_new,
            duplicates_vs_existing_pool=duplicates_vs_existing_pool,
            val_leakage=val_leakage,
            cell_count_before=cell_count_before,
            cell_count_after=cell_count_after,
            all_checks_pass=all_checks_pass,
        ),
    )
