"""The orchestrator loop (ORGANISM-SPEC.md section 7).

Steps are cleanly separated, individually-callable, typed functions (route_query,
answer_with_organ, run_acquisition_loop, handle_query) per ORGANISM-SPEC.md
section 10's tool-API-shape guidance -- so migrating control flow into a
larger core's tool-calling loop later is a swap, not a rewrite.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from organism.core.frozen_core import Example, FrozenCore
from organism.loop import amplifier, elicitation
from organism.loop.answer_check import declines, run_check
from organism.loop.diagnosis import Remediation, diagnose_gate_failure
from organism.loop.gate import GateResult, check_registration_gate
from organism.loop.remediation_dispatch import dispatch_remediation
from organism.loop.session_log import SessionLogger, maybe_log
from organism.organs.model import TinyLM, TinyLMConfig
from organism.organs.organ import ConfidenceCalibration, Organ, calibrate_confidence
from organism.organs.tokenizer import ByteTokenizer
from organism.organs.trainer import TrainConfig, load_checkpoint_model, seed_everything, train
from organism.registry.registry import CapabilityCard, Registry

# CORE-DECISION(v2): these are fixed config defaults (thresholds.yaml); at full
# scale the core should judge retrieval shortlist size and the abstention floor
# directly rather than via hardcoded numeric cutoffs (ORGANISM-SPEC.md section 10).
DEFAULT_ROUTE_TOP_K_THRESHOLD = 10
DEFAULT_ROUTE_TOP_K = 5
DEFAULT_ROUTE_SIM_FLOOR = 0.25
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_MIN_SEEDS = 3
DEFAULT_VAL_FRACTION = 0.1
# CPU-feasible default, well under the spec's suggested 2000-5000 -- each
# amplified pair costs at least 2 real core.generate() calls (batch generation
# share + a self-consistency check), which is a meaningful multi-minute cost
# per skill on CPU. At n_target=300 with a ~27% observed survival rate for a
# compound skill this measured out to ~40 minutes; 100 keeps a single-session
# demo to a reasonable wall-clock. Override to the spec's full range for
# GPU/RunPod runs.
# CORE-DECISION: data-volume target: initial amplify size is a fixed constant, not chosen by the core (inventory D3)
DEFAULT_AMPLIFY_N_TARGET = 100
DEFAULT_CHECKPOINTS_ROOT = "runs/organs"
DEFAULT_MAX_REMEDIATION_ROUNDS = 3
# Cap on auto-remediation retries specifically for the frequency-dispatch
# path (organism/loop/remediation_dispatch.py's dispatch_remediation),
# separate from DEFAULT_MAX_REMEDIATION_ROUNDS's core-diagnosis round
# budget -- see run_acquisition_loop's enable_frequency_dispatch docstring.
# Bounds the same failure mode DEFAULT_MAX_REMEDIATION_ROUNDS bounds (an
# infinite auto-fix loop if the same mechanism keeps recurring after a
# "fix"), just for a structurally different remediation mechanism.
DEFAULT_MAX_DISPATCH_ROUNDS = 3

# Retry target used when there's direct evidence a skill needs more data than
# DEFAULT_AMPLIFY_N_TARGET provides. Measured this session
# (docs/plans/phase4-amplify-grounding-investigation.md, "Pinning the
# data-volume threshold"): for a copy-heavy multi-field skill (config_format),
# the real gate-passing threshold sits in [500, 1000) survivors, and n=1000
# itself sits at the knee of the curve (96% val_acc, not comfortable margin
# above its 80% floor) -- so 1500 is the safe operating target, not 1000 and
# not DEFAULT_AMPLIFY_N_TARGET's 100.
# CORE-DECISION: data-volume target: fixed retry target applied whatever the core diagnosed (inventory D3)
DATA_INSUFFICIENT_RETRY_TARGET = 1500

# Minimum amplified-pool size (`len(examples)`, seeds excluded) below which
# the frequency-dispatch path is NOT allowed to act: the loop escalates
# (re-amplifies to DATA_INSUFFICIENT_RETRY_TARGET) unconditionally instead.
# Dispatch's mechanisms (never_trained_value_gap etc.) diagnose a THIN CELL
# in an otherwise adequately-trained pool; on a pool far below what the
# skill needs, nearly every val value is "never trained", the classifier
# finds actionable-looking cells everywhere, and dispatch burns its whole
# round budget patching a 100-example model (Episode 69: 3 dispatch
# retrains at val 4-7%, cap hit, never escalated -- FINDINGS.md).
#
# Why 1000, not DATA_INSUFFICIENT_RETRY_TARGET (1500): 1500 is the
# escalation TARGET (safe operating point), not a sufficiency bound. The
# measured sufficiency evidence is config_format's gate-passing threshold in
# [500, 1000) survivors with n=1000 at the knee of the curve (see the
# DATA_INSUFFICIENT_RETRY_TARGET comment above), and every recorded run in
# which dispatch was validated as working used a pool of >= 1339 (Episodes
# 50/53/55: 1355; Episode 58 smart_home: 1610; the Kaggle smart_home run
# resumed 1339) -- a gate at 1500 would have silently changed those
# protocols. 1000 blocks the observed failure (100) by 10x while leaving
# every recorded dispatch-validated run untouched.
# CORE-DECISION: remediation: below this pool size the loop re-amplifies without asking the core (inventory D4)
MIN_DISPATCH_POOL_SIZE = 1000


# CORE-DECISION: data-volume target: escalation decided from pool size, ignoring the core's label (inventory D3)
def _remediation_retry_target(n_amplify_target: int, current_example_count: int) -> int:
    """Choose the n_target for a remediation-triggered re-amplify() call.

    Escalates based on DIRECT evidence -- how many examples are actually
    accumulated so far -- rather than which verbal diagnosis label the core
    assigned. This matters because the core's own diagnosis text is
    confirmed unreliable this session (a copy-heavy skill's gate failure was
    observed being diagnosed as RULE_MISINFERRED, not DATA_INSUFFICIENT,
    even though the real fix was more data -- see
    docs/plans/phase4-amplify-grounding-investigation.md). Applying this
    uniformly to every remediation branch that re-amplifies means a skill
    reaches the higher target regardless of which label it happened to get,
    instead of only escalating when the label is exactly right.
    """
    if current_example_count < DATA_INSUFFICIENT_RETRY_TARGET:
        return DATA_INSUFFICIENT_RETRY_TARGET
    return n_amplify_target


def _reamplify_and_merge(
    core, seeds, rule: Optional[str], n_amplify_target: int, examples: list,
    field_schema: Optional[dict[str, dict]] = None,
    extra_seen_queries: Optional[set[str]] = None,
    logger: Optional["SessionLogger"] = None,
):
    """Re-amplify with an escalated target and merge new unique examples into
    the existing pool -- the actual DATA_INSUFFICIENT remediation action.
    Factored out so any diagnosis label whose real fix is "more data" (not
    just a literal DATA_INSUFFICIENT label -- see _remediation_retry_target's
    docstring on label unreliability) can take the same action.

    `field_schema` is forwarded to the underlying `core.amplify()` call --
    same shape as `FrozenCore.amplify()`'s own `field_schema` (an explicit
    per-JSON-key declaration of the skill's answer structure, alternative
    to the seed-statistics inference path). Defaults to None so existing
    callers that don't declare a schema are unchanged.

    `extra_seen_queries`, if given, is unioned with the already-accumulated
    `examples`' queries before being forwarded to `core.amplify()` -- without
    this, the fresh amplify() call only knows to avoid the original K seeds
    (its own default dedup set), so in a narrow-vocabulary domain it can burn
    most of its escalated generation budget re-producing queries already in
    `examples`, which then get silently dropped at the merge step below.
    Confirmed as the root cause of a real production run where escalating
    the re-amplify target to 1500 only grew the merged pool to <=128 (see
    docs/plans/agent-scope-demo-validation.md, the "Open question for next
    session" paragraph). Defaults to None so existing callers are unchanged;
    this function still unions in `examples`' own queries regardless, so the
    fix applies even when a caller doesn't pass anything extra.

    `logger`, if given, records a `reamplify_merge` event with the before/
    after example counts -- the count-tracing instrumentation the linked doc
    asked for, so a future stalled-growth bug is visible in the session log
    instead of requiring a fresh investigation."""
    combined_extra = {e.query for e in examples}
    if extra_seen_queries:
        combined_extra |= set(extra_seen_queries)
    more_result = core.amplify(
        seeds, n_target=_remediation_retry_target(n_amplify_target, len(examples)),
        rule_override=rule, field_schema=field_schema, extra_seen_queries=combined_extra,
    )
    seen_queries = {e.query for e in examples}
    merged = examples + [e for e in more_result.examples if e.query not in seen_queries]
    maybe_log(
        logger,
        "reamplify_merge",
        n_before_merge=len(examples),
        n_new_survivors=len(more_result.examples),
        n_after_merge=len(merged),
        survival_rate=more_result.survival_rate,
        n_generated=more_result.n_generated,
        batch_failures=more_result.batch_failures,
    )
    return merged, more_result.survival_rate, more_result.mode, more_result.synthesis_attempts


def _snapshot_examples(examples: list[Example], path: Optional[str | Path]) -> None:
    """Persist the actual accumulated query/answer pairs, not just their
    count, to `path` (if given) -- so a crashed/disconnected run's
    accumulated amplification work is recoverable via `load_examples_snapshot`
    instead of needing to be regenerated from scratch.

    Real gap this closes: `reamplify_merge`'s session-log event already
    reports `n_before_merge`/`n_after_merge`, which tells a later reader HOW
    MANY examples existed, but the examples themselves were never written
    anywhere -- only ever living in the acquisition process's own memory.
    A run that got 1413 examples to a 62.7% val_accuracy and then had its
    environment die (a real incident, not hypothetical) left no way to
    resume from that pool; a fresh run had to re-amplify from zero, at the
    same ~2.7-hour-per-round cost that produced it the first time. Called
    after every point `examples` changes (initial amplify/resume, each
    `_reamplify_and_merge`, and the RULE_MISINFERRED re-amplify) so the
    snapshot is never more than one round stale."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([{"query": e.query, "answer": e.answer} for e in examples]),
        encoding="utf-8",
    )


def load_examples_snapshot(path: str | Path) -> list[Example]:
    """Counterpart to `_snapshot_examples` -- load a previously-persisted
    example pool (e.g. pulled down from wherever a prior run's syncer last
    pushed it) for use as `run_acquisition_loop`'s `initial_examples`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Example(query=d["query"], answer=d["answer"]) for d in data]


# Capacity-escalation progression for Remediation.CAPACITY_INSUFFICIENT (section
# 7 step 7c). Matched by filename so it works regardless of absolute/relative
# paths passed in for organ_config_path.
# CORE-DECISION: organ sizing: fixed 1M->2M->5M ladder; the core only says 'capacity', code picks the size (inventory D2)
_ORGAN_SIZE_PROGRESSION = ["organ_1m.yaml", "organ_2m.yaml", "organ_5m.yaml"]


def _next_organ_config(current_path: str) -> Optional[str]:
    """Next size up in the 1M -> 2M -> 5M progression, or None if already at
    the largest configured size (or the path isn't one of the standard
    configs, in which case there's no defined "next size")."""
    current = Path(current_path)
    if current.name not in _ORGAN_SIZE_PROGRESSION:
        return None
    idx = _ORGAN_SIZE_PROGRESSION.index(current.name)
    if idx + 1 >= len(_ORGAN_SIZE_PROGRESSION):
        return None
    return str(current.parent / _ORGAN_SIZE_PROGRESSION[idx + 1])


@dataclass
class RoutingResult:
    organ: Optional[str]  # None means UNKNOWN
    stage: str  # "retrieval_floor" (abstained before reaching the core) or "core_decision"
    best_similarity: Optional[float]
    shortlist: list[str] = field(default_factory=list)
    raw_core_output: Optional[str] = None
    ambiguous: bool = False  # True if core.route() had to disambiguate multiple matches
    candidates: list[str] = field(default_factory=list)


def route_query(
    query: str,
    registry: Registry,
    core: FrozenCore,
    top_k_threshold: int = DEFAULT_ROUTE_TOP_K_THRESHOLD,
    top_k: int = DEFAULT_ROUTE_TOP_K,
    sim_floor: float = DEFAULT_ROUTE_SIM_FLOOR,
) -> RoutingResult:
    """Two-stage routing (ORGANISM-SPEC.md section 6):

    1. Retrieval: embed query, take top-k cards by cosine similarity -- all
       cards when the registry has <= top_k_threshold organs, else top_k.
    2. Floor check: if the best similarity < sim_floor, skip the core entirely
       and route to UNKNOWN. Logged as a "retrieval-stage abstention", distinct
       from a core-stage UNKNOWN, so the two abstention sources can be
       reported separately in the eval harness (section 6).
    3. Decision: core.route(query, shortlisted_cards) makes the final call via
       binary-decomposed per-card matching (section 4) -- UNKNOWN is what
       happens when no shortlisted card matches, not a menu option.
    """
    n_cards = len(registry)
    k = None if n_cards <= top_k_threshold else top_k
    ranked = registry.retrieve(query, top_k=k)

    if not ranked:
        return RoutingResult(organ=None, stage="retrieval_floor", best_similarity=None)

    best_similarity = ranked[0][1]
    shortlist_names = [c.name for c, _ in ranked]

    # CORE-DECISION: routing: deterministic similarity floor answers UNKNOWN without asking the core (inventory D1)
    if best_similarity < sim_floor:
        return RoutingResult(
            organ=None,
            stage="retrieval_floor",
            best_similarity=best_similarity,
            shortlist=shortlist_names,
        )

    shortlisted_cards = [c.to_dict() for c, _ in ranked]
    decision = core.route(query, shortlisted_cards)
    return RoutingResult(
        organ=decision.organ,
        stage="core_decision",
        best_similarity=best_similarity,
        shortlist=shortlist_names,
        raw_core_output=decision.raw_output,
        ambiguous=decision.ambiguous,
        candidates=decision.candidates,
    )


@dataclass
class OrganAnswer:
    organ: str
    answer: str
    confidence: float
    verified: bool


def answer_with_organ(
    query: str,
    card: CapabilityCard,
    organ_cache: dict[str, Organ],
    core: FrozenCore,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    device: str = "cpu",
) -> OrganAnswer:
    """Step 2 of ORGANISM-SPEC.md section 7: the routed organ generates an
    answer, accepted only if its calibrated confidence clears the floor AND
    the core verifies the answer is plausibly responsive to the query. Either
    check failing means the router was wrong -- that's a routing error, not an
    organ error, and the caller (handle_query) treats it as a gap.

    A card carrying `answer_check` (Ep96: floor and check chosen by the core) uses that instead of
    `confidence_threshold` and verify().
    """
    if card.name not in organ_cache:
        calibration = (
            ConfidenceCalibration.from_dict(card.confidence_calibration)
            if card.confidence_calibration
            else None
        )
        organ_cache[card.name] = Organ(card.checkpoint, calibration=calibration, device=device)

    organ = organ_cache[card.name]
    answer = organ.generate(query)
    confidence = organ.confidence(query)
    check = card.answer_check
    if check:
        verified = confidence >= check.get("floor", 1.0) and run_check(core, check, query, answer, card.to_dict())
    else:
        # CORE-DECISION: routing: fixed confidence floor can veto the core's verify() (inventory D1)
        verified = confidence >= confidence_threshold and core.verify(query, answer, card.to_dict())
    if declines(answer):  # the organ itself gave no answer
        verified = False
    return OrganAnswer(organ=card.name, answer=answer, confidence=confidence, verified=verified)


@dataclass
class RemediationRound:
    round_number: int
    remediation: Optional[Remediation]  # None if the core's diagnosis was malformed
    raw_diagnosis_output: str
    gate: GateResult


@dataclass
class AcquisitionResult:
    registered: bool
    skill_name: Optional[str] = None
    gate: Optional[GateResult] = None
    amplify_survival_rate: Optional[float] = None
    # Which amplify() mode produced the training data (ORGANISM-SPEC.md
    # section 4's mode x skill matrix is a first-class reported result).
    amplify_mode: Optional[str] = None
    amplify_synthesis_attempts: int = 0
    reason: Optional[str] = None
    remediation_rounds: list[RemediationRound] = field(default_factory=list)
    # Populated only on success -- the exact data (amplified pool + the
    # user's own seeds, see run_acquisition_loop's train/val split) the
    # organ was trained/validated on, so a caller (e.g. the eval harness's
    # Baseline B) can fine-tune a LoRA comparison model on IDENTICAL data
    # rather than a different sample, keeping the two conditions
    # apples-to-apples.
    train_examples: list[Example] = field(default_factory=list)
    val_examples: list[Example] = field(default_factory=list)


def _register_new_organ(
    core: FrozenCore,
    registry: Registry,
    skill_name: str,
    seeds: list[Example],
    val_pairs: list[tuple[str, str]],
    train_examples: list[Example],
    train_result,
    gate_result: GateResult,
    survival_rate: float,
    device: str,
    logger: Optional[SessionLogger],
    describe_fn=None,
) -> None:
    organ = Organ(train_result.checkpoint_path, device=device)
    calibration = calibrate_confidence(organ, val_pairs)
    # describe_fn(core, seeds, skill_name) -> str is an opt-in hook (Ep88 card self-check); None = unchanged behaviour
    description = describe_fn(core, seeds, skill_name) if describe_fn is not None else core.describe_skill(seeds)
    maybe_log(logger, "card_description", description=description)

    checkpoint_path = Path(train_result.checkpoint_path).resolve()
    try:
        checkpoint_str = str(checkpoint_path.relative_to(Path.cwd())).replace("\\", "/")
    except ValueError:
        checkpoint_str = str(checkpoint_path).replace("\\", "/")

    card = CapabilityCard(
        name=skill_name,
        description=description,
        example_queries=[e.query for e in seeds[:3]],
        io_format="input: plain text instruction; output: transformed string only",
        checkpoint=checkpoint_str,
        seed_accuracy=gate_result.seed_accuracy,
        val_accuracy=gate_result.val_accuracy,
        confidence_calibration=calibration.to_dict(),
        n_train=len(train_examples),
        amplify_survival_rate=survival_rate,
    )
    registry.add(card)
    maybe_log(logger, "registered", skill_name=skill_name)


@dataclass
class _DispatchLoopOutcome:
    """Return shape for _run_frequency_dispatch_remediation. `result` is
    the acquisition's TERMINAL outcome (pass, NEEDS_MANUAL_REVIEW stop, or
    dispatch-round cap hit) -- if set, run_acquisition_loop returns it
    immediately. `result=None` means dispatch had nothing to act on this
    round (no val failures, or nothing recurring) -- the loop falls through
    to the existing core-diagnosis remediation path using the (possibly
    dispatch-updated, if earlier dispatch rounds this call already merged
    and retrained) gate_result/train_examples/train_result carried here."""

    result: Optional["AcquisitionResult"]
    gate_result: GateResult
    train_examples: list[Example]
    train_result: object


def _run_frequency_dispatch_remediation(
    core: FrozenCore,
    registry: Registry,
    skill_name: str,
    seeds: list[Example],
    val_examples: list[Example],
    val_pairs: list[tuple[str, str]],
    tokenizer: ByteTokenizer,
    train_config,
    checkpoint_dir: Path,
    device: str,
    gate_fn: Callable[..., GateResult],
    gate_result: GateResult,
    train_examples: list[Example],
    train_result,
    survival_rate: Optional[float],
    amplify_mode: Optional[str],
    amplify_synthesis_attempts: int,
    remediation_rounds: list["RemediationRound"],
    round_number: int,
    max_dispatch_rounds: int,
    logger: Optional[SessionLogger],
) -> _DispatchLoopOutcome:
    """The dispatch-driven half of gate-failure remediation (organism/loop/
    remediation_dispatch.py's dispatch_remediation), tried once per call to
    run_acquisition_loop's round loop, BEFORE the existing core-diagnosis
    path (diagnose_gate_failure / Remediation enum) gets a turn -- see that
    function's enable_frequency_dispatch docstring for why the two systems
    don't overlap (dispatch only ever speaks to FREQUENCY_BIAS-shaped
    val failures; everything else is silence, not a wrong answer).

    `pool_frequency_audit.py`'s RECURRENCE_THRESHOLD (>=2 DISTINCT
    occurrences of the identical (field,action,expected,got) pattern, so a
    single random misfire never gets acted on) was built for a multi-seed
    GPU sweep, where "occurrence" meant "independently-initialized model
    replica". A single run_acquisition_loop call trains ONE model per
    round, so there is no second replica to compare against here. The
    generalization used instead: tag every (query, expected, got) failure
    from THIS round's gate with its own position in the failure list as an
    "occurrence" id (`str(i)`, enumerate order) -- see pool_frequency_audit.
    audit_pool_frequency's own docstring, "seed may be any hashable". A
    pattern only clears the recurrence bar here if it shows up on >=2
    DIFFERENT val queries within this one round, which is if anything
    STRONGER evidence of a systematic (not one-off) confusion than the
    original cross-replica reading, since it is the SAME model
    reproducing the identical mistake on independent inputs.

    Occurrences are POOLED ACROSS every dispatch_round reached so far in
    this call, not reset each round (changed 2026-09-27, per Episodes
    54/55/56's real-GPU-validated finding: on all 4 seeds tested,
    `resource` `product`->`production` -- a second already-validated
    `never_trained_value_gap` cell, invisible to any single round alone --
    only clears the recurrence bar once round 1's and round 2's failures
    are pooled together, and a real dispatcher then correctly auto-applies
    it). Each occurrence is tagged uniquely by (dispatch_round, position),
    e.g. `"r0_3"`, never reused across rounds -- this is what makes the
    SAME `>=2 distinct tags` bar cover both shapes of recurrence at once:
    two occurrences within one round already had distinct position tags
    (unchanged from the original single-round scheme), and one occurrence
    each in two different rounds now also gets two distinct tags.
    RECURRENCE_THRESHOLD, audit_pool_frequency, and
    _MECHANISM_VALIDATION_REGISTRY are completely unchanged -- only what
    this caller pools and tags before calling those functions.

    On each iteration: diagnose via dispatch_remediation; an empty
    `dispatched` list (nothing recurring, or no val failures at all)
    returns with `result=None` so the caller falls through to the existing
    core-diagnosis path. Otherwise (changed 2026-09-18, per explicit
    direction -- see Episode 52, FINDINGS.md, for the real-data diagnosis
    that motivated this): `auto_applied()` cells merge and dispatch
    independently of any co-occurring `needs_manual_review()` cells in the
    SAME round -- a validated mechanism's fix does not become less correct
    because an unrelated, unvalidated cell was also diagnosed this round.
    `needs_manual_review()` stops the round TERMINALLY only when
    `auto_applied()` is empty, i.e. there is nothing else this round can
    act on (still never falls back to core-diagnosis -- the whole point of
    the registry gating dispatch_remediation is that an unvalidated
    mechanism is never silently routed around; a co-occurring
    manual-review cell that DIDN'T block the round is logged via
    `dispatch_manual_review_deferred`, never silently dropped). Under the
    OLD policy, any manual-review cell blocked the entire round including
    already-validated cells -- confirmed (Episode 52) to be the actual
    reason a real seed (Episode 50's seed 0) never reached a second round
    at all, not insufficient recurrence evidence.

    A nonempty `auto_applied()` merges the new examples into the pool and
    CONTINUES training the just-trained model (reloaded from its own best
    checkpoint via load_checkpoint_model -- never a fresh TinyLM init) on
    the expanded pool -- the sequential fine-tune pattern FINDINGS.md's
    standing rule requires (Episodes 25/32/38: flat-merging a fresh init
    causes real training-dynamics interference, confirmed twice, not
    noise) -- then re-gates with the SAME `gate_fn` the caller configured
    (not hardcoded to check_registration_gate, since any real caller of
    this path needs a JSON-aware comparator for agent_scope-shaped
    answers, exactly the schema pool_frequency_audit.py is itself scoped
    to). Passing registers and returns immediately; still failing loops
    again, up to `max_dispatch_rounds` real retrain attempts, after which
    the cap is logged and the acquisition stops (terminal, not a silent
    fall-through -- an unresolved recurring failure after several
    validated fixes needs a human look, not another remediation system
    guessing blind).
    """
    dispatch_round = 0
    # Pooled across every dispatch_round reached so far in THIS seed's
    # lifecycle (changed 2026-09-27, per Episodes 54/56's real-GPU-validated
    # finding: a mechanism recurring once each in round 1 and round 2 --
    # e.g. `product`/`production`, confirmed auto-appliable on all 4 tested
    # seeds -- is invisible to a single round's own evidence alone, the same
    # way cross-seed recurrence was invisible to any one seed's own list).
    # Each occurrence is tagged uniquely by (dispatch_round, position), never
    # just position -- this is what makes a single `>=2 distinct tags` bar
    # correctly cover BOTH within-round recurrence (two occurrences in the
    # SAME round already had different position tags, unchanged from the
    # original scheme) AND cross-round recurrence (one occurrence each in
    # two DIFFERENT rounds now also gets two distinct tags), with no change
    # to RECURRENCE_THRESHOLD, audit_pool_frequency, or
    # _MECHANISM_VALIDATION_REGISTRY -- only what this caller pools and
    # tags before handing it to those unchanged functions.
    accumulated_failures: list[tuple[str, str, str, str]] = []
    while dispatch_round < max_dispatch_rounds:
        this_round_failures = [
            (query, expected, got, f"r{dispatch_round}_{i}")
            for i, (query, expected, got) in enumerate(gate_result.failed_val_examples)
        ]
        if not this_round_failures:
            return _DispatchLoopOutcome(None, gate_result, train_examples, train_result)
        accumulated_failures = accumulated_failures + this_round_failures

        report = dispatch_remediation(skill_name, train_examples, accumulated_failures)
        for d in report.dispatched:
            maybe_log(
                logger,
                "dispatch_decision",
                round=round_number,
                dispatch_round=dispatch_round,
                mechanism=d.mechanism,
                outcome=d.outcome.value,
                validated=d.validated,
                validated_by=d.validated_by,
                cell_field=d.cell.field,
                cell_action=d.cell.action,
                cell_expected=d.cell.expected,
                cell_got=d.cell.got,
                cell_seeds=d.cell.seeds,
                cell_expected_total_occurrences=d.cell.expected_total_occurrences,
                cell_got_total_occurrences=d.cell.got_total_occurrences,
                cell_frequency_direction=d.cell.frequency_direction,
            )

        if not report.dispatched:
            return _DispatchLoopOutcome(None, gate_result, train_examples, train_result)

        # Policy (changed 2026-09-18, per explicit direction): a validated
        # cell's fix is independently correct regardless of what else is
        # diagnosed the same round -- co-occurrence with an unvalidated cell
        # doesn't make synthesize_targeted_examples's checks (no duplicates,
        # no val leakage, cell count strictly increases) any less true. The
        # OLD policy let ANY needs-manual-review cell block merging even an
        # already-validated cell, which was the actual reason seed 0 never
        # reached a second round in Episode 50's real GPU run (Episode 52,
        # FINDINGS.md: ttl_numeric_confusion, unvalidated, co-occurred with
        # the already-validated metric/metrics fix and blocked both). The
        # NEW policy: merge and dispatch every auto-appliable cell this
        # round regardless of co-occurring manual-review cells; only stop
        # terminally when there is nothing auto-appliable left to act on.
        # Manual-review cells are still fully diagnosed and logged above
        # (the per-`d` loop runs before this branch, unconditionally) --
        # never silently dropped, per this module's own standing rule
        # (remediation_dispatch.py's docstring) -- they simply no longer
        # block a DIFFERENT, already-validated cell's own fix.
        auto_applied = report.auto_applied()
        manual_review = report.needs_manual_review()

        if not auto_applied:
            d = manual_review[0]
            reason = (
                f"NEEDS_MANUAL_REVIEW: mechanism={d.mechanism!r} has no validated remediation "
                f"({d.validated_by}) -- cell field={d.cell.field!r} action={d.cell.action!r} "
                f"expected={d.cell.expected!r} got={d.cell.got!r} "
                f"(expected_total_occurrences={d.cell.expected_total_occurrences}, "
                f"got_total_occurrences={d.cell.got_total_occurrences}, "
                f"frequency_direction={d.cell.frequency_direction!r}) -- stopping rather than "
                "guessing or falling back to another remedy"
            )
            maybe_log(
                logger, "dispatch_stopped_manual_review", round=round_number,
                dispatch_round=dispatch_round, mechanism=d.mechanism, reason=reason,
            )
            return _DispatchLoopOutcome(
                AcquisitionResult(
                    registered=False,
                    gate=gate_result,
                    amplify_survival_rate=survival_rate,
                    amplify_mode=amplify_mode,
                    amplify_synthesis_attempts=amplify_synthesis_attempts,
                    reason=reason,
                    remediation_rounds=remediation_rounds,
                ),
                gate_result, train_examples, train_result,
            )

        if manual_review:
            maybe_log(
                logger, "dispatch_manual_review_deferred", round=round_number,
                dispatch_round=dispatch_round,
                mechanisms=[d.mechanism for d in manual_review],
                reason=(
                    f"{len(manual_review)} cell(s) need manual review this round but did NOT "
                    "block merging -- proceeding with the co-occurring validated cell(s) "
                    f"({[d.mechanism for d in auto_applied]}) instead"
                ),
            )

        seen_queries = {e.query for e in train_examples}
        new_examples = []
        for d in auto_applied:
            for ex in d.synthesis.examples:
                if ex["query"] not in seen_queries:
                    new_examples.append(Example(query=ex["query"], answer=ex["answer"]))
                    seen_queries.add(ex["query"])

        dispatch_round += 1
        merged_train_examples = train_examples + new_examples
        maybe_log(
            logger,
            "dispatch_merge",
            round=round_number,
            dispatch_round=dispatch_round,
            mechanisms=[d.mechanism for d in auto_applied],
            n_before=len(train_examples),
            n_new=len(new_examples),
            n_after=len(merged_train_examples),
        )

        dispatch_model = load_checkpoint_model(train_result.checkpoint_path, device)
        dispatch_checkpoint_dir = Path(checkpoint_dir) / f"dispatch_round{dispatch_round}"
        merged_train_pairs = [(e.query, e.answer) for e in merged_train_examples]
        dispatch_train_result = train(
            dispatch_model, tokenizer, merged_train_pairs, val_pairs, train_config,
            dispatch_checkpoint_dir, device=device,
        )
        maybe_log(
            logger,
            "train_result",
            round=round_number,
            dispatch_round=dispatch_round,
            epochs=dispatch_train_result.epochs_trained,
            steps=dispatch_train_result.steps_trained,
            wall_clock_seconds=dispatch_train_result.wall_clock_seconds,
            best_val_loss=dispatch_train_result.best_val_loss,
        )

        dispatch_gate_result = gate_fn(dispatch_model, tokenizer, seeds, val_examples, device)
        maybe_log(
            logger,
            "gate_result",
            round=round_number,
            dispatch_round=dispatch_round,
            passed=dispatch_gate_result.passed,
            seed_accuracy=dispatch_gate_result.seed_accuracy,
            val_accuracy=dispatch_gate_result.val_accuracy,
        )
        maybe_log(
            logger,
            "gate_failures",
            round=round_number,
            dispatch_round=dispatch_round,
            failed_seed_examples=[list(x) for x in dispatch_gate_result.failed_seed_examples],
            failed_val_examples=[list(x) for x in dispatch_gate_result.failed_val_examples],
        )

        if dispatch_gate_result.passed:
            _register_new_organ(
                core, registry, skill_name, seeds, val_pairs, merged_train_examples,
                dispatch_train_result, dispatch_gate_result,
                survival_rate if survival_rate is not None else 0.0,
                device, logger,
            )
            return _DispatchLoopOutcome(
                AcquisitionResult(
                    registered=True,
                    skill_name=skill_name,
                    gate=dispatch_gate_result,
                    amplify_survival_rate=survival_rate,
                    amplify_mode=amplify_mode,
                    amplify_synthesis_attempts=amplify_synthesis_attempts,
                    remediation_rounds=remediation_rounds,
                    train_examples=merged_train_examples,
                    val_examples=val_examples,
                ),
                dispatch_gate_result, merged_train_examples, dispatch_train_result,
            )

        gate_result = dispatch_gate_result
        train_examples = merged_train_examples
        train_result = dispatch_train_result
        # loop again -- re-diagnose against the freshly re-gated failures,
        # up to max_dispatch_rounds real retrain attempts total.

    maybe_log(
        logger, "dispatch_cap_hit", round=round_number, max_dispatch_rounds=max_dispatch_rounds,
    )
    return _DispatchLoopOutcome(
        AcquisitionResult(
            registered=False,
            gate=gate_result,
            amplify_survival_rate=survival_rate,
            amplify_mode=amplify_mode,
            amplify_synthesis_attempts=amplify_synthesis_attempts,
            reason=(
                f"exhausted {max_dispatch_rounds} frequency-dispatch auto-remediation round(s) "
                "without passing the gate -- a diagnosed mechanism kept recurring after its "
                "validated fix was applied; stopping rather than looping indefinitely"
            ),
            remediation_rounds=remediation_rounds,
        ),
        gate_result, train_examples, train_result,
    )


def run_acquisition_loop(
    core: FrozenCore,
    registry: Registry,
    organ_config_path: str,
    train_config_path: str,
    checkpoints_root: str | Path = DEFAULT_CHECKPOINTS_ROOT,
    min_seeds: int = DEFAULT_MIN_SEEDS,
    n_amplify_target: int = DEFAULT_AMPLIFY_N_TARGET,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    max_remediation_rounds: int = DEFAULT_MAX_REMEDIATION_ROUNDS,
    device: str = "cpu",
    logger: Optional[SessionLogger] = None,
    seeds: Optional[list[Example]] = None,
    skill_name: Optional[str] = None,
    auto_confirm_amplify: bool = False,
    field_schema: Optional[dict[str, dict]] = None,
    gate_fn: Optional[Callable[..., GateResult]] = None,
    initial_examples: Optional[list[Example]] = None,
    examples_snapshot_path: Optional[str | Path] = None,
    enable_frequency_dispatch: bool = False,
    max_dispatch_rounds: int = DEFAULT_MAX_DISPATCH_ROUNDS,
    val_examples_path: Optional[str | Path] = None,
    min_dispatch_pool_size: int = MIN_DISPATCH_POOL_SIZE,
    train_supervisor_factory: Optional[Callable[[int, int], Callable[[list[dict]], str]]] = None,
    supervisor_train_kwargs: Optional[dict] = None,
    diagnosis_shuffle_seed: Optional[str] = None,
) -> AcquisitionResult:
    """Steps 4-7 of ORGANISM-SPEC.md section 7: elicit seeds -> amplify (with
    the user confirm/correct flow) -> [train -> gate check -> on failure,
    core-driven diagnosis + remediation, up to max_remediation_rounds] ->
    hot-register on pass.

    Failure is always graceful (a returned `AcquisitionResult(registered=False,
    reason=...)`), never a raised exception, since a gap the system can't yet
    fill is an expected outcome, not a bug.

    Diagnosis (section 7 step 7) is constrained classification over the
    gate's concrete failure evidence, not free-form verbal explanation --
    see loop/diagnosis.py. Division of labor is [LOCKED]: the gate's pass/fail
    verdict is deterministic and final; the core only ever picks a
    remediation strategy, never re-interprets the verdict itself.

    `seeds`/`skill_name`/`auto_confirm_amplify` let a non-interactive caller
    (the Phase 4 eval harness, driving 24+ acquisitions unattended) supply
    seeds and a skill name directly and skip the confirm-or-correct prompt,
    bypassing loop/elicitation.py's stdin prompts entirely. `organism chat`
    keeps using the interactive defaults (seeds=None, skill_name=None,
    auto_confirm_amplify=False).

    `field_schema` is an explicit per-JSON-key declaration of the skill's
    answer structure, alternative to letting `core.amplify()` infer it from
    seed repeat-statistics. Same shape as `FrozenCore.amplify()`'s own
    `field_schema` (and the agent_scope skill's `AGENT_SCOPE_FIELD_SCHEMA`
    in agent_scope_test.py is a worked example). When provided, this is
    forwarded to EVERY `core.amplify()` call this function (or its
    remediation helpers) makes -- the initial amplification, the
    RULE_MISINFERRED auto-confirm re-amplification, and every
    `_reamplify_and_merge` call from DATA_INSUFFICIENT / CAPACITY_INSUFFICIENT
    (low-data sub-case) / COMPOSITIONAL (low-data sub-case) remediation
    branches. Without it, the inference path silently reproduces the
    copy-drift bugs (agent_scope's `access` misclassification, hyphen/space
    tolerance masking) that the explicit-schema fix targets. Defaults to
    None so existing callers that don't declare a schema are unchanged.

    `gate_fn` is the comparator used for the registration gate, same
    signature/return type as `organism.loop.gate.check_registration_gate`
    (which remains the default -- [LOCKED], byte-exact `pred == answer`).
    A skill whose answers are semantically equivalent under a non-byte-exact
    comparison (e.g. agent_scope's flat-JSON answers, where key order or
    incidental whitespace must not fail an otherwise-correct organ) can pass
    a JSON-aware (or otherwise skill-appropriate) equivalent instead --
    `check_registration_gate` itself is never modified; this parameter lets
    a caller substitute a compatible callable without touching the locked
    file. Defaults to `check_registration_gate` so every existing caller's
    behavior is unchanged.

    `initial_examples`, if given, SKIPS the initial `core.amplify()`/
    `amplify_with_confirmation()` call entirely and starts the round loop
    directly with this pool -- recovery from a previously-persisted
    `examples_snapshot_path` (see `load_examples_snapshot`) after a crashed
    or disconnected run, so amplification work already done isn't
    regenerated from scratch. `rule` has no prior value to resume in this
    case (only the examples were persisted, not the inferred rule text), so
    it's left `None`; a later RULE_MISINFERRED/DATA_INSUFFICIENT remediation
    that needs it simply re-infers fresh via `core.amplify()`'s own
    `rule_override=None` path -- the same safe fallback already used when a
    diagnosis is unreliable. Defaults to `None` (the existing fresh-amplify
    behavior) so no existing caller is affected.

    `examples_snapshot_path`, if given, persists the actual accumulated
    query/answer pairs (not just counts) to this path every time `examples`
    changes -- see `_snapshot_examples`'s docstring for the incident that
    motivated this. Defaults to `None` (no snapshot written) so no existing
    caller's behavior or disk usage changes.

    `enable_frequency_dispatch`, if True, tries `dispatch_remediation`
    (organism/loop/remediation_dispatch.py) FIRST on every gate failure --
    but only once the amplified pool has reached `min_dispatch_pool_size`
    (MIN_DISPATCH_POOL_SIZE; below it dispatch is skipped and the loop
    re-amplifies unconditionally, see that constant's comment) --
    before the existing core-diagnosis path (`diagnose_gate_failure` /
    `Remediation` enum) gets a turn -- see `_run_frequency_dispatch_
    remediation`'s docstring for the full decision flow (auto-apply a
    validated mechanism's synthesized examples and continue training
    sequentially / stop and surface an unvalidated mechanism's diagnosis /
    fall through to core-diagnosis when nothing recurs). Defaults to
    `False` so every existing caller is completely unaffected -- this is
    NOT a safe default to flip on generally: `dispatch_remediation` (via
    `pool_frequency_audit.audit_pool_frequency`) is deliberately scoped to
    agent_scope's own flat-JSON field schema (see that module's docstring)
    and will likely raise for a skill whose answers aren't JSON in that
    shape. Only enable this for a skill matching that schema, normally
    paired with a JSON-aware `gate_fn` (the dispatch path re-gates with
    whatever `gate_fn` the caller supplied, never hardcoded to
    `check_registration_gate`'s byte-exact comparison).

    `max_dispatch_rounds` caps how many real retrain-and-regate cycles the
    frequency-dispatch path may spend auto-applying validated fixes for a
    mechanism that keeps recurring, independent of `max_remediation_rounds`
    (the existing core-diagnosis round budget) -- see
    `DEFAULT_MAX_DISPATCH_ROUNDS`'s own comment. Only meaningful when
    `enable_frequency_dispatch=True`.
    """
    if seeds is None:
        seeds = elicitation.collect_seed_examples(min_k=min_seeds)
    maybe_log(logger, "seeds_collected", n=len(seeds), queries=[e.query for e in seeds])

    # Resolved here (not as a def-time default) so `monkeypatch.setattr(
    # orchestrator, "check_registration_gate", ...)` -- the pattern every
    # existing test in test_orchestrator.py already uses -- keeps working:
    # a def-time default `gate_fn=check_registration_gate` would capture the
    # original function object once at import time and never see a patch
    # applied afterward.
    if gate_fn is None:
        gate_fn = check_registration_gate

    if initial_examples is not None:
        maybe_log(logger, "resumed_from_snapshot", n=len(initial_examples))
        rule = None
        examples = list(initial_examples)
        survival_rate = None
        amplify_mode = "resumed"
        amplify_synthesis_attempts = 0
    else:
        if auto_confirm_amplify:
            result = core.amplify(seeds, n_target=n_amplify_target, field_schema=field_schema)
            outcome = amplifier.AmplificationOutcome(result=result, confirmed=True, attempts=1)
        else:
            outcome = amplifier.amplify_with_confirmation(
                core, seeds, n_target=n_amplify_target, field_schema=field_schema,
            )
        maybe_log(
            logger,
            "amplify_outcome",
            confirmed=outcome.confirmed,
            attempts=outcome.attempts,
            survival_rate=outcome.result.survival_rate if outcome.result else None,
            mode=outcome.result.mode if outcome.result else None,
            synthesis_attempts=outcome.result.synthesis_attempts if outcome.result else None,
            # Per-batch diagnostic: which batches produced zero usable examples
            # and why (truncation vs. no-usable-pairs) -- see
            # FrozenCore._classify_empty_batch_reason. Empty list means every
            # batch produced at least one example.
            batch_failures=outcome.result.batch_failures if outcome.result else None,
        )
        if outcome.result is None:
            return AcquisitionResult(registered=False, reason="amplification rejected twice by user")

        rule = outcome.result.rule
        examples = outcome.result.examples
        survival_rate = outcome.result.survival_rate
        amplify_mode = outcome.result.mode
        amplify_synthesis_attempts = outcome.result.synthesis_attempts

    _snapshot_examples(examples, examples_snapshot_path)
    current_organ_config_path = organ_config_path
    if skill_name is None:
        skill_name = elicitation.collect_skill_name()
    remediation_rounds: list[RemediationRound] = []
    gate_result: Optional[GateResult] = None

    # Frozen val split (opt-in via `val_examples_path`). The default split
    # below is positional (`examples[split_idx:]`), so val_examples changes
    # every round as the pool grows and every run as amplify() regenerates
    # -- Episode 66's 53 vs Ep59's 62 val failures had ZERO queries in
    # common, making row-by-row regression checks impossible. With a path:
    # if the file exists it IS the val set (identical across rounds and
    # runs); if not, round 1's positional split is written to it and then
    # frozen. Train is always the pool minus the frozen val queries.
    frozen_val: Optional[list[Example]] = None
    frozen_val_queries: set[str] = set()
    if val_examples_path is not None and Path(val_examples_path).exists():
        frozen_val = load_examples_snapshot(val_examples_path)
        frozen_val_queries = {e.query for e in frozen_val}

    for round_number in range(1, max_remediation_rounds + 1):
        if frozen_val is not None:
            train_examples = [e for e in examples if e.query not in frozen_val_queries]
            val_examples = list(frozen_val)
        else:
            split_idx = max(1, int(len(examples) * (1 - val_fraction)))
            train_examples, val_examples = examples[:split_idx], examples[split_idx:]
        # amplify()'s dedup (organism/core/frozen_core.py's `seen_queries`)
        # guarantees no amplified example reproduces a seed's query text --
        # but that guarantee is per-amplify-call, not enforced against an
        # arbitrary resumed/reused pool (e.g. a static snapshot from a
        # different session). A coincidental duplicate landing in
        # `val_examples` would leak straight into the gate's own held-out
        # eval set the moment seeds are merged into train below, so any
        # such duplicate is dropped from val first (verified: 2 of 31 real
        # agent_scope seeds hit exactly this case against the
        # 2026-08-15 pool snapshot -- see FINDINGS.md Episode 18's
        # hand-verification test).
        seed_queries = {e.query for e in seeds}
        val_examples = [e for e in val_examples if e.query not in seed_queries]
        if not val_examples:
            return AcquisitionResult(
                registered=False,
                reason="not enough amplified data for a held-out val split",
                remediation_rounds=remediation_rounds,
            )
        if val_examples_path is not None and frozen_val is None:
            _snapshot_examples(val_examples, val_examples_path)
            frozen_val = list(val_examples)
            frozen_val_queries = {e.query for e in frozen_val}
            train_examples = [e for e in examples if e.query not in frozen_val_queries]
        maybe_log(
            logger,
            "val_split",
            round=round_number,
            n_val=len(val_examples),
            frozen=val_examples_path is not None,
            val_queries_sha256=hashlib.sha256(
                "\n".join(sorted(e.query for e in val_examples)).encode("utf-8")
            ).hexdigest(),
        )

        tokenizer = ByteTokenizer()
        organ_config = TinyLMConfig.from_yaml(current_organ_config_path)
        train_config = TrainConfig.from_yaml(train_config_path)
        # Must happen BEFORE model construction, not just before train()'s
        # own internal call -- TinyLM's __init__ draws its initial weights
        # from the global torch RNG immediately below, so seeding any later
        # (as this loop used to, relying solely on train()'s internal
        # torch.manual_seed(config.seed)) never actually controlled
        # initialization. See organism.organs.trainer.seed_everything's
        # docstring for the real experiment that surfaced this.
        seed_everything(train_config.seed)
        model = TinyLM(organ_config)

        checkpoint_dir = Path(checkpoints_root) / skill_name
        # Seed examples are structurally excluded from `examples` --
        # amplify()'s own dedup seeds `seen_queries` with the literal seed
        # queries (organism/core/frozen_core.py) so no amplified example can
        # ever reproduce one -- meaning without this, seeds get ZERO
        # training exposure even though check_registration_gate's
        # seed_accuracy is measured directly against these same seeds (see
        # FINDINGS.md Episode 18). Merge into the TRAIN split only, never
        # val (that would leak the gate's own held-out eval set).
        train_examples = train_examples + seeds
        train_pairs = [(e.query, e.answer) for e in train_examples]
        val_pairs = [(e.query, e.answer) for e in val_examples]
        # Ep80 (default off): `train_supervisor_factory(round, planned_epochs)` replaces the
        # patience early stop with a continue/stop/extend callback; everything else in this
        # loop is unchanged. `supervisor_train_kwargs` = train()'s supervise_every_evals /
        # hard_max_epochs / extend_epochs.
        supervisor_kwargs = {}
        if train_supervisor_factory is not None:
            supervisor_kwargs = dict(supervisor=train_supervisor_factory(round_number, train_config.max_epochs),
                                     **(supervisor_train_kwargs or {}))
        train_result = train(
            model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device=device,
            **supervisor_kwargs,
        )
        maybe_log(
            logger,
            "train_result",
            round=round_number,
            stop_reason=train_result.stop_reason,
            supervisor_log=train_result.supervisor_log,
            organ_config=current_organ_config_path,
            epochs=train_result.epochs_trained,
            steps=train_result.steps_trained,
            wall_clock_seconds=train_result.wall_clock_seconds,
            best_val_loss=train_result.best_val_loss,
        )

        gate_result = gate_fn(model, tokenizer, seeds, val_examples, device)
        maybe_log(
            logger,
            "gate_result",
            round=round_number,
            passed=gate_result.passed,
            seed_accuracy=gate_result.seed_accuracy,
            val_accuracy=gate_result.val_accuracy,
        )
        maybe_log(
            logger,
            "gate_failures",
            round=round_number,
            failed_seed_examples=[list(x) for x in gate_result.failed_seed_examples],
            failed_val_examples=[list(x) for x in gate_result.failed_val_examples],
        )

        if gate_result.passed:
            _register_new_organ(
                core, registry, skill_name, seeds, val_pairs, train_examples,
                train_result, gate_result,
                # CapabilityCard.amplify_survival_rate is declared `float`,
                # not Optional -- survival_rate is only None on a resumed
                # run whose current pool came entirely from a prior
                # snapshot with no fresh amplify_outcome this session; 0.0
                # documents "not measured this run" rather than leaking None
                # into a field every other caller populates with a real rate.
                survival_rate if survival_rate is not None else 0.0,
                device, logger,
            )
            return AcquisitionResult(
                registered=True,
                skill_name=skill_name,
                gate=gate_result,
                amplify_survival_rate=survival_rate,
                amplify_mode=amplify_mode,
                amplify_synthesis_attempts=amplify_synthesis_attempts,
                remediation_rounds=remediation_rounds,
                train_examples=train_examples,
                val_examples=val_examples,
            )

        dispatch_skipped_small_pool = (
            enable_frequency_dispatch and len(examples) < min_dispatch_pool_size
        )
        if dispatch_skipped_small_pool:
            maybe_log(
                logger, "dispatch_skipped_small_pool", round=round_number,
                pool_size=len(examples), min_dispatch_pool_size=min_dispatch_pool_size,
            )
        # CORE-DECISION: remediation: deterministic frequency dispatch acts before the core is consulted (inventory D4)
        if enable_frequency_dispatch and not dispatch_skipped_small_pool:
            dispatch_outcome = _run_frequency_dispatch_remediation(
                core, registry, skill_name, seeds, val_examples, val_pairs, tokenizer,
                train_config, checkpoint_dir, device, gate_fn,
                gate_result, train_examples, train_result,
                survival_rate, amplify_mode, amplify_synthesis_attempts,
                remediation_rounds, round_number, max_dispatch_rounds, logger,
            )
            gate_result = dispatch_outcome.gate_result
            train_examples = dispatch_outcome.train_examples
            train_result = dispatch_outcome.train_result
            if dispatch_outcome.result is not None:
                return dispatch_outcome.result
            # else: dispatch had nothing to act on this round (no val
            # failures recurring, or none at all) -- fall through to the
            # existing core-diagnosis path below, unchanged.

        if round_number == max_remediation_rounds:
            break  # no rounds left to spend on a diagnosis; report exhaustion below

        # CORE-DECISION: remediation: forced re-amplify on pool size; core diagnosis skipped (inventory D4)
        if dispatch_skipped_small_pool:
            # Unconditional escalation on direct evidence (pool size), same
            # principle as `_remediation_retry_target`: neither the
            # classifier's cells nor the core's verbal diagnosis is consulted.
            remediation_rounds.append(
                RemediationRound(
                    round_number, Remediation.DATA_INSUFFICIENT,
                    f"forced: pool {len(examples)} < min_dispatch_pool_size {min_dispatch_pool_size}",
                    gate_result,
                )
            )
            examples, survival_rate, amplify_mode, amplify_synthesis_attempts = _reamplify_and_merge(
                core, seeds, rule, n_amplify_target, examples, field_schema=field_schema,
                logger=logger,
            )
            _snapshot_examples(examples, examples_snapshot_path)
            continue

        diagnosis = diagnose_gate_failure(
            core, rule or "(unknown -- resumed from a prior run's persisted example pool)", gate_result,
            shuffle_options=diagnosis_shuffle_seed is not None,
            shuffle_seed=diagnosis_shuffle_seed,
            call_index=round_number,
        )
        maybe_log(
            logger,
            "diagnosis",
            round=round_number,
            remediation=diagnosis.remediation.value if diagnosis.remediation else None,
            raw_output=diagnosis.raw_output,
            option_order=list(diagnosis.option_order) if diagnosis.option_order else None,
            displayed_letter=diagnosis.displayed_letter,
        )
        remediation_rounds.append(
            RemediationRound(round_number, diagnosis.remediation, diagnosis.raw_output, gate_result)
        )

        # CORE-DECISION: remediation: malformed core output -> give up, decided by code (inventory D4)
        if diagnosis.remediation is None:
            return AcquisitionResult(
                registered=False,
                gate=gate_result,
                amplify_survival_rate=survival_rate,
                amplify_mode=amplify_mode,
                amplify_synthesis_attempts=amplify_synthesis_attempts,
                reason="core failed to diagnose the gate failure (malformed output)",
                remediation_rounds=remediation_rounds,
            )

        if diagnosis.remediation is Remediation.RULE_MISINFERRED:
            # CORE-DECISION: remediation: code reinterprets the core's 'rule misinferred' as a fresh rule-free re-amplify (inventory D4)
            if auto_confirm_amplify:
                # No interactive user is available to supply a correction
                # (unattended eval harness run) -- collect_rule_correction()
                # would block on stdin forever, or Abort immediately on a
                # non-tty stdin. Rather than fail here, discard the
                # diagnosed-as-wrong rule entirely and re-amplify PURELY
                # example-grounded (no rule_override at all, not even a
                # "corrected" one) so FrozenCore.amplify() infers a fresh
                # rule itself via _infer_rule(). This project's own
                # evidence-backed finding (see
                # docs/plans/phase4-amplify-grounding-investigation.md) is
                # that the core's own VERBAL rule restatements are
                # frequently wrong/hallucinated even when its
                # EXAMPLE-GROUNDED generation is fine (this is exactly why
                # AMPLIFY_GENERATE_SYSTEM_PROMPT treats worked examples as
                # authoritative over the rule). Routing this diagnosis
                # through any "corrected rule" -- human-supplied or
                # otherwise -- risks injecting another wrong verbal rule
                # into regeneration. The seeds are unchanged, so a fresh,
                # purely example-grounded amplify() attempt is the safer
                # autonomous policy; the deterministic gate (never the
                # core's own diagnosis text) still decides the outcome.
                new_result = core.amplify(
                    seeds, n_target=_remediation_retry_target(n_amplify_target, len(examples)),
                    field_schema=field_schema,
                )
                rule = new_result.rule
                examples = new_result.examples
                survival_rate = new_result.survival_rate
                amplify_mode = new_result.mode
                amplify_synthesis_attempts = new_result.synthesis_attempts
                _snapshot_examples(examples, examples_snapshot_path)
            else:
                correction = elicitation.collect_rule_correction()
                new_result = core.amplify(seeds, n_target=n_amplify_target, rule_override=correction)
                rule = correction
                examples = new_result.examples
                survival_rate = new_result.survival_rate
                amplify_mode = new_result.mode
                amplify_synthesis_attempts = new_result.synthesis_attempts
                _snapshot_examples(examples, examples_snapshot_path)

        elif diagnosis.remediation is Remediation.DATA_INSUFFICIENT:
            examples, survival_rate, amplify_mode, amplify_synthesis_attempts = _reamplify_and_merge(
                core, seeds, rule, n_amplify_target, examples, field_schema=field_schema,
                logger=logger,
            )
            _snapshot_examples(examples, examples_snapshot_path)

        elif diagnosis.remediation is Remediation.CAPACITY_INSUFFICIENT:
            # CORE-DECISION: remediation/sizing: core's 'capacity' overridden by pool size (inventory D2/D4)
            if len(examples) < DATA_INSUFFICIENT_RETRY_TARGET:
                # Direct evidence (few accumulated examples) contradicts the
                # core's own CAPACITY_INSUFFICIENT label -- confirmed
                # unreliable this session: a copy-heavy skill's gate failure
                # at ~19 accumulated examples was diagnosed as capacity
                # insufficiency, escalated organ size twice, and never
                # resolved (see
                # docs/plans/phase4-amplify-grounding-investigation.md).
                # Get more data first via the same action as
                # DATA_INSUFFICIENT, before trusting the capacity diagnosis
                # and spending a round escalating organ size on what may
                # really be a data problem.
                examples, survival_rate, amplify_mode, amplify_synthesis_attempts = _reamplify_and_merge(
                    core, seeds, rule, n_amplify_target, examples, field_schema=field_schema,
                    logger=logger,
                )
                _snapshot_examples(examples, examples_snapshot_path)
            else:
                next_config = _next_organ_config(current_organ_config_path)
                if next_config is None:
                    return AcquisitionResult(
                        registered=False,
                        gate=gate_result,
                        amplify_survival_rate=survival_rate,
                        amplify_mode=amplify_mode,
                        amplify_synthesis_attempts=amplify_synthesis_attempts,
                        reason=(
                            "core diagnosed insufficient capacity, but the organ is "
                            "already at the largest configured size"
                        ),
                        remediation_rounds=remediation_rounds,
                    )
                current_organ_config_path = next_config

        elif diagnosis.remediation is Remediation.COMPOSITIONAL:
            # CORE-DECISION: remediation: core's 'compositional' overridden by pool size (inventory D4)
            if len(examples) < DATA_INSUFFICIENT_RETRY_TARGET:
                # Same unreliability pattern confirmed for RULE_MISINFERRED and
                # CAPACITY_INSUFFICIENT: a COMPOSITIONAL diagnosis reached at
                # round 1 on very little data (observed: 6.9% survival_rate,
                # genuinely malformed generated structure, e.g.
                # "<zog=flim=;flim=;quib=b=uib=>") is far more likely a
                # low-data artifact than a genuine multi-rule signal -- the
                # core hasn't seen enough clean examples yet to even describe
                # the pattern coherently, let alone conclude it's compound.
                # Get more data first, same action as DATA_INSUFFICIENT, and
                # only trust a COMPOSITIONAL diagnosis once there's already
                # substantial data and it's STILL reached (see
                # docs/plans/phase4-amplify-grounding-investigation.md).
                examples, survival_rate, amplify_mode, amplify_synthesis_attempts = _reamplify_and_merge(
                    core, seeds, rule, n_amplify_target, examples, field_schema=field_schema,
                    logger=logger,
                )
                _snapshot_examples(examples, examples_snapshot_path)
            else:
                elicitation.notify_compositional_diagnosis(rule)
                return AcquisitionResult(
                    registered=False,
                    gate=gate_result,
                    amplify_survival_rate=survival_rate,
                    amplify_mode=amplify_mode,
                    amplify_synthesis_attempts=amplify_synthesis_attempts,
                    reason=(
                        "core diagnosed this skill as compositional (multiple rules "
                        "combined) -- teach each part as a separate skill"
                    ),
                    remediation_rounds=remediation_rounds,
                )

    return AcquisitionResult(
        registered=False,
        gate=gate_result,
        amplify_survival_rate=survival_rate,
        amplify_mode=amplify_mode,
        amplify_synthesis_attempts=amplify_synthesis_attempts,
        reason=(
            f"exhausted {max_remediation_rounds} remediation rounds without passing the "
            f"gate (last attempt: seed_accuracy={gate_result.seed_accuracy:.2%}, "
            f"val_accuracy={gate_result.val_accuracy:.2%})"
        ),
        remediation_rounds=remediation_rounds,
    )


@dataclass
class HandledQuery:
    answer: Optional[str]
    organ: Optional[str]
    routing: RoutingResult
    acquired_new_skill: bool = False
    acquisition: Optional[AcquisitionResult] = None
    needs_examples: bool = False


def handle_query(
    query: str,
    core: FrozenCore,
    registry: Registry,
    organ_cache: dict[str, Organ],
    organ_config_path: str,
    train_config_path: str,
    checkpoints_root: str | Path = DEFAULT_CHECKPOINTS_ROOT,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    device: str = "cpu",
    logger: Optional[SessionLogger] = None,
    seeds: Optional[list[Example]] = None,
    skill_name: Optional[str] = None,
    auto_confirm_amplify: bool = False,
    _reanswer: bool = False,
) -> HandledQuery:
    """The full per-query loop (ORGANISM-SPEC.md section 7):

    route -> organ answers (confidence + verify gate) -> gap? -> elicit ->
    amplify/confirm -> train -> gate check -> register -> immediately re-run
    the original query through this same function and return that answer.
    The re-run is the money moment (step 6) -- logged loudly via the session
    logger, not just printed.
    """
    routing = route_query(query, registry, core)
    maybe_log(
        logger, "route", organ=routing.organ, stage=routing.stage, ambiguous=routing.ambiguous
    )

    if routing.organ is not None:
        card = registry.get(routing.organ)
        organ_answer = answer_with_organ(
            query, card, organ_cache, core, confidence_threshold, device
        )
        maybe_log(
            logger,
            "organ_answer",
            organ=organ_answer.organ,
            confidence=organ_answer.confidence,
            verified=organ_answer.verified,
        )
        if organ_answer.verified:
            return HandledQuery(answer=organ_answer.answer, organ=organ_answer.organ, routing=routing)
        maybe_log(logger, "routing_error", organ=routing.organ, reason="confidence_or_verify_failed")

    maybe_log(logger, "gap_detected", query=query)
    if _reanswer:
        # Only reachable if the freshly-registered organ still doesn't route/
        # answer correctly for its own seed query -- report rather than loop.
        return HandledQuery(answer=None, organ=None, routing=routing)

    if auto_confirm_amplify and seeds is None:
        return HandledQuery(answer=None, organ=None, routing=routing, needs_examples=True)

    acquisition = run_acquisition_loop(
        core,
        registry,
        organ_config_path,
        train_config_path,
        checkpoints_root,
        device=device,
        logger=logger,
        seeds=seeds,
        skill_name=skill_name,
        auto_confirm_amplify=auto_confirm_amplify,
    )
    if not acquisition.registered:
        return HandledQuery(
            answer=None, organ=None, routing=routing, acquired_new_skill=False, acquisition=acquisition
        )

    maybe_log(logger, "reanswering_after_acquisition", skill=acquisition.skill_name)
    result = handle_query(
        query,
        core,
        registry,
        organ_cache,
        organ_config_path,
        train_config_path,
        checkpoints_root,
        confidence_threshold,
        device,
        logger,
        seeds=seeds,
        skill_name=skill_name,
        auto_confirm_amplify=auto_confirm_amplify,
        _reanswer=True,
    )
    result.acquired_new_skill = True
    result.acquisition = acquisition
    return result
