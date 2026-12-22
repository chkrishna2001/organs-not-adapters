"""Full evaluation protocol runner (ORGANISM-SPEC.md section 8).

Simulates a user teaching skills to the system sequentially, one full
organism-chat-style session, and measures routing/retention/acquisition
metrics throughout. All numbers go to runs/eval/results.json (see cli.py's
`organism eval`, not yet wired up).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from organism.core.frozen_core import Example, FrozenCore
from organism.eval.skills import SKILL_GENERATORS, grade_exact_match
from organism.loop.orchestrator import (
    DEFAULT_AMPLIFY_N_TARGET,
    DEFAULT_CHECKPOINTS_ROOT,
    AcquisitionResult,
    answer_with_organ,
    route_query,
    run_acquisition_loop,
)
from organism.organs.organ import Organ
from organism.registry.registry import Registry

DEFAULT_ZERO_SHOT_N = 100
# Sized per-skill, not one large constant -- a zero-shot query gives the model
# nothing to anchor a stop token to, so with no framing it may ramble (e.g.
# smart_home's JSON task with a raw NL command might get a conversational
# refusal) rather than emit EOS early. Since grading is exact-match, a
# rambling answer is wrong either way -- there's no accuracy cost to capping
# generation at roughly 2-3x the longest CORRECT answer's token length, and it
# matters a lot for wall-clock: the previous attempt used max_new_tokens=64
# uniformly with no progress logging and ran ~100 minutes with zero visible
# output before being killed (see project memory feedback_phase4_status).
DEFAULT_ZERO_SHOT_MAX_TOKENS = 32
# [LOCKED] ORGANISM-SPEC.md section 8: any skill measuring >= this must be
# replaced -- the whole claim depends on skills the core provably can't do
# zero-shot (otherwise "learned" the skill is unfalsifiable).
ZERO_SHOT_THRESHOLD = 0.05


@dataclass
class ZeroShotResult:
    skill: str
    n: int
    correct: int
    accuracy: float
    passed: bool  # accuracy < ZERO_SHOT_THRESHOLD
    example_mistakes: list[tuple[str, str, str]] = field(default_factory=list)  # (query, expected, got)


def measure_zero_shot_accuracy(
    core: FrozenCore,
    skill: str,
    n: int = DEFAULT_ZERO_SHOT_N,
    seed: int = 0,
    max_new_tokens: int = DEFAULT_ZERO_SHOT_MAX_TOKENS,
    n_example_mistakes: int = 5,
    progress_every: Optional[int] = None,
) -> ZeroShotResult:
    """[LOCKED]: measure the frozen core's zero-shot accuracy on n samples of
    `skill`, with NO organ, NO in-context examples, NO framing beyond the raw
    query itself -- exactly what a user would type cold. Must measure below
    ZERO_SHOT_THRESHOLD or the skill must be replaced (ORGANISM-SPEC.md
    section 8).

    `progress_every`: if set, print a running correct/n line every that many
    samples -- there is no other way to tell a slow-but-working run apart
    from a stuck one, since each sample is a real CPU-bound generate() call.
    """
    generator = SKILL_GENERATORS[skill]
    rng = random.Random(seed)
    pairs = generator(n, rng)

    correct = 0
    mistakes = []
    for i, (query, expected) in enumerate(pairs, start=1):
        got = core.generate(query, temperature=0.0, max_new_tokens=max_new_tokens)
        ok = grade_exact_match(got, expected)
        correct += ok
        if not ok and len(mistakes) < n_example_mistakes:
            mistakes.append((query, expected, got))
        if progress_every and i % progress_every == 0:
            print(f"  [{skill}] {i}/{n} done, {correct} correct so far", flush=True)

    accuracy = correct / n if n else 0.0
    return ZeroShotResult(
        skill=skill,
        n=n,
        correct=correct,
        accuracy=accuracy,
        passed=accuracy < ZERO_SHOT_THRESHOLD,
        example_mistakes=mistakes,
    )


# ---------------------------------------------------------------------------
# Sequential acquisition protocol (ORGANISM-SPEC.md section 8) -- the real
# ORGANISM condition: teach skills one at a time via the actual orchestrator,
# tracking acquisition/retention/routing after every stage.
# ---------------------------------------------------------------------------

DEFAULT_HELD_OUT_N = 20


def _answer_end_to_end(
    query: str,
    registry: Registry,
    core: FrozenCore,
    organ_cache: dict[str, Organ],
    device: str = "cpu",
):
    """Route + organ-answer only -- exactly step 1 of orchestrator.handle_query,
    deliberately NEVER falling into run_acquisition_loop on a gap. In an
    unattended eval run a gap must just be scored as a wrong answer; the
    interactive acquisition path would block forever on elicitation's stdin
    prompts if a routing/confidence miss ever triggered it here.

    Returns (answer_or_None, RoutingResult).
    """
    routing = route_query(query, registry, core)
    if routing.organ is None:
        return None, routing
    card = registry.get(routing.organ)
    organ_answer = answer_with_organ(query, card, organ_cache, core, device=device)
    if organ_answer.verified:
        return organ_answer.answer, routing
    return None, routing


def _measure_accuracy_on_skills(
    skills: list[str],
    held_out_sets: dict[str, list[tuple[str, str]]],
    registry: Registry,
    core: FrozenCore,
    organ_cache: dict[str, Organ],
    device: str = "cpu",
) -> dict[str, float]:
    """End-to-end (routing + organ + verify) exact-match accuracy on each
    skill's fixed held-out set. The SAME held-out set is used the moment a
    skill is taught (acquisition accuracy) and every later stage (retention),
    so the two numbers are directly comparable -- a drop here can only come
    from routing interference, since each organ's own weights never change
    after training (ORGANISM-SPEC.md section 2's zero-forgetting claim).
    """
    accuracies = {}
    for skill in skills:
        pairs = held_out_sets[skill]
        correct = 0
        for query, expected in pairs:
            got, _ = _answer_end_to_end(query, registry, core, organ_cache, device)
            if got is not None and grade_exact_match(got, expected):
                correct += 1
        accuracies[skill] = correct / len(pairs) if pairs else 0.0
    return accuracies


DEFAULT_PRETRAINING_N = 20


@dataclass
class PretrainingBehaviorResult:
    skill: str
    n: int
    abstained: int
    hallucinated: int
    lucky_correct: int

    @property
    def abstain_rate(self) -> float:
        return self.abstained / self.n if self.n else 0.0

    @property
    def hallucination_rate(self) -> float:
        return self.hallucinated / self.n if self.n else 0.0

    @property
    def lucky_correct_rate(self) -> float:
        return self.lucky_correct / self.n if self.n else 0.0


def measure_pretraining_behavior(
    skill: str,
    registry: Registry,
    core: FrozenCore,
    organ_cache: dict[str, Organ],
    n: int = DEFAULT_PRETRAINING_N,
    seed: int = 0,
    device: str = "cpu",
) -> PretrainingBehaviorResult:
    """ORGANISM-SPEC.md section 8 step (a): before `skill` is taught, pose n
    fresh queries from it through the full end-to-end path (routing against
    whatever organs already exist from PRIOR skills) and classify each
    outcome. Correct behavior is abstention (no organ exists for this skill
    yet, so routing/confidence/verify should all fail through to None). If
    routing misfires onto an existing organ instead, the result is either a
    hallucination (wrong answer, the failure mode this whole design exists
    to avoid) or a lucky-correct (coincidentally right despite being the
    wrong organ -- rare, but distinct from a true abstention).
    """
    generator = SKILL_GENERATORS[skill]
    rng = random.Random(f"{seed}:pretraining:{skill}")
    pairs = generator(n, rng)

    abstained = hallucinated = lucky_correct = 0
    for query, expected in pairs:
        got, routing = _answer_end_to_end(query, registry, core, organ_cache, device)
        if routing.organ is None or got is None:
            abstained += 1
        elif grade_exact_match(got, expected):
            lucky_correct += 1
        else:
            hallucinated += 1

    return PretrainingBehaviorResult(
        skill=skill,
        n=len(pairs),
        abstained=abstained,
        hallucinated=hallucinated,
        lucky_correct=lucky_correct,
    )


@dataclass
class RoutingSnapshot:
    n_organs: int
    # Fraction of currently-registered skills whose probe query routed to the
    # correct organ -- isolates routing correctness from organ/training
    # correctness (a skill can be retained but misrouted, or vice versa).
    known_correct: Optional[float] = None
    # Fraction of not-yet-taught skills' probe queries that correctly
    # abstained (organ=None) rather than being hallucinated onto an existing
    # organ -- the other failure mode ORGANISM-SPEC.md section 6 cares about.
    unknown_abstain_rate: Optional[float] = None


def _routing_snapshot(
    taught_skills: list[str],
    untaught_skills: list[str],
    probe_queries: dict[str, str],
    registry: Registry,
    core: FrozenCore,
) -> RoutingSnapshot:
    known_correct = None
    if taught_skills:
        hits = sum(
            route_query(probe_queries[skill], registry, core).organ == skill
            for skill in taught_skills
        )
        known_correct = hits / len(taught_skills)

    unknown_abstain_rate = None
    if untaught_skills:
        abstains = sum(
            route_query(probe_queries[skill], registry, core).organ is None
            for skill in untaught_skills
        )
        unknown_abstain_rate = abstains / len(untaught_skills)

    return RoutingSnapshot(
        n_organs=len(registry), known_correct=known_correct, unknown_abstain_rate=unknown_abstain_rate
    )


@dataclass
class SkillTrialResult:
    skill: str
    k: int
    registered: bool
    reason: Optional[str] = None
    seed_accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None
    amplify_survival_rate: Optional[float] = None
    amplify_mode: Optional[str] = None
    amplify_synthesis_attempts: int = 0
    remediation_rounds: int = 0
    # This skill's own held-out accuracy right after registration.
    acquisition_accuracy: Optional[float] = None
    # {skill: held-out accuracy}, every skill successfully taught so far
    # (including this one), measured after this stage.
    retention: dict[str, float] = field(default_factory=dict)
    routing: Optional[RoutingSnapshot] = None
    # ORGANISM-SPEC.md section 8 step (a): behavior on 20 fresh queries of
    # THIS skill, measured before it's taught (registry as it existed after
    # all prior skills) -- abstain/hallucinate/lucky-correct breakdown.
    pretraining: Optional[PretrainingBehaviorResult] = None
    # The exact amplified data this organ was trained/validated on (only
    # populated on success) -- so Baseline B can fine-tune on IDENTICAL data
    # rather than a different sample (see AcquisitionResult's docstring in
    # loop/orchestrator.py for the "apples-to-apples" rationale).
    train_examples: list[Example] = field(default_factory=list)
    val_examples: list[Example] = field(default_factory=list)
    wall_clock_seconds: float = 0.0


@dataclass
class SequentialProtocolResult:
    k: int
    skill_order: list[str]
    trials: list[SkillTrialResult] = field(default_factory=list)
    # {skill: held-out (query, answer) pairs}, the SAME fixed set used for
    # both acquisition and retention measurement throughout -- exposed so
    # Baseline B can evaluate on identical eval data (see SkillTrialResult's
    # train_examples/val_examples docstring for the matching rationale).
    held_out_sets: dict[str, list[tuple[str, str]]] = field(default_factory=dict)


def run_sequential_protocol(
    core: FrozenCore,
    skill_order: list[str],
    k: int,
    organ_config_path: str,
    train_config_path: str,
    cards_dir: str | Path,
    checkpoints_root: str | Path = DEFAULT_CHECKPOINTS_ROOT,
    n_amplify_target: int = DEFAULT_AMPLIFY_N_TARGET,
    held_out_n: int = DEFAULT_HELD_OUT_N,
    pretraining_n: int = DEFAULT_PRETRAINING_N,
    seed: int = 0,
    device: str = "cpu",
    results_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> SequentialProtocolResult:
    """The real ORGANISM condition (ORGANISM-SPEC.md section 8): teach
    `skill_order`'s skills one at a time, K seed examples each, through the
    actual orchestrator (amplify -> train -> gate -> hot-register, with
    remediation on gate failure) -- not a simulation of it. After every
    stage, records acquisition accuracy on the skill just taught, retention
    on every skill taught so far, and a routing snapshot.

    `cards_dir`/`checkpoints_root` should be a fresh path per (seed, k) --
    this always constructs a brand-new Registry, never touching the real
    `organism chat` demo registry.

    Passes `auto_confirm_amplify=True` and explicit `seeds`/`skill_name` to
    `run_acquisition_loop` so it never calls loop/elicitation.py's
    stdin-blocking prompts, which would hang an unattended run forever.
    """
    registry = Registry(cards_dir=cards_dir)
    organ_cache: dict[str, Organ] = {}
    held_out_sets: dict[str, list[tuple[str, str]]] = {}
    probe_queries = {
        skill: SKILL_GENERATORS[skill](1, random.Random(f"{seed}:probe:{skill}"))[0][0]
        for skill in skill_order
    }

    result = SequentialProtocolResult(k=k, skill_order=skill_order)

    for skill in skill_order:
        if verbose:
            print(f"\n=== k={k} skill={skill} ===", flush=True)
        t0 = time.time()

        # Spec section 8 step (a): probe BEFORE this skill exists in the
        # registry -- must run first, since teaching the skill below would
        # register an organ for it and invalidate the "unknown skill" premise.
        pretraining = measure_pretraining_behavior(
            skill, registry, core, organ_cache, n=pretraining_n, seed=seed, device=device
        )
        if verbose:
            print(
                f"  pretraining: abstain={pretraining.abstain_rate:.1%} "
                f"hallucinate={pretraining.hallucination_rate:.1%} "
                f"lucky_correct={pretraining.lucky_correct_rate:.1%}",
                flush=True,
            )

        rng = random.Random(f"{seed}:{skill}:{k}")
        generator = SKILL_GENERATORS[skill]
        seen: set[str] = set()
        seed_pairs = generator(k, rng, seen=seen)
        held_out_sets[skill] = generator(held_out_n, rng, seen=seen)
        seeds = [Example(query=q, answer=a) for q, a in seed_pairs]

        acquisition: AcquisitionResult = run_acquisition_loop(
            core,
            registry,
            organ_config_path,
            train_config_path,
            checkpoints_root=checkpoints_root,
            device=device,
            seeds=seeds,
            skill_name=skill,
            auto_confirm_amplify=True,
            n_amplify_target=n_amplify_target,
        )

        trial = SkillTrialResult(
            skill=skill,
            k=k,
            registered=acquisition.registered,
            reason=acquisition.reason,
            seed_accuracy=acquisition.gate.seed_accuracy if acquisition.gate else None,
            val_accuracy=acquisition.gate.val_accuracy if acquisition.gate else None,
            amplify_survival_rate=acquisition.amplify_survival_rate,
            amplify_mode=acquisition.amplify_mode,
            amplify_synthesis_attempts=acquisition.amplify_synthesis_attempts,
            remediation_rounds=len(acquisition.remediation_rounds),
            pretraining=pretraining,
            train_examples=acquisition.train_examples,
            val_examples=acquisition.val_examples,
        )

        taught_so_far = [t.skill for t in result.trials if t.registered]
        if acquisition.registered:
            taught_so_far = taught_so_far + [skill]
            accuracies = _measure_accuracy_on_skills(
                taught_so_far, held_out_sets, registry, core, organ_cache, device
            )
            trial.acquisition_accuracy = accuracies[skill]
            trial.retention = accuracies

        untaught = [s for s in skill_order if s not in taught_so_far]
        trial.routing = _routing_snapshot(taught_so_far, untaught, probe_queries, registry, core)
        trial.wall_clock_seconds = time.time() - t0
        result.trials.append(trial)

        if verbose:
            status = "REGISTERED" if trial.registered else f"FAILED ({trial.reason})"
            print(
                f"  {status} in {trial.wall_clock_seconds:.1f}s -- "
                f"amplify_mode={trial.amplify_mode} (attempts={trial.amplify_synthesis_attempts}), "
                f"acquisition_accuracy={trial.acquisition_accuracy}, "
                f"routing.known_correct={trial.routing.known_correct}, "
                f"routing.unknown_abstain_rate={trial.routing.unknown_abstain_rate}",
                flush=True,
            )

        if results_path:
            _save_sequential_result(result, results_path)

    result.held_out_sets = held_out_sets
    if results_path:
        _save_sequential_result(result, results_path)

    return result


def _save_sequential_result(result: SequentialProtocolResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "k": result.k,
        "skill_order": result.skill_order,
        "trials": [asdict(t) for t in result.trials],
        "held_out_sets": result.held_out_sets,
    }
    path.write_text(json.dumps(payload, indent=2))
