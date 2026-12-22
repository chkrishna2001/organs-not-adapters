"""Core-managed organ lifecycle (Steps 2-3).

The frozen core makes the lifecycle decisions that `run_acquisition_loop` hardcodes or
overrides (docs/analysis/core_decision_inventory.md, D2-D5):

  * organ size (D2): a target parameter count from organism.organs.sizing.SIZE_GRID,
    chosen from an evidence table (no verbal rule);
  * remediation after a failed gate (D3/D4): more data (+500 / +1500), re-amplify from
    scratch, resize, or give up -- with seed AND val failures as evidence and no
    pool-size overrides;
  * training continue / stop / extend (D5): from the loss rows, within a deterministic
    epoch cap and wall-clock cap.

Deterministic code only executes the choice. Hard resource caps stay code: max rounds,
max pool size, size bounds, epoch cap, wall-clock cap. The registration gate is the
same deterministic gate as the baseline and the core never sees it as negotiable.

A malformed core answer falls back to the baseline rule for that decision and is logged
with `consumed=False`, so it is never counted as a core-managed decision.

The baseline arm is the unchanged `orchestrator.run_acquisition_loop`.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from organism.core import prompts
from organism.core.frozen_core import Example
from organism.loop.diagnosis import render_failure_block
from organism.loop.gate import GateResult, check_registration_gate
from organism.loop.orchestrator import (
    DEFAULT_AMPLIFY_N_TARGET,
    DEFAULT_CHECKPOINTS_ROOT,
    DEFAULT_VAL_FRACTION,
    AcquisitionResult,
    _register_new_organ,
)
from organism.loop.session_log import SessionLogger, maybe_log
from organism.organs.model import TinyLM
from organism.organs.sizing import MAX_PARAMS, MIN_PARAMS, SIZE_GRID, config_for_params
from organism.organs.tokenizer import ByteTokenizer
from organism.organs.trainer import TrainConfig, seed_everything, train

# Hard resource caps (deterministic; not the core's to change).
MAX_ROUNDS = 3
MAX_POOL_SIZE = 4000
HARD_MAX_EPOCHS = 300
MAX_TRAIN_WALL_CLOCK_S = 1800.0
SUPERVISE_EVERY_EVALS = 5
EXTEND_EPOCHS = 50
BASELINE_SIZE = 2_000_000  # fallback on malformed output = today's fixed starting size
MORE_DATA_SMALL = 500
MORE_DATA_LARGE = 1500

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # Ep102: a menu may hold many returned settings
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass
class RoundRecord:
    round: int
    organ_params: int
    pool_size: int
    epochs: int
    best_val_loss: float
    stop_reason: str
    seed_accuracy: float
    val_accuracy: float
    passed: bool


@dataclass
class CoreLifecycleState:
    seeds: list[Example]
    pool: list[Example]
    rounds: list[RoundRecord] = field(default_factory=list)


# ------------------------------------------------------------------ evidence
def _answer_fields(answer: str) -> list[str]:
    try:
        obj = json.loads(answer)
        if isinstance(obj, dict):
            return [str(v) for v in obj.values()]
    except (ValueError, TypeError):
        pass
    return _TOKEN_RE.findall(answer)


def evidence_table(state: CoreLifecycleState, organ_params: Optional[int] = None) -> str:
    """Deterministic facts about the skill's data and history. No rule text."""
    answers = [e.answer for e in state.seeds] + [e.answer for e in state.pool]
    fields_per = [len(_answer_fields(a)) for a in answers] or [0]
    vocab = Counter(v for a in answers for v in _answer_fields(a))
    q_len = [len(e.query) for e in state.seeds + state.pool] or [0]
    a_len = [len(a) for a in answers] or [0]
    lines = [
        f"seed examples (from the user): {len(state.seeds)}",
        f"generated training examples (pool): {len(state.pool)}",
        f"fields per output (median): {sorted(fields_per)[len(fields_per) // 2]}",
        f"distinct output values (vocabulary size): {len(vocab)}",
        f"output values seen only once: {sum(1 for c in vocab.values() if c == 1)}",
        f"mean input length (chars): {sum(q_len) / len(q_len):.0f}",
        f"mean output length (chars): {sum(a_len) / len(a_len):.0f}",
    ]
    if organ_params:
        lines.append(f"current organ size (parameters): {organ_params:,}")
    if state.rounds:
        lines.append("previous rounds (round, organ size, pool, epochs, best val loss, stop reason, seed acc, val acc):")
        for r in state.rounds:
            lines.append(f"  {r.round}, {r.organ_params:,}, {r.pool_size}, {r.epochs}, {r.best_val_loss:.4f}, "
                         f"{r.stop_reason}, {r.seed_accuracy:.0%}, {r.val_accuracy:.0%}")
    else:
        lines.append("previous rounds: none")
    return "\n".join(lines)


def _parse_letter(raw: str, valid: str) -> Optional[str]:
    s = raw.strip().upper().rstrip(".:)")
    return s if len(s) == 1 and s in valid else None


def _decide(core, kind: str, prompt: str, valid: str, logger, round_number: int, options: dict,
            baseline_would=None, max_new_tokens: int = 4) -> tuple[Optional[str], str]:
    """`baseline_would` = what today's hardcoded rule does in the same state, logged
    next to the core's choice so the analysis can tell a consumed core decision that
    CHANGED the action from one that merely agreed with the baseline."""
    raw = core.generate(prompt, temperature=0.0, max_new_tokens=max_new_tokens)
    letter = _parse_letter(raw, valid)
    choice = options.get(letter) if letter else None
    maybe_log(logger, "core_decision", kind=kind, round=round_number, prompt=prompt, raw_output=raw,
              parsed=letter, choice=choice, consumed=letter is not None, baseline_would=baseline_would,
              differs_from_baseline=(choice is not None and choice != baseline_would))
    return letter, raw


def baseline_remediation(state: "CoreLifecycleState") -> str:
    """What run_acquisition_loop's hardcoded overrides do after a failed gate, mapped onto
    this module's action names: below 1500 accumulated examples every diagnosis label is
    turned into a re-amplify toward 1500 (DATA_INSUFFICIENT_RETRY_TARGET), i.e. more data;
    above it the outcome depends on the core's A-D label (not a fixed rule)."""
    from organism.loop.orchestrator import DATA_INSUFFICIENT_RETRY_TARGET

    if len(state.pool) < DATA_INSUFFICIENT_RETRY_TARGET:
        return "more_data_large"
    return "depends_on_core_label"


def baseline_supervise(rows: list[dict], patience: int) -> str:
    """The patience rule's action at this point: stop iff the last `patience` evals
    brought no new best val loss."""
    if len(rows) <= patience:
        return "continue"
    best_before = min(r["val_loss"] for r in rows[:-patience])
    return "stop" if min(r["val_loss"] for r in rows[-patience:]) >= best_before else "continue"


# ------------------------------------------------------------------ decisions
def choose_organ_size(core, state: CoreLifecycleState, logger, round_number: int,
                      exclude: Optional[int] = None) -> tuple[int, bool]:
    """Returns (target_params, consumed). `exclude` drops the current size on a resize."""
    grid = [s for s in SIZE_GRID if s != exclude and MIN_PARAMS <= s <= MAX_PARAMS]
    options = {_LETTERS[i]: s for i, s in enumerate(grid)}
    text = "\n".join(f"{k}: {v:,}" for k, v in options.items())
    prompt = prompts.render_organ_size_prompt(evidence_table(state, exclude), text)
    letter, _ = _decide(core, "organ_size", prompt, "".join(options), logger, round_number, options,
                        baseline_would=BASELINE_SIZE if exclude is None else "no_resize_rule")
    if letter is None:
        fallback = BASELINE_SIZE if BASELINE_SIZE != exclude else grid[min(len(grid) - 1, 2)]
        maybe_log(logger, "core_decision_fallback", kind="organ_size", round=round_number, fallback=fallback)
        return fallback, False
    return options[letter], True


def choose_remediation(core, state: CoreLifecycleState, gate: GateResult, organ_params: int,
                       logger, round_number: int) -> tuple[str, bool]:
    """Returns (action, consumed); action in more_data_small / more_data_large /
    reamplify / resize / give_up. Options that a hard cap makes impossible are not shown."""
    menu = []
    room = MAX_POOL_SIZE - len(state.pool)
    if room > 0:
        menu.append(("more_data_small", f"generate about {min(MORE_DATA_SMALL, room)} more training examples and retrain"))
        if room > MORE_DATA_SMALL:
            menu.append(("more_data_large", f"generate about {min(MORE_DATA_LARGE, room)} more training examples and retrain"))
    menu.append(("reamplify", "discard the generated examples, generate a fresh set from the seed examples, retrain"))
    menu.append(("resize", "keep the data, retrain with a different organ size"))
    menu.append(("give_up", "stop: the skill is not learned"))
    options = {_LETTERS[i]: a for i, (a, _) in enumerate(menu)}
    text = "\n".join(f"{_LETTERS[i]}: {d}" for i, (_, d) in enumerate(menu))
    prompt = prompts.render_remediation_prompt(evidence_table(state, organ_params), render_failure_block(gate), text)
    letter, _ = _decide(core, "remediation", prompt, "".join(options), logger, round_number, options,
                        baseline_would=baseline_remediation(state))
    if letter is None:
        maybe_log(logger, "core_decision_fallback", kind="remediation", round=round_number, fallback="give_up")
        return "give_up", False
    return options[letter], True


def make_training_supervisor(core, logger, round_number: int, planned: int,
                             hard_cap: int = HARD_MAX_EPOCHS, patience: int = 20) -> Callable[[list[dict]], str]:
    state = {"planned": planned}
    options = {"A": "continue", "B": "stop", "C": "extend"}

    def supervise(rows: list[dict]) -> str:
        shown = rows[-12:]
        text = "\n".join(f"{r['step']}, {r['epoch']}, {r['train_loss']}, {r['val_loss']}, {r['best_val_loss']}" for r in shown)
        prompt = prompts.render_train_supervise_prompt(text, rows[-1]["epoch"], state["planned"], hard_cap, EXTEND_EPOCHS)
        letter, _ = _decide(core, "train_supervise", prompt, "ABC", logger, round_number, options,
                            baseline_would=baseline_supervise(rows, patience))
        decision = options[letter] if letter else "continue"
        if decision == "extend":
            state["planned"] = min(state["planned"] + EXTEND_EPOCHS, hard_cap)
        return decision

    return supervise


# ------------------------------------------------------------------ loop
def run_core_managed_acquisition(
    core, registry, seeds: list[Example], skill_name: str, train_config_path: str,
    checkpoints_root: str | Path = DEFAULT_CHECKPOINTS_ROOT, device: str = "cpu",
    logger: Optional[SessionLogger] = None, n_amplify_target: int = DEFAULT_AMPLIFY_N_TARGET,
    val_fraction: float = DEFAULT_VAL_FRACTION, gate_fn: Callable[..., GateResult] = check_registration_gate,
    max_rounds: int = MAX_ROUNDS, hard_max_epochs: int = HARD_MAX_EPOCHS, describe_fn=None,
) -> AcquisitionResult:
    maybe_log(logger, "seeds_collected", n=len(seeds), queries=[e.query for e in seeds], lifecycle="core")
    # CORE-DECISION: initial data volume stays a fixed constant in this task (inventory D3a)
    first = core.amplify(seeds, n_target=n_amplify_target)
    maybe_log(logger, "amplify_outcome", confirmed=True, attempts=1, survival_rate=first.survival_rate,
              mode=first.mode, synthesis_attempts=first.synthesis_attempts, n_examples=len(first.examples))
    rule = first.rule
    state = CoreLifecycleState(seeds=list(seeds), pool=list(first.examples))
    survival_rate, amplify_mode, synth = first.survival_rate, first.mode, first.synthesis_attempts
    organ_params = None
    gate = None
    train_config = TrainConfig.from_yaml(train_config_path)
    train_config.max_wall_clock_seconds = MAX_TRAIN_WALL_CLOCK_S

    for round_number in range(1, max_rounds + 1):
        split_idx = max(1, int(len(state.pool) * (1 - val_fraction)))
        train_examples, val_examples = state.pool[:split_idx], state.pool[split_idx:]
        seed_queries = {e.query for e in seeds}
        val_examples = [e for e in val_examples if e.query not in seed_queries]
        if not val_examples:
            return AcquisitionResult(registered=False, reason="not enough data for a held-out val split")
        if organ_params is None:
            organ_params, _ = choose_organ_size(core, state, logger, round_number)

        seed_everything(train_config.seed)
        organ_cfg = config_for_params(organ_params)
        model = TinyLM(organ_cfg)
        tokenizer = ByteTokenizer()
        train_examples = train_examples + list(seeds)
        train_pairs = [(e.query, e.answer) for e in train_examples]
        val_pairs = [(e.query, e.answer) for e in val_examples]
        supervisor = make_training_supervisor(core, logger, round_number, train_config.max_epochs,
                                              hard_cap=hard_max_epochs, patience=train_config.early_stop_patience)
        tr = train(model, tokenizer, train_pairs, val_pairs, train_config, Path(checkpoints_root) / skill_name,
                   device=device, supervisor=supervisor, supervise_every_evals=SUPERVISE_EVERY_EVALS,
                   hard_max_epochs=hard_max_epochs, extend_epochs=EXTEND_EPOCHS)
        maybe_log(logger, "train_result", round=round_number, organ_params=model.num_params(),
                  organ_target_params=organ_params, epochs=tr.epochs_trained, steps=tr.steps_trained,
                  wall_clock_seconds=tr.wall_clock_seconds, best_val_loss=tr.best_val_loss,
                  stop_reason=tr.stop_reason, supervisor_log=tr.supervisor_log)

        gate = gate_fn(model, tokenizer, seeds, val_examples, device)
        maybe_log(logger, "gate_result", round=round_number, passed=gate.passed,
                  seed_accuracy=gate.seed_accuracy, val_accuracy=gate.val_accuracy)
        maybe_log(logger, "gate_failures", round=round_number,
                  failed_seed_examples=[list(x) for x in gate.failed_seed_examples],
                  failed_val_examples=[list(x) for x in gate.failed_val_examples])
        state.rounds.append(RoundRecord(round_number, organ_params, len(state.pool), tr.epochs_trained,
                                        tr.best_val_loss, tr.stop_reason, gate.seed_accuracy, gate.val_accuracy,
                                        gate.passed))
        if gate.passed:
            _register_new_organ(core, registry, skill_name, seeds, val_pairs, train_examples, tr, gate,
                                survival_rate if survival_rate is not None else 0.0, device, logger,
                                describe_fn=describe_fn)
            return AcquisitionResult(registered=True, skill_name=skill_name, gate=gate,
                                     amplify_survival_rate=survival_rate, amplify_mode=amplify_mode,
                                     amplify_synthesis_attempts=synth, train_examples=train_examples,
                                     val_examples=val_examples)
        if round_number == max_rounds:
            break

        action, _ = choose_remediation(core, state, gate, organ_params, logger, round_number)
        if action == "give_up":
            return AcquisitionResult(registered=False, gate=gate, amplify_survival_rate=survival_rate,
                                     amplify_mode=amplify_mode, amplify_synthesis_attempts=synth,
                                     reason="core chose to give up")
        if action in ("more_data_small", "more_data_large"):
            amount = min(MORE_DATA_SMALL if action == "more_data_small" else MORE_DATA_LARGE,
                         MAX_POOL_SIZE - len(state.pool))
            more = core.amplify(seeds, n_target=amount, rule_override=rule,
                                extra_seen_queries={e.query for e in state.pool})
            seen = {e.query for e in state.pool}
            before = len(state.pool)
            state.pool = state.pool + [e for e in more.examples if e.query not in seen]
            survival_rate, amplify_mode, synth = more.survival_rate, more.mode, more.synthesis_attempts
            maybe_log(logger, "reamplify_merge", action=action, n_before_merge=before,
                      n_new_survivors=len(more.examples), n_after_merge=len(state.pool))
        elif action == "reamplify":
            fresh = core.amplify(seeds, n_target=max(len(state.pool), n_amplify_target))
            rule, state.pool = fresh.rule, list(fresh.examples)
            survival_rate, amplify_mode, synth = fresh.survival_rate, fresh.mode, fresh.synthesis_attempts
            maybe_log(logger, "reamplify_fresh", n_examples=len(state.pool), mode=fresh.mode)
        elif action == "resize":
            organ_params, _ = choose_organ_size(core, state, logger, round_number, exclude=organ_params)

    return AcquisitionResult(
        registered=False, gate=gate, amplify_survival_rate=survival_rate, amplify_mode=amplify_mode,
        amplify_synthesis_attempts=synth,
        reason=(f"exhausted {max_rounds} rounds without passing the gate (last: seed "
                f"{gate.seed_accuracy:.2%}, val {gate.val_accuracy:.2%})") if gate else "no round ran",
    )
