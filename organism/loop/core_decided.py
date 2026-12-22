"""Ep95 core-decided lifecycle (pre-registered in ep95_core_decides_journey_prereg_DRAFT.md). Opt-in: nothing imports it
unless a caller does; `core_lifecycle.run_core_managed_acquisition` is unchanged.

The core decides: how much data (first pool, top-ups, fresh pool), organ size, batch size, learning rate, weight decay,
planned epochs, training continue/stop/extend, the remediation after a failed gate, and when to stop. Code only parses the
answer strictly and executes it. An unparseable amount, setting, size or remediation answer ends the skill as NO_DECISION:
no harness value is substituted and nothing is re-asked.

Caps that stay code (resources, not training choices): the user's supplied inputs, a time budget per skill, a round safety
cap, the hard epoch cap and the training wall-clock cap. The gate is deterministic code supplied by the caller.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from organism.core import prompts
from organism.core.frozen_core import Example
from organism.loop import core_lifecycle as cl
from organism.loop.diagnosis import render_failure_block
from organism.loop import knowledge
from organism.loop.guide import consult
from organism.loop.gate import GateResult, check_registration_gate
from organism.loop.input_supply import InputSupply
from organism.loop.orchestrator import DEFAULT_VAL_FRACTION, AcquisitionResult, _register_new_organ
from organism.loop.reask import ask_until
from organism.loop.session_log import maybe_log
from organism.organs.model import TinyLM
from organism.organs.sizing import config_for_params
from organism.organs.tokenizer import ByteTokenizer
from organism.organs.trainer import TrainConfig, generate_answer, seed_everything, train

MAX_ROUNDS = 6                  # runaway guard only
HARD_MAX_EPOCHS = 150
# The user, 2026-12-11 ("Yes, remove it"): a full training runs the core's own planned epochs, with no stop question and
# no patience stop, and keeps the weights at the lowest validation loss. Only the time limit can end it earlier. Passed to
# train(): a supervisor that is never asked switches the patience stop off, and the learning rate's cosine reaches zero
# at HARD_MAX_EPOCHS, as in a trial of the experiment loop.
PLANNED_EPOCHS_RUN = dict(supervisor=lambda _rows: "continue", supervise_every_evals=10 ** 9,
                          hard_max_epochs=HARD_MAX_EPOCHS)
MAX_ORGAN_PARAMS = 20_000_000   # ORGANISM-SPEC section 2 [LOCKED]: organs are 1M-20M (from Ep99)
# The fixed menu of the Ep95-98 size decision (the default `size_fn`). Ep99 passes organism.loop.size_tool instead.
SIZE_OPTIONS = [s for s in cl.SIZE_GRID if s <= 5_000_000]
MIN_POOL = 2                    # smallest pool that leaves a held-out val example
USER_VAL_THRESHOLD = 0.8
DECISION_TOKENS = 8

# key -> (name shown, meaning, kind shown, low, high, low text, high text)
SETTINGS = {
    "batch_size": ("batch size", "It is the number of examples used for each weight update.",
                   "whole number", 8, 256, "8", "256"),
    "lr": ("learning rate", "It is the starting step size of the AdamW optimizer; it decays along a cosine curve that "
           "reaches zero at 150 epochs.", "decimal number", 0.00001, 0.01, "0.00001", "0.01"),
    "weight_decay": ("weight decay", "It is the AdamW weight decay.", "decimal number", 0.0, 0.3, "0", "0.3"),
    "max_epochs": ("number of planned epochs", "It is how many passes over the training data are made: all of them are "
                   "run, with no stop in between, and the weights from the lowest validation loss are kept.", "whole number", 10, 150, "10", "150"),
}

REMEDIATIONS = [
    ("more_data", "label more of the user's inputs, add them to the training examples, retrain (you will be asked how many)"),
    ("reamplify", "discard the training examples, label a fresh set of the user's inputs, retrain (you will be asked how many)"),
    ("resize", "keep the data, retrain with a different organ size"),
    ("give_up", "stop: the skill is not learned"),
]

_WHOLE_RE = re.compile(r"[0-9]+")
_DECIMAL_RE = re.compile(r"([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?")


# Ep100, opt-in (`retrain_options`): two more remediations
RETRAIN_REMEDIATIONS = [
    ("retrain", "keep the data and the organ size, choose the training settings again, retrain"),
    ("check_labels", "keep the organ size, review the quality of the training labels first (you may ask the user to check "
     "some, label again, or stop), then choose the training settings and retrain"),
]
TRAIN_SAMPLE = 60               # Ep100: training examples the organ is re-asked after a run (its fit to the data)


class Declined(Exception):
    """Ep100: the core chose not to learn the task (label review)."""


class NoDecision(Exception):
    def __init__(self, kind: str, raw: str):
        super().__init__(f"NO_DECISION: {kind} (raw output {raw!r})")
        self.kind, self.raw = kind, raw


def parse_whole(raw: str, low: int, high: int) -> Optional[int]:
    s = raw.strip().rstrip(".").replace(",", "")
    if not _WHOLE_RE.fullmatch(s):
        return None
    v = int(s)
    return v if low <= v <= high else None


def parse_decimal(raw: str, low: float, high: float) -> Optional[float]:
    s = raw.strip().rstrip(".")
    if not _DECIMAL_RE.fullmatch(s):
        return None
    v = float(s)
    return v if low <= v <= high else None


# ------------------------------------------------------------------ gate
@dataclass
class UserGateResult(GateResult):
    user_val_accuracy: float = 0.0
    base_passed: bool = False
    n_user_val: int = 0


def make_user_validation_gate(user_val: list[Example], eval_items: list[Example], sink: list,
                              base_gate=check_registration_gate, answer_fn=generate_answer):
    """Registration = the unchanged deterministic gate AND exact accuracy >= 0.8 on the user's held-out labeled examples
    (never shown to the core, never trained on). `eval_items` are answered read-only for measurement and never affect
    the verdict."""
    def gate_fn(model, tokenizer, seeds, val_examples, device):
        g = base_gate(model, tokenizer, seeds, val_examples, device)

        def ans(items):
            return [[e.query, e.answer, answer_fn(model, tokenizer, e.query, device)] for e in items]

        u = ans(user_val)
        acc = sum(1 for _q, gold, got in u if gold == got) / len(u)
        passed = bool(g.passed and acc >= USER_VAL_THRESHOLD)
        sink.append({"round": len(sink) + 1, "base_passed": bool(g.passed), "seed_accuracy": g.seed_accuracy,
                     "pool_val_accuracy": g.val_accuracy, "user_val_accuracy": acc, "n_user_val": len(u), "passed": passed,
                     "user_val": u, "E": ans(eval_items)})
        return UserGateResult(passed=passed, seed_accuracy=g.seed_accuracy, val_accuracy=g.val_accuracy,
                              seed_accuracy_threshold=g.seed_accuracy_threshold,
                              val_accuracy_threshold=g.val_accuracy_threshold,
                              failed_seed_examples=g.failed_seed_examples, failed_val_examples=g.failed_val_examples,
                              user_val_accuracy=acc, base_passed=bool(g.passed), n_user_val=len(u))

    return gate_fn


# ------------------------------------------------------------------ evidence
class SkillRun:
    """The state of one skill's acquisition that the evidence table is rendered from."""

    def __init__(self, seeds, supply: InputSupply, n_user_val: int, deadline: float, now: Callable[[], float],
                 attempts: int = 1, notes_fn: Optional[Callable[[], list]] = None, vary_seed: bool = False):
        self.vary_seed = vary_seed  # Ep101: each training of a task has its own trainer seed, and the evidence says so
        self.attempts = attempts  # Ep100: replies the core gets to a decision before it counts as NO_DECISION
        self.notes_fn = notes_fn  # Ep100: further evidence lines (earlier skills, label checks)
        self.state = cl.CoreLifecycleState(seeds=list(seeds), pool=[])
        self.supply, self.n_user_val, self.deadline, self.now = supply, n_user_val, deadline, now
        self.history: list[dict] = []
        self.max_rounds: Optional[int] = None   # full trainings allowed for the task (shown with the core guide on)
        self.n_labelled, self.label_seconds, self.round_label_seconds = 0, 0.0, 0.0

    @property
    def total_inputs(self) -> int:
        """The inputs that can be labelled: those kept back for the independent check and those that are already worked or
        training examples are never offered."""
        return len(self._offerable())

    @property
    def inputs_left(self) -> int:
        return sum(q not in self.supply.consumed for q in self._offerable())

    def _offerable(self) -> list:
        never = self.supply.reserved | self.supply.skipped | {e.query for e in self.state.seeds}
        return [q for q in self.supply.inputs if q not in never]

    def evidence(self, organ_params: Optional[int] = None) -> str:
        base = cl.evidence_table(cl.CoreLifecycleState(self.state.seeds, self.state.pool), organ_params).split("\n")
        assert base[-1] == "previous rounds: none"
        lines = base[:-1] + [
            f"user inputs not yet used: {self.inputs_left} of {self.total_inputs}",
            f"minutes left in the time budget for this skill: {max(0, int((self.deadline - self.now()) // 60))}",
            "registration test: exact match on at least 90% of the seed examples, 80% of a held-out part of the training "
            f"pool, and 80% of {self.n_user_val} validation examples from the user (not shown to you)",
            f"labelling so far: {self.n_labelled} examples in {self.label_seconds:.0f} seconds",
        ]
        if self.vary_seed:
            lines.append("every training run uses a new random seed (initial weights and data order), so retraining on "
                         "the same data with the same settings gives a different organ whose results can differ")
        if self.notes_fn is not None:
            lines += self.notes_fn()
        if knowledge.GUIDE_ACTIVE and self.max_rounds is not None:
            lines.append(f"full trainings of this task: {len(self.history)} run, "
                         f"{max(0, self.max_rounds - len(self.history))} left (at most {self.max_rounds})")
        if not self.history:
            return "\n".join(lines + ["previous rounds: none"])
        lines.append("previous rounds (round, organ size, pool, batch size, learning rate, weight decay, planned epochs, "
                     "epochs run, best val loss, stop reason, seed acc, pool val acc, user validation acc, labelling "
                     "seconds, training seconds):")
        for r in self.history:
            lines.append(
                f"  {r['round']}, {r['organ_params']:,}, {r['pool_size']}, {r['batch_size']}, {r['lr']:g}, "
                f"{r['weight_decay']:g}, {r['planned_epochs']}, {r['epochs']}, {r['best_val_loss']:.4f}, "
                f"{r['stop_reason']}, {r['seed_accuracy']:.0%}, {r['pool_val_accuracy']:.0%}, "
                f"{r['user_val_accuracy']:.0%}, {r['label_seconds']:.0f}, {r['train_seconds']:.0f}")
        if self.vary_seed:
            lines.append("random seed of each round (round: seed): "
                         + ", ".join(f"{r['round']}: {r['seed']}" for r in self.history))
        recipes = [r for r in self.history if r.get("recipe")]
        if recipes:
            lines.append("recipe of each round (round: recipe):")
            lines += [f"  {r['round']}: {r['recipe']}" for r in recipes]
        fits = [r for r in self.history if r.get("train_accuracy") is not None]
        if fits:
            lines.append("how well each trained organ fits its own training data (round, exact match on a sample of its "
                         "training examples, training steps run):")
            lines += [f"  {r['round']}, {r['train_accuracy']:.0%} of {r['train_sample']}, {r['steps']}" for r in fits]
        return "\n".join(lines)


# ------------------------------------------------------------------ decisions
def _ask_number(core, kind: str, prompt: str, parse, low, high, logger, round_number: int, attempts: int = 1,
                why_high: str = ""):
    """`why_high`: the fact behind the upper bound, added to the refusal of a number above it (core guide on)."""
    def read(raw: str):
        v = parse(raw, low, high)
        if v is not None:
            return v, None
        why = f"it is not one number between {low} and {high}"
        if why_high and knowledge.GUIDE_ACTIVE and parse(raw, low, 10 ** 12) is not None and parse(raw, low, 10 ** 12) > high:
            why += f": {why_high}"
        return None, why

    value, raw, sent, rejected = ask_until(core, prompt, read, DECISION_TOKENS, attempts)
    maybe_log(logger, "core_decision", kind=kind, round=round_number, prompt=sent, raw_output=raw, parsed=value,
              choice=value, consumed=value is not None, low=low, high=high, rejected=rejected)
    if value is None:
        raise NoDecision(kind, raw)
    return value


def choose_amount(core, run: SkillRun, what: str, low: int, high: int, logger, round_number: int,
                  organ_params: Optional[int] = None) -> int:
    prompt = knowledge.put(prompts.render_data_amount_prompt(what, low, high, run.evidence(organ_params)), "data_amount")
    prompt += consult(getattr(run, "guide", None), core, prompt, logger, "data_amount", round_number)
    unused = "not yet used" if high == run.inputs_left else "that can be labelled"
    more = run.supply.more_fact()
    why = f"there are {high} inputs {unused}" + (f"; {more}" if more else "")
    return _ask_number(core, "data_amount", prompt, parse_whole, low, high, logger, round_number, run.attempts, why)


def choose_setting(core, run: SkillRun, key: str, logger, round_number: int, organ_params: int):
    name, meaning, kind, low, high, low_text, high_text = SETTINGS[key]
    if key == "max_epochs":
        meaning += f" Code stops a training after {cl.MAX_TRAIN_WALL_CLOCK_S / 60:g} minutes."
    prompt = prompts.render_setting_prompt(name, meaning, kind, low_text, high_text, run.evidence(organ_params))
    parse = parse_whole if kind == "whole number" else parse_decimal
    return _ask_number(core, key, prompt, parse, low, high, logger, round_number, run.attempts)


def choose_size(core, run: SkillRun, logger, round_number: int, exclude: Optional[int] = None) -> int:
    grid = [s for s in SIZE_OPTIONS if s != exclude]
    options = {cl._LETTERS[i]: s for i, s in enumerate(grid)}
    text = "\n".join(f"{k}: {v:,}" for k, v in options.items())
    prompt = prompts.render_organ_size_prompt(run.evidence(exclude), text)
    letter, raw = cl._decide(core, "organ_size", prompt, "".join(options), logger, round_number, options)
    if letter is None:
        raise NoDecision("organ_size", raw)
    return options[letter]


RECIPE_RESIZE = ("resize", "keep the data, write a new recipe (organ shape, size and training settings; you may try "
                 "recipes side by side first), retrain")


def remediation_menu(shift: int, inputs_left: int, extra: tuple = (), recipe: bool = False) -> list[tuple[str, str]]:
    """The actions rotated left by `shift` (position-bias control), then without the one that is impossible. With the
    open recipe (2026-12-07) "resize" means a new recipe."""
    actions = [RECIPE_RESIZE if recipe and a == "resize" else (a, d) for a, d in REMEDIATIONS] + list(extra)
    k = shift % len(actions)
    rotated = actions[k:] + actions[:k]
    return [(a, d) for a, d in rotated if not (a == "more_data" and inputs_left < 1)]


def choose_action(core, run: SkillRun, gate: UserGateResult, organ_params: int, shift: int, logger,
                  round_number: int, extra: tuple = (), recipe: bool = False) -> str:
    menu = remediation_menu(shift, run.inputs_left, extra, recipe)
    options = {cl._LETTERS[i]: a for i, (a, _) in enumerate(menu)}
    text = "\n".join(f"{cl._LETTERS[i]}: {d}" for i, (_, d) in enumerate(menu))
    failures = (render_failure_block(gate) + f"\n\nUser validation examples (not shown): accuracy "
                f"{gate.user_val_accuracy:.0%}, needed {USER_VAL_THRESHOLD:.0%}")
    prompt = knowledge.put(prompts.render_remediation_prompt(run.evidence(organ_params), failures, text), "remediation")
    if run.attempts > 1:
        def read(raw: str):
            v = cl._parse_letter(raw, "".join(options))
            return v, None if v is not None else f"it is not one letter of {', '.join(options)}"

        letter, raw, sent, rejected = ask_until(core, prompt, read, 4, run.attempts)
        maybe_log(logger, "core_decision", kind="remediation", round=round_number, prompt=sent, raw_output=raw,
                  parsed=letter, choice=options.get(letter) if letter else None, consumed=letter is not None,
                  options=options, rejected=rejected)
    else:
        letter, raw = cl._decide(core, "remediation", prompt, "".join(options), logger, round_number, options)
    if letter is None:
        raise NoDecision("remediation", raw)
    return options[letter]


# ------------------------------------------------------------------ Ep102: training again with should-refuse requests
MAX_REFUSAL_TRAININGS = 2       # per task; they count towards the round cap
RETRAIN_SPARE_S = 180.0         # time kept after a further training for the rest of the check and serving stages


class Retrainer:
    """After a passed gate: train a further organ of the same size on the same training data plus requests the core wrote
    that must be declined, with training settings the core chooses again. The same registration gate judges it; the
    caller discards an organ that does not pass. The gate's own examples never include a should-refuse request."""

    def __init__(self, core, run: SkillRun, organ_params: int, train_examples: list, val_examples: list, seeds: list,
                 base_config_path: str, checkpoint_dir: Path, gate_fn, train_fn, device: str, logger, max_rounds: int,
                 vary_seed: bool, train_fit_fn=None, organ_config=None):
        self.organ_config = organ_config  # the open recipe's shape (2026-12-07); None: config_for_params(organ_params)
        self.core, self.run, self.organ_params = core, run, organ_params
        self.train_examples, self.val_examples, self.seeds = list(train_examples), list(val_examples), list(seeds)
        self.base_config_path, self.checkpoint_dir = base_config_path, Path(checkpoint_dir)
        self.gate_fn, self.train_fn, self.device, self.logger = gate_fn, train_fn, device, logger
        self.max_rounds, self.vary_seed, self.train_fit_fn = max_rounds, vary_seed, train_fit_fn
        self.done = 0

    @property
    def n_train(self) -> int:
        return len(self.train_examples)

    def left(self) -> int:
        """Further trainings the core may still ask for (round cap, own cap and the time the last training took)."""
        if self.run.deadline - self.run.now() < 1.5 * self.run.history[-1]["train_seconds"] + RETRAIN_SPARE_S:
            return 0
        return max(0, min(MAX_REFUSAL_TRAININGS - self.done, self.max_rounds - len(self.run.history)))

    def evidence(self) -> str:
        return self.run.evidence(self.organ_params)

    def __call__(self, requests: list, declined: str | dict, settings: Optional[dict] = None,
                 seed: Optional[int] = None) -> dict:
        """`declined` is one reply for every request, or {request: reply}. `settings` and `seed`, when given, are used
        as they are (dev test 2026-12-04: the ones of an earlier organ). Raises NoDecision (training settings)."""
        reply = declined.__getitem__ if isinstance(declined, dict) else (lambda _q: declined)
        round_number = len(self.run.history) + 1
        self.done += 1
        chosen = dict(settings) if settings is not None else {
            k: choose_setting(self.core, self.run, k, self.logger, round_number, self.organ_params) for k in SETTINGS}
        cfg = TrainConfig.from_yaml(self.base_config_path)
        for k, v in chosen.items():
            setattr(cfg, k, v)
        cfg.max_wall_clock_seconds = cl.MAX_TRAIN_WALL_CLOCK_S
        if seed is not None:
            cfg.seed = seed
        elif self.vary_seed:
            cfg.seed += round_number - 1
        seed_everything(cfg.seed)
        model, tokenizer = TinyLM(self.organ_config or config_for_params(self.organ_params)), ByteTokenizer()
        # one request in five is watched by the training's own validation loss, the rest are trained on
        train_pairs = ([(e.query, e.answer) for e in self.train_examples]
                       + [(q, reply(q)) for i, q in enumerate(requests) if i % 5 != 4])
        val_pairs = [(e.query, e.answer) for e in self.val_examples] + [(q, reply(q)) for q in requests[4::5]]
        tr = self.train_fn(model, tokenizer, train_pairs, val_pairs, cfg, self.checkpoint_dir / f"declining{self.done}",
                           device=self.device, **PLANNED_EPOCHS_RUN)
        maybe_log(self.logger, "train_result", round=round_number, organ_params=model.num_params(),
                  organ_target_params=self.organ_params, settings=chosen, seed=cfg.seed, pool_size=len(train_pairs),
                  epochs=tr.epochs_trained, steps=tr.steps_trained, wall_clock_seconds=tr.wall_clock_seconds,
                  best_val_loss=tr.best_val_loss, stop_reason=tr.stop_reason, supervisor_log=tr.supervisor_log,
                  declined_requests=len(requests))
        fit = {}
        if self.train_fit_fn is not None:
            sample = random.Random(f"declining:{round_number}:fit").sample(train_pairs,
                                                                           min(TRAIN_SAMPLE, len(train_pairs)))
            fit = {"train_accuracy": self.train_fit_fn(model, tokenizer, sample, self.device),
                   "train_sample": len(sample), "steps": tr.steps_trained}
        gate = self.gate_fn(model, tokenizer, self.seeds, self.val_examples, self.device)
        maybe_log(self.logger, "gate_result", round=round_number, passed=gate.passed, seed_accuracy=gate.seed_accuracy,
                  val_accuracy=gate.val_accuracy, user_val_accuracy=gate.user_val_accuracy)
        self.run.history.append({
            "round": round_number, "organ_params": self.organ_params, "pool_size": len(train_pairs),
            "batch_size": chosen["batch_size"], "lr": chosen["lr"], "weight_decay": chosen["weight_decay"],
            "planned_epochs": chosen["max_epochs"], "epochs": tr.epochs_trained, "best_val_loss": tr.best_val_loss,
            "best_epoch": getattr(tr, "best_epoch", None),
            "stop_reason": tr.stop_reason, "seed_accuracy": gate.seed_accuracy, "pool_val_accuracy": gate.val_accuracy,
            "user_val_accuracy": gate.user_val_accuracy, "label_seconds": 0.0,
            "train_seconds": tr.wall_clock_seconds, "seed": cfg.seed, **fit})
        return {"passed": bool(gate.passed), "checkpoint": str(tr.checkpoint_path),
                "seed_accuracy": gate.seed_accuracy, "val_accuracy": gate.val_accuracy,
                "user_val_accuracy": gate.user_val_accuracy}


# ------------------------------------------------------------------ loop
def run_core_decided_acquisition(
    core, registry, seeds: list[Example], skill_name: str, supply: InputSupply, gate_fn: Callable[..., UserGateResult],
    n_user_val: int, base_config_path: str, checkpoints_root: str | Path, deadline: float, menu_shift: int = 0,
    device: str = "cpu", logger=None, describe_fn=None, max_rounds: int = MAX_ROUNDS,
    now: Callable[[], float] = time.time, train_fn=train, register_fn: Optional[Callable] = None,
    size_fn: Optional[Callable] = None, attempts: int = 1, review=None, train_fit_fn: Optional[Callable] = None,
    notes_fn: Optional[Callable] = None, retrain_options: bool = False, vary_seed: bool = False,
    recipe_fn: Optional[Callable] = None,
) -> AcquisitionResult:
    """`core.amplify_input_supply` must already be `supply` (the caller sets and clears it). `register_fn` replaces
    `_register_new_organ` (same arguments) after a passed gate (Ep96: the core-owned card and answer check).

    Ep100, all opt-in: `attempts` replies per decision; `review` (organism.loop.label_review.LabelReview) lets the core
    judge its labels after every labelling and may end the task; `train_fit_fn(model, tokenizer, pairs, device)` is the
    organ's exact match on a sample of its training data, shown in later evidence; `notes_fn()` adds evidence lines;
    `retrain_options` adds two remediations.

    Ep101: with `vary_seed` the trainer seed of a task's n-th training is the configured seed plus n-1, so a retrain
    can differ.

    Ep102: a `register_fn` with `wants_retrainer` also gets a `Retrainer`, with which the core may train the organ again
    with should-refuse requests added to its training data.

    2026-12-07 (development phase, opt-in): `recipe_fn` (organism.loop.recipe_tool.RecipeTool) replaces the size and
    training-setting decisions of every round: the core writes the whole recipe, may try recipes side by side, and the
    kept recipe is trained. `size_fn` is then not used.

    2026-12-11 (development): a `recipe_fn` with `owns_loop` (organism.loop.experiment_loop.ExperimentLoop) runs the
    experiment loop before every full training: it may label more, review the labels, try recipes and stop, so the
    separate remediation menu is not asked, and the supervisor is shown what the chosen recipe's trial did."""
    from organism.loop.experiment_loop import LoopOps  # it imports this module
    maybe_log(logger, "seeds_collected", n=len(seeds), queries=[e.query for e in seeds], lifecycle="core_decided")
    def notes() -> list:
        return (list(notes_fn()) if notes_fn else []) + (review.evidence_lines() if review is not None else [])

    run = SkillRun(seeds, supply, n_user_val, deadline, now, attempts=attempts,
                   notes_fn=notes if notes_fn or review is not None else None, vary_seed=vary_seed)
    run.guide = getattr(recipe_fn, "guide", None)
    run.max_rounds = max_rounds
    size_fn = size_fn or choose_size
    st = run.state
    survival, mode, synth, rule = None, None, 0, None
    gate = None

    def label(n: int, **kw):
        t = now()
        worked = seeds if review is None else review.worked()
        calls0 = getattr(core, "call_count", None)
        res = core.amplify(worked, n_target=n, **kw)
        dt = now() - t
        if supply is not None and supply.calls:     # Ep115: the observed cost of this pass, for the cost lines
            supply.calls[-1]["seconds"] = round(dt, 1)
            supply.calls[-1]["model_calls"] = None if calls0 is None else core.call_count - calls0
        run.round_label_seconds += dt
        run.label_seconds += dt
        run.n_labelled += len(res.examples)
        return res

    def result(registered: bool, reason: Optional[str] = None, **kw) -> AcquisitionResult:
        return AcquisitionResult(registered=registered, reason=reason, gate=gate, amplify_survival_rate=survival,
                                 amplify_mode=mode, amplify_synthesis_attempts=synth, **kw)

    def reviewed(round_number: int, organ_params: Optional[int] = None) -> None:
        nonlocal rule, survival, mode, synth
        if review is None:
            return

        def relabel(n: int, strict: bool):
            nonlocal rule, survival, mode, synth
            supply.agree_extra = review.strict_agreement if strict else 0
            try:
                res = label(n)
            finally:
                supply.agree_extra = 0
            rule, survival, mode, synth = res.rule, res.survival_rate, res.mode, res.synthesis_attempts
            maybe_log(logger, "reamplify_fresh", n_target=n, n_examples=len(res.examples), mode=res.mode, strict=strict)
            return res

        st.pool = review.review(core, run, st.pool, rule, relabel, logger, round_number, organ_params)

    try:
        amount = choose_amount(core, run, "training examples", MIN_POOL, run.total_inputs, logger, 1)
        res = label(amount)
        rule, st.pool = res.rule, list(res.examples)
        survival, mode, synth = res.survival_rate, res.mode, res.synthesis_attempts
        maybe_log(logger, "amplify_outcome", n_target=amount, survival_rate=survival, mode=mode, n_examples=len(st.pool))
        reviewed(1)
        organ_params = None
        loop = recipe_fn if getattr(recipe_fn, "owns_loop", False) else None

        def split_pool() -> tuple[list, list]:
            split = max(1, int(len(st.pool) * (1 - DEFAULT_VAL_FRACTION)))
            seed_queries = {e.query for e in seeds}
            return st.pool[:split], [e for e in st.pool[split:] if e.query not in seed_queries]

        def label_more(amount: int, round_number: int, organ_params: Optional[int]) -> int:
            nonlocal survival, mode, synth
            seen = {e.query for e in st.pool}
            more = label(amount, rule_override=rule, extra_seen_queries=seen)
            before = len(st.pool)
            st.pool = st.pool + [e for e in more.examples if e.query not in seen]
            survival, mode, synth = more.survival_rate, more.mode, more.synthesis_attempts
            maybe_log(logger, "reamplify_merge", action="more_data", n_target=amount, n_before_merge=before,
                      n_new_survivors=len(more.examples), n_after_merge=len(st.pool))
            added = len(st.pool) - before
            reviewed(round_number, organ_params)
            return added

        def ask_again() -> str:
            got = review.ask_more(core, logger, "the experiment loop")
            st.pool = review.with_checked(st.pool)
            return got

        for round_number in range(1, max_rounds + 1):
            cfg = TrainConfig.from_yaml(base_config_path)
            if vary_seed:
                cfg.seed += round_number - 1
            trials_dir = Path(checkpoints_root) / skill_name / f"trials{round_number}"
            recipe = None
            if loop is not None:
                ops = LoopOps(
                    pool=lambda: st.pool, split=split_pool,
                    label_more=lambda n: label_more(n, round_number, organ_params),
                    review=None if review is None else (lambda: reviewed(round_number, organ_params)),
                    inputs_left=lambda: run.inputs_left,
                    label_state=lambda: sum(bool(c.get("fresh")) for c in supply.calls),
                    gate=lambda: gate,
                    user_answers=(lambda: []) if review is None else review.user_answers,
                    set_suspects=None if review is None else review.set_suspects,
                    ask=None if review is None or review.ask_more is None else ask_again,
                    ask_line=(lambda: "") if review is None else review.ask_line,
                    more_fact=supply.more_fact)
                recipe = loop(core, run, logger, round_number, seeds, cfg, trials_dir, ops)
                if recipe is None:
                    return result(False, "core chose to stop")
            train_examples, val_examples = split_pool()
            if not val_examples:
                return result(False, "not enough data for a held-out val split")
            if recipe_fn is not None:
                if loop is None:
                    recipe = recipe_fn(core, run, logger, round_number, train_examples, seeds, cfg, trials_dir)
                organ_params, chosen = recipe.params(), recipe.settings()
            else:
                if organ_params is None:
                    organ_params = size_fn(core, run, logger, round_number)
                chosen = {k: choose_setting(core, run, k, logger, round_number, organ_params) for k in SETTINGS}
            for k, v in chosen.items():
                setattr(cfg, k, v)
            cfg.max_wall_clock_seconds = cl.MAX_TRAIN_WALL_CLOCK_S
            seed_everything(cfg.seed)
            organ_config = recipe.config() if recipe is not None else config_for_params(organ_params)
            model, tokenizer = TinyLM(organ_config), ByteTokenizer()
            train_examples = train_examples + list(seeds)
            val_pairs = [(e.query, e.answer) for e in val_examples]
            tr = train_fn(model, tokenizer, [(e.query, e.answer) for e in train_examples], val_pairs, cfg,
                          Path(checkpoints_root) / skill_name, device=device, **PLANNED_EPOCHS_RUN)
            maybe_log(logger, "train_result", round=round_number, organ_params=model.num_params(),
                      organ_target_params=organ_params, settings=chosen, seed=cfg.seed, pool_size=len(st.pool),
                      epochs=tr.epochs_trained,
                      steps=tr.steps_trained, wall_clock_seconds=tr.wall_clock_seconds, best_val_loss=tr.best_val_loss,
                      stop_reason=tr.stop_reason, supervisor_log=tr.supervisor_log)
            fit = {}
            if train_fit_fn is not None:
                pairs = [(e.query, e.answer) for e in train_examples]
                sample = random.Random(f"{skill_name}:{round_number}:fit").sample(pairs, min(TRAIN_SAMPLE, len(pairs)))
                fit = {"train_accuracy": train_fit_fn(model, tokenizer, sample, device), "train_sample": len(sample),
                       "steps": tr.steps_trained}
                maybe_log(logger, "train_fit", round=round_number, **fit)
            gate = gate_fn(model, tokenizer, seeds, val_examples, device)
            maybe_log(logger, "gate_result", round=round_number, passed=gate.passed, seed_accuracy=gate.seed_accuracy,
                      val_accuracy=gate.val_accuracy, user_val_accuracy=gate.user_val_accuracy)
            run.history.append({
                "round": round_number, "organ_params": organ_params, "pool_size": len(st.pool),
                "batch_size": chosen["batch_size"], "lr": chosen["lr"], "weight_decay": chosen["weight_decay"],
                "planned_epochs": chosen["max_epochs"], "epochs": tr.epochs_trained, "best_val_loss": tr.best_val_loss,
            "best_epoch": getattr(tr, "best_epoch", None),
                "stop_reason": tr.stop_reason, "seed_accuracy": gate.seed_accuracy, "pool_val_accuracy": gate.val_accuracy,
                "user_val_accuracy": gate.user_val_accuracy, "label_seconds": run.round_label_seconds,
                "train_seconds": tr.wall_clock_seconds, "seed": cfg.seed, **fit,
                **({"recipe": recipe.text()} if recipe is not None else {})})
            run.round_label_seconds = 0.0
            if gate.passed:
                more = {}
                if getattr(register_fn, "wants_retrainer", False):
                    more["retrainer"] = Retrainer(
                        core, run, organ_params, train_examples, val_examples, seeds, base_config_path,
                        Path(checkpoints_root) / skill_name, gate_fn, train_fn, device, logger, max_rounds, vary_seed,
                        train_fit_fn, organ_config=organ_config if recipe is not None else None)
                (register_fn or _register_new_organ)(
                    core, registry, skill_name, seeds, val_pairs, train_examples, tr, gate,
                    survival if survival is not None else 0.0, device, logger, describe_fn=describe_fn, **more)
                return result(True, skill_name=skill_name, train_examples=train_examples, val_examples=val_examples)
            if round_number == max_rounds:
                return result(False, f"round safety cap {max_rounds} reached")
            if loop is not None:  # the loop itself decides what follows a failed gate
                continue
            extra = ()
            if retrain_options:
                extra = tuple(x for x in RETRAIN_REMEDIATIONS if (x[0] != "check_labels" or review is not None)
                              and (x[0] != "retrain" or recipe_fn is None))  # with a recipe, "resize" covers it
            action = choose_action(core, run, gate, organ_params, menu_shift, logger, round_number, extra,
                                   recipe=recipe_fn is not None)
            if action == "give_up":
                return result(False, "core chose to stop")
            if action == "more_data":
                amount = choose_amount(core, run, "additional training examples", 1, run.inputs_left, logger,
                                       round_number, organ_params)
                label_more(amount, round_number, organ_params)
            elif action == "reamplify":
                amount = choose_amount(core, run, "training examples for a fresh set", MIN_POOL, run.total_inputs, logger,
                                       round_number, organ_params)
                fresh = label(amount)
                rule, st.pool = fresh.rule, list(fresh.examples)
                survival, mode, synth = fresh.survival_rate, fresh.mode, fresh.synthesis_attempts
                if review is not None:
                    st.pool = review.with_checked(st.pool)
                maybe_log(logger, "reamplify_fresh", n_target=amount, n_examples=len(st.pool), mode=fresh.mode)
                reviewed(round_number, organ_params)
            elif action == "check_labels":
                reviewed(round_number, organ_params)
            elif action == "resize" and recipe_fn is None:  # with a recipe, every round writes a new one
                organ_params = size_fn(core, run, logger, round_number, exclude=organ_params)
    except Declined as exc:
        maybe_log(logger, "declined", reason=str(exc))
        return result(False, str(exc))
    except NoDecision as exc:
        maybe_log(logger, "no_decision", kind=exc.kind, raw_output=exc.raw)
        return result(False, str(exc))
    return result(False, "no round ran")
