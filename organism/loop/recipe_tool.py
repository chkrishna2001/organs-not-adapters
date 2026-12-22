"""Open recipe and side-by-side trials (2026-12-07, development phase; design and fixed choices in
docs/analysis/phase3-remediation-experiments/trial_tool_dev.md).

The core writes the organ's whole recipe (layers, width, heads, weight-shared recursion steps, learning rate, planned
epochs, batch size, weight decay), with reasoning before the final lines. There is no size range: a recipe is limited
only physically, by the free GPU memory (checked by arithmetic, then by a measured training step) and by time, and both
are shown to the core as facts. Before the full training the core may try 2 or 3 recipes: code trains each from scratch,
briefly, under a time budget the core is shown, and scores it by exact match on a set-aside part of the core's OWN
training examples (never the user's validation or must-refuse examples, never the pool's validation split or the seed
examples that the registration gate uses). The core sees the table, reasons, and keeps one, or tries another batch while
batches are left. Code never picks, ranks, suggests or substitutes a recipe; the registration gate is unchanged.
"""
from __future__ import annotations

import copy
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch

from organism.core import prompts
from organism.loop import decide as dc
from organism.loop.core_decided import HARD_MAX_EPOCHS, NoDecision
from organism.loop.guide import consult
from organism.loop import core_lifecycle as cl
from organism.loop.reask import ask_until
from organism.loop.session_log import maybe_log
from organism.organs.model import TinyLM, TinyLMConfig
from organism.organs.sizing import count_params
from organism.organs.tokenizer import IGNORE_INDEX, ByteTokenizer
from organism.organs.model import TinyLMConfig
from organism.organs.trainer import TrainConfig, train

# Fixed by the harness for now (each listed, with the plan to hand it over, in trial_tool_dev.md)
TRIAL_SECONDS = 90             # wall-clock budget of one trial
SET_ASIDE_SHARE = 0.2          # of the pool's training part, scored and not trained on in a trial
MAX_SCORED = 200               # at most this many set-aside examples are scored
MIN_SCORED = 5                 # below this no trial is offered
MIN_TRIALS, MAX_TRIALS = 2, 3  # recipes per trial batch
MAX_TRIAL_BATCHES = 2          # trial batches per recipe decision
TRIAL_EVAL_EVERY = 10          # steps between the trial's loss evaluations (the time budget is checked there)
BYTES_PER_PARAM = 16           # fp32 weights, gradients and two AdamW moments
PROBE_STEPS = 3
GENERATE_TOKENS = 256        # as trainer.generate_answer, which the gate uses
RECIPE_TOKENS = 200
KEEP_TOKENS = 12
KEYS = ("layers", "width", "heads", "recur", "lr", "epochs", "batch", "wd")
OPTIONAL_KEYS = ("seed",)    # core guide: the random start of a training; absent = the harness's fixed seed
WHOLE = {"layers", "width", "heads", "recur", "epochs", "batch", "seed"}
_PAIR_RE = re.compile(r"([A-Za-z_]+)\s*[=:]\s*([0-9.eE+\-]+)")
_KEEP_RE = re.compile(r"KEEP\s*#?\s*([0-9]+)\.?", re.IGNORECASE)
_TRY_RE = re.compile(r"TRY\.?", re.IGNORECASE)


@dataclass(frozen=True)
class Recipe:
    layers: int
    width: int
    heads: int
    recur: int
    lr: float
    epochs: int
    batch: int
    wd: float
    seed: int = 0          # 0 = the harness's fixed seed (training.yaml)

    def config(self) -> TinyLMConfig:
        return TinyLMConfig(d_model=self.width, n_layers=self.layers, n_heads=self.heads, d_ff=4 * self.width,
                            n_recur=self.recur)

    def params(self) -> int:
        return count_params(self.config())

    def text(self) -> str:
        return (f"layers={self.layers} width={self.width} heads={self.heads} recur={self.recur} lr={self.lr:g} "
                f"epochs={self.epochs} batch={self.batch} wd={self.wd:g}" + (f" seed={self.seed}" if self.seed else ""))

    def settings(self) -> dict:
        """The training settings, under the keys of core_decided.SETTINGS."""
        out = {"batch_size": self.batch, "lr": self.lr, "weight_decay": self.wd, "max_epochs": self.epochs}
        if self.seed:
            out["seed"] = self.seed
        return out


def parse_recipe(line: str) -> tuple[Optional[Recipe], Optional[str]]:
    """(recipe, None) or (None, why). The line holds RECIPE and every key once as key=value, nothing else."""
    body = line.strip().strip("`*").strip()
    if not body.upper().startswith("RECIPE"):
        return None, f"the line {line.strip()[:120]!r} does not start with RECIPE"
    body = body[len("RECIPE"):]
    pairs = _PAIR_RE.findall(body)
    rest = _PAIR_RE.sub("", body).replace(",", " ").replace(";", " ").strip()
    if rest:
        return None, f"the line {line.strip()[:120]!r} holds text that is not key=value: {rest[:60]!r}"
    found: dict = {}
    for key, value in pairs:
        key = key.lower()
        if key not in KEYS and key not in OPTIONAL_KEYS:
            return None, f"the line {line.strip()[:120]!r} names an unknown part {key!r}"
        if key in found:
            return None, f"the line {line.strip()[:120]!r} gives {key} twice"
        found[key] = value
    missing = [k for k in KEYS if k not in found]
    if "seed" in found and int(float(found["seed"])) < 0:
        return None, f"in the line {line.strip()[:120]!r}, seed must not be negative"
    if missing:
        return None, f"the line {line.strip()[:120]!r} lacks {', '.join(missing)}"
    v: dict = {}
    for key, value in found.items():
        try:
            v[key] = int(value) if key in WHOLE else float(value)
        except ValueError:
            return None, (f"in the line {line.strip()[:120]!r}, {key}={value} is not a "
                          f"{'whole' if key in WHOLE else 'decimal'} number")
    for key in ("layers", "width", "heads", "recur", "epochs", "batch"):
        if v[key] < 1:
            return None, f"in the line {line.strip()[:120]!r}, {key} must be at least one"
    if not 0 < v["lr"] < float("inf"):
        return None, f"in the line {line.strip()[:120]!r}, lr must be above zero"
    if v["wd"] < 0:
        return None, f"in the line {line.strip()[:120]!r}, wd must not be negative"
    if v["width"] % v["heads"] or (v["width"] // v["heads"]) % 2:
        return None, (f"in the line {line.strip()[:120]!r}, width / heads must be a whole even number, but "
                      f"{v['width']} / {v['heads']} = {v['width'] / v['heads']:g}")
    if v["epochs"] > HARD_MAX_EPOCHS:
        return None, f"in the line {line.strip()[:120]!r}, epochs is past {HARD_MAX_EPOCHS}"
    return Recipe(**v), None


def parse_recipes(raw: str, low: int, high: int) -> tuple[Optional[list[Recipe]], Optional[str]]:
    """The RECIPE lines of a reply (other lines, such as a repeated header, are ignored); between low and high of them,
    each readable."""
    lines = [x for x in raw.splitlines() if x.strip().strip("`*").strip().upper().startswith("RECIPE")]
    if not low <= len(lines) <= high:
        need = str(low) if low == high else f"{low} to {high}"
        return None, f"it holds {len(lines)} RECIPE lines, and {need} are needed"
    out = []
    for line in lines:
        recipe, why = parse_recipe(line)
        if recipe is None:
            return None, why
        out.append(recipe)
    return out, None


def parse_keep(raw: str, n: int, may_try: bool) -> tuple[Optional[object], Optional[str]]:
    """("TRY") or the kept recipe number, or (None, why)."""
    text = raw.strip().strip("`*").strip()
    m = _KEEP_RE.fullmatch(text)
    if m:
        k = int(m.group(1))
        return (k, None) if 1 <= k <= n else (None, f"there is no recipe {k}")
    if may_try and _TRY_RE.fullmatch(text):
        return "TRY", None
    return None, "it is not one line of the form KEEP <recipe number>" + (" or TRY" if may_try else "")


# ------------------------------------------------------------------ physical facts
def free_mb(device: str) -> Optional[int]:
    if not str(device).startswith("cuda"):
        return None
    torch.cuda.empty_cache()
    return round(torch.cuda.mem_get_info(torch.device(device))[0] / 1e6)


def physical_check(recipe: Recipe, seq_len: int, device: str) -> dict:
    """Does the recipe fit in the free GPU memory at its batch size, and how long is one training step? First by
    arithmetic (nothing is built when the weights and optimizer state alone exceed the free memory), then by timed
    training steps on random bytes."""
    params = recipe.params()
    cuda = str(device).startswith("cuda")
    out: dict = {"params": params, "free_mb": free_mb(device), "fits": True, "why": None}
    need_mb = params * BYTES_PER_PARAM / 1e6
    out["state_mb"] = round(need_mb)
    if cuda and need_mb > out["free_mb"]:
        out.update(fits=False, why=f"its weights, gradients and optimizer state alone need about {need_mb:,.0f} MB")
        return out
    model = optimizer = None
    try:
        torch.manual_seed(0)
        model = TinyLM(recipe.config()).to(device)
        model.train()
        if cuda:
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr)
        ids = torch.randint(0, 256, (recipe.batch, seq_len), device=device)
        labels = ids.clone()
        labels[:, : seq_len // 2] = IGNORE_INDEX
        t = 0.0
        for step in range(PROBE_STEPS + 1):
            if step == 1:
                if cuda:
                    torch.cuda.synchronize(device)
                t = time.time()
            _, loss = model(ids, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if cuda:
            torch.cuda.synchronize(device)
            out["peak_mb"] = round((torch.cuda.max_memory_allocated(device) - base) / 1e6 + params * 4 / 1e6)
        out["step_seconds"] = (time.time() - t) / PROBE_STEPS
    except torch.cuda.OutOfMemoryError:
        out.update(fits=False, why=f"a training step at batch size {recipe.batch} ran out of GPU memory")
    finally:
        model = optimizer = None
        if cuda:
            torch.cuda.empty_cache()
    return out


@torch.no_grad()
def score_exact(model: TinyLM, tokenizer: ByteTokenizer, pairs: list, device: str,
                max_new_tokens: int = GENERATE_TOKENS) -> int:
    """How many pairs the model answers exactly, greedily: the same answers as trainer.generate_answer, computed in
    batches of prompts of equal length (no padding). A row stops being generated once it has its end token or its bytes
    so far are no longer a prefix of the expected answer (no later token can then make it exact)."""
    model.eval()
    model.to(device)
    groups: dict = {}
    for q, a in pairs:
        groups.setdefault(len(tokenizer.encode_prompt(q)), []).append((q, a))
    right = 0
    for _n, items in groups.items():
        for i in range(0, len(items), 64):
            chunk = items[i:i + 64]
            ids = torch.tensor([tokenizer.encode_prompt(q) for q, _a in chunk], dtype=torch.long, device=device)
            start = ids.shape[1]
            want = [a.encode("utf-8") for _q, a in chunk]

            def settled(row: list, target: bytes) -> bool:
                if tokenizer.eos_id in row:
                    return True
                got = bytes(t for t in row if 0 <= t <= 255)
                return not target.startswith(got)

            for _ in range(max_new_tokens):
                context = ids[:, -model.config.context_len:]
                logits, _ = model(context)
                ids = torch.cat([ids, logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=-1)
                rows = ids[:, start:].tolist()
                if all(settled(r, w) for r, w in zip(rows, want)):
                    break
            for row, (_q, a) in zip(ids[:, start:].tolist(), chunk):
                if tokenizer.eos_id in row:
                    row = row[:row.index(tokenizer.eos_id)]
                right += tokenizer.decode(row) == a
    return right


# ------------------------------------------------------------------ the tool
def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f}"


def _duration(seconds: float) -> str:
    return f"{seconds:.0f} seconds" if seconds < 120 else f"{seconds / 60:.1f} minutes"


class RecipeTool:
    """One skill's recipe decisions. Call it once per round (from run_core_decided_acquisition's `recipe_fn`). `records`
    receives one entry per decision: every prompt, reasoning, reply, trial and the kept recipe."""

    def __init__(self, device: str, records: list, attempts: int = 1, train_fn=train,
                 physical_fn: Callable = physical_check, score_fn: Callable = score_exact,
                 trial_seconds: Optional[float] = None, max_batches: Optional[int] = None,
                 now: Callable[[], float] = time.time, on_trial: Optional[Callable[[dict], None]] = None, guide=None):
        self.guide = guide  # organism.loop.guide.TrainingGuide the core may read before each decision
        self.device, self.records, self.attempts = device, records, attempts
        self.train_fn, self.physical_fn, self.score_fn = train_fn, physical_fn, score_fn
        self.trial_seconds = TRIAL_SECONDS if trial_seconds is None else trial_seconds
        self.max_batches = MAX_TRIAL_BATCHES if max_batches is None else max_batches
        self.now = now
        self.on_trial = on_trial or (lambda _t: None)
        self.trials: list[dict] = []  # every trial of this skill, numbered from 1 in order

    # ---------------------------------------------------------- what the core is shown
    def table(self, trials: list[dict], scores: Optional[list] = None) -> str:
        """The trial rows. `scores`, if given, replaces the score column (read-only replays only)."""
        if not trials:
            return "none"
        rows = []
        for i, t in enumerate(trials):
            r: Recipe = t["recipe"]
            head = f"{t['number']}: {r.text()} | {t['params']:,} parameters"
            if not t["fits"]:
                rows.append(f"{head} | does not fit, not trained: {t['why']}; GPU memory free {t['free_mb']} MB")
                continue
            if t.get("error"):
                rows.append(f"{head} | trial failed: {t['error']}")
                continue
            right = t["right"] if scores is None else scores[i]
            stop = {"wall_clock_cap": "stopped by the time budget", "epoch_budget": "all planned epochs done"}.get(
                t["stop_reason"], t["stop_reason"])
            mem = f" | GPU memory {t['peak_mb']} of {t['free_mb']} MB" if t.get("peak_mb") is not None else ""
            # shortened 2026-12-08 (open problem 4), after the stop rule of the harder-task run was written
            at = ("at the end (losses not measured: fewer than {n} steps)".format(n=TRIAL_EVAL_EVERY)
                  if t["train_loss"] is None else
                  f"at its lowest loss on them ({t.get('best_val_loss')}, epoch {t.get('best_epoch')})")
            end = "" if t["train_loss"] is None else f"; loss on them at the end {t['val_loss']}"
            on_user = (f" | on the user's own answers (never trained on in this trial): {t['user_right']} of {t['n_user']}"
                       if t.get("n_user") else "")
            rows.append(f"{head} | round {t['round']} | score {right} of {t['n_scored']} exact "
                        f"({right / t['n_scored']:.0%}) {at}{on_user} | ran {t['epochs']} epochs in {t['seconds']:.0f} s, "
                        f"{stop}{end}{mem} | all {r.epochs} epochs on all {t['n_train_full']} examples: about "
                        f"{_duration(t['full_seconds'])}")
        return "\n".join(rows)

    def head(self, run, n_trial_train: int, n_score: int, seeds: list, n_train: int, shown: list[dict]) -> str:
        free = free_mb(self.device)
        return prompts.RECIPE_HEAD_TEMPLATE.format(
            hard_epochs=HARD_MAX_EPOCHS, free_mb=f"{free:,} MB" if free is not None else "none (no GPU: CPU only)",
            minutes_left=max(0, int((run.deadline - run.now()) // 60)), train_cap_min=_minutes(cl.MAX_TRAIN_WALL_CLOCK_S),
            trial_seconds=f"{self.trial_seconds:g}", n_trial_train=n_trial_train, n_seeds=len(seeds), n_score=n_score,
            n_train=n_train, examples="\n".join(f"{e.query} -> {e.answer}" for e in seeds), evidence=run.evidence(),
            trials=self.table(shown))

    # ---------------------------------------------------------- one reasoned decision (decide.py pattern)
    def _decide(self, core, base: str, rule: str, parse, tokens: int, record: dict, kind: str, logger,
                round_number: int):
        base += consult(self.guide, core, base, logger, kind, round_number)
        thought = core.generate(f"{base}\n{dc.REASON_REQUEST}\n", temperature=0.0, max_new_tokens=dc.REASON_TOKENS)
        prompt = base + dc._THEN.format(reasoning=thought) + rule
        value, raw, sent, rejected = ask_until(core, prompt, parse, tokens, self.attempts)
        step = {"kind": kind, "base": base, "reasoning": thought, "raw": raw, "rejected": rejected,
                "prompt": sent, "value": None}
        record["steps"].append(step)
        maybe_log(logger, "core_decision", kind=kind, round=round_number, prompt=sent, raw_output=raw,
                  parsed=None if value is None else str(value), consumed=value is not None, reasoning=thought,
                  rejected=rejected)
        if value is None:
            raise NoDecision(kind, raw)
        step["value"] = value if isinstance(value, (int, str)) else [r.text() for r in value]
        return value

    # ---------------------------------------------------------- trials
    def _trial(self, recipe: Recipe, number: int, round_number: int, train_pairs: list, score_pairs: list,
               n_train_full: int, seq_len: int, base_cfg: TrainConfig, checkpoint_dir: Path,
               user_pairs: Optional[list] = None, predict: Optional[list] = None) -> dict:
        """`user_pairs` (Ep115): the user's own answers, never in `train_pairs`; the trained state is also scored on them.
        `predict` (core guide): inputs the trained state is asked about; t["predictions"] maps each to its reply."""
        t: dict = {"number": number, "round": round_number, "recipe": recipe, "n_scored": len(score_pairs),
                   "n_train_full": n_train_full}
        t.update(self.physical_fn(recipe, seq_len, self.device))
        if not t["fits"]:
            return t
        cfg = copy.deepcopy(base_cfg)
        cfg.batch_size, cfg.lr, cfg.weight_decay, cfg.max_epochs = recipe.batch, recipe.lr, recipe.wd, recipe.epochs
        cfg.max_wall_clock_seconds = self.trial_seconds
        cfg.eval_every_n_steps = TRIAL_EVAL_EVERY
        if recipe.seed:
            cfg.seed = recipe.seed
        model = None
        try:
            torch.manual_seed(cfg.seed)
            model = TinyLM(recipe.config())
            tr = self.train_fn(model, ByteTokenizer(), train_pairs, score_pairs, cfg, checkpoint_dir / f"trial{number}",
                               device=self.device, supervisor=lambda _rows: "continue",
                               supervise_every_evals=10 ** 9, hard_max_epochs=HARD_MAX_EPOCHS, save_checkpoints=False)
            rows = tr.loss_rows or [{}]
            t.update(epochs=tr.epochs_trained, steps=tr.steps_trained, seconds=tr.wall_clock_seconds,
                     stop_reason=tr.stop_reason, train_loss=rows[-1].get("train_loss"),
                     val_loss=rows[-1].get("val_loss"), best_epoch=getattr(tr, "best_epoch", 0),
                     best_step=getattr(tr, "best_step", 0),
                     best_val_loss=round(float(tr.best_val_loss), 4) if tr.loss_rows else None)
                # the model is the state at the lowest loss on the scored examples (train(save_checkpoints=False)
                # loads it back), as the full training's best.pt is: that state is what is scored (2026-12-08)
            t["right"] = self.score_fn(model, ByteTokenizer(), score_pairs, self.device)
            if predict:
                from organism.organs.trainer import generate_answer
                t["predictions"] = {q: generate_answer(model, ByteTokenizer(), q, self.device, GENERATE_TOKENS).strip()
                                    for q in predict}
            if user_pairs:
                t["user_right"] = self.score_fn(model, ByteTokenizer(), user_pairs, self.device)
                t["n_user"] = len(user_pairs)
            step_s = tr.wall_clock_seconds / max(1, tr.steps_trained)
            t["full_seconds"] = math.ceil(n_train_full / recipe.batch) * recipe.epochs * step_s
        except torch.cuda.OutOfMemoryError:
            t.update(fits=False, why=f"the trial ran out of GPU memory at batch size {recipe.batch}")
        except Exception as exc:  # noqa: BLE001 -- the core is told; the decision goes on
            t["error"] = repr(exc)[:300]
        finally:
            model = None
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()
        return t

    # ---------------------------------------------------------- the decision
    def __call__(self, core, run, logger, round_number: int, train_examples: list, seeds: list,
                 base_cfg: TrainConfig, checkpoint_dir: Path) -> Recipe:
        """`train_examples` is the pool's training part (no seed example, no validation example). Returns the kept
        recipe. Raises NoDecision."""
        record: dict = {"round": round_number, "steps": [], "trials": [], "kept": None}
        self.records.append(record)
        seed_queries = {e.query for e in seeds}
        own = [e for e in train_examples if e.query not in seed_queries]
        order = list(range(len(own)))
        random.Random(f"recipe-trials:{round_number}").shuffle(order)
        n_score = min(MAX_SCORED, int(len(own) * SET_ASIDE_SHARE))
        score_pairs = [(own[i].query, own[i].answer) for i in order[:n_score]]
        trial_train = [(own[i].query, own[i].answer) for i in order[n_score:]] + [(e.query, e.answer) for e in seeds]
        n_train_full = len(own) + len(seeds)
        longest = max(len(q.encode("utf-8")) + len(a.encode("utf-8")) + 3 for q, a in trial_train + score_pairs)
        seq_len = min(TinyLMConfig.context_len, longest)
        record.update(n_score=n_score, n_trial_train=len(trial_train), n_train_full=n_train_full,
                      score_queries=[q for q, _a in score_pairs])
        shown = [t for t in self.trials]  # earlier rounds' trials of this skill

        def head() -> str:
            return self.head(run, len(trial_train), n_score, seeds, n_train_full, shown)

        if n_score < MIN_SCORED:
            base = head() + prompts.RECIPE_ONLY_QUESTION
            (recipe,) = self._decide(core, base, prompts.RECIPE_ONLY_RULE, lambda raw: parse_recipes(raw, 1, 1),
                                     RECIPE_TOKENS, record, "recipe_only", logger, round_number)
            record["kept"] = recipe.text()
            return recipe

        count = f"{MIN_TRIALS} or {MAX_TRIALS}"
        batches_left = self.max_batches
        new: list[dict] = []
        while True:
            if batches_left > 0:
                base = head() + prompts.RECIPE_PROPOSE_QUESTION.format(count=count, batches_left=batches_left)
                recipes = self._decide(core, base, prompts.RECIPE_PROPOSE_RULE.format(count=count),
                                       lambda raw: parse_recipes(raw, MIN_TRIALS, MAX_TRIALS), RECIPE_TOKENS * MAX_TRIALS,
                                       record, "recipe_propose", logger, round_number)
                batches_left -= 1
                for recipe in recipes:
                    t = self._trial(recipe, len(self.trials) + 1, round_number, trial_train, score_pairs, n_train_full,
                                    seq_len, base_cfg, Path(checkpoint_dir))
                    self.trials.append(t)
                    shown.append(t)
                    new.append(t)
                    record["trials"].append({k: (v.text() if isinstance(v, Recipe) else v) for k, v in t.items()})
                    maybe_log(logger, "recipe_trial", **record["trials"][-1])
                    self.on_trial(record["trials"][-1])
            may_try = batches_left > 0
            or_try = " or TRY to try another batch of recipes first" if may_try else ""
            base = head() + prompts.RECIPE_KEEP_QUESTION.format(or_try=", or do you try another batch first" if may_try
                                                                else "")
            numbers = {t["number"]: t for t in shown}

            def read(raw: str):
                value, why = parse_keep(raw, max(numbers), may_try)
                if value is None or value == "TRY":
                    return value, why
                if value not in numbers or not numbers[value]["fits"] or numbers[value].get("error"):
                    return None, f"recipe {value} cannot be kept: it was not trained"
                return value, None

            choice = self._decide(core, base, prompts.RECIPE_KEEP_RULE.format(or_try=or_try), read, KEEP_TOKENS, record,
                                  "recipe_keep", logger, round_number)
            if choice == "TRY":
                continue
            kept: Recipe = numbers[choice]["recipe"]
            record.update(kept=kept.text(), kept_number=choice)
            return kept


def make_recipe_fn(device: str, records: list, **kw) -> RecipeTool:
    return RecipeTool(device, records, **kw)
