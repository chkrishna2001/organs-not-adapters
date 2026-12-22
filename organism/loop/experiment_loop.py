"""The experiment loop (2026-12-11, development phase; record in
docs/analysis/phase3-remediation-experiments/experiment_loop_dev.md).

After the first labelling and its label review, one loop replaces the separate one-off decisions (recipe proposals, keep,
the remediation menu after a failed gate, top-up amount, relabelling). Each turn the core reads everything so far and
chooses one action: try recipes for a time it states, label more of the user's inputs, review or replace its labels,
train one tried recipe in full, or stop. Scores accumulate across turns and rounds; the core keeps or discards by naming
the recipe to train. A proposal or an action that cannot be used goes back to the core as a line of the history and the loop goes on
(an unreadable action also costs one action).

Code never picks, ranks or substitutes. The registration gate, the user's held-out examples and the core's weights are
untouched. Resource caps (listed in the record): actions per task, trials per turn, the skill's time budget.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from organism.core.fit import fit
from organism.core import prompts
from organism.loop import core_lifecycle as cl
from organism.loop import case_tools
from organism.loop import knowledge
from organism.loop import recipe_tool as rt
from organism.loop.core_decided import HARD_MAX_EPOCHS, USER_VAL_THRESHOLD, NoDecision
from organism.loop.decide import rotate
from organism.loop.diagnosis import render_failure_block
from organism.loop.session_log import maybe_log

SEED_LINE = ("\nA recipe line may also end with seed=<whole number>, the random start of its training (it changes the "
             "starting weights and the order of the examples; without it the harness's fixed seed is used).\n")
MAX_LOOP_ACTIONS = 16      # experiment actions per task; after them only training a tried recipe or stopping
MAX_TRIALS_PER_TURN = 3
MIN_TRIAL_SECONDS = 10
CURVE_FRACTIONS = (0.25, 0.5, 1.0)   # Ep115: the parts of the trial's training examples the score-against-volume tool uses
MIN_CURVE_EXAMPLES = 20
SUSPECT_FOLDS = 3                    # core guide: trainings of the suspect finder, each predicting a third it did not train on
MIN_FOLD = 7                         # examples a fold must hold at least
POST_TRAIN_RESERVE_S = 900           # Ep115 (fixed by the harness): the registration test, the card and the check stage
COMMAND_TOKENS = 16
# Forms of an action reply whose meaning is clear (2026-12-12, the user: accept them; do not guess at unclear ones). Each
# row is (form, how it is read). Anything else is refused and returned to the core.
_FIELD = r"(layers|width|heads|recur|lr|epochs|batch|wd)\s*="
_APPENDED_RE = re.compile(rf"(RECIPE\b|SECONDS\b|{_FIELD})", re.IGNORECASE)     # a line of a recipe, after TRY
_COMMAND_RE = re.compile(r"(TRY|CHECK|STOP|ASK)\.?|(MORE|TRAIN|CURVE|SUSPECTS)\s*#?\s*([0-9][0-9,]*)\.?", re.IGNORECASE)
_TRY_NUMBERS_RE = re.compile(r"TRY\s*[:#=-]?\s*(?:recipes?\s*)?#?[0-9]+(?:(?:\s*,\s*|\s+)#?[0-9]+)*\.?", re.IGNORECASE)
_TRY_RECIPE_RE = re.compile(rf"TRY\s*[:=-]?\s*(RECIPE\b|{_FIELD}).*", re.IGNORECASE)
_MORE_RE = re.compile(r"MORE\s*[:=]?\s*<?\s*([0-9][0-9,]*)\s*>?(?:\s+(?:more\s+)?(?:inputs?|examples?|labels?))?\.?",
                      re.IGNORECASE)
_TRAIN_RE = re.compile(r"TRAIN\s*[:=]?\s*(?:recipe\s*)?[#<]?\s*([0-9]+)\s*>?\.?", re.IGNORECASE)
_CHECK_RE = re.compile(r"CHECK\s+(?:the\s+|my\s+)?labels\.?", re.IGNORECASE)
_ECHOES = (("TRY", "TRY = try recipes now"), ("TRY", "TRY = train one recipe in full"),
           ("CHECK", "CHECK = look at the quality"), ("STOP", "STOP = this skill is not learned"),
           ("ASK", "ASK = go back to asking the user"))
_OTHER_ACTION_RE = re.compile(r"\b(MORE|CHECK|TRAIN|STOP|CURVE|SUSPECTS|ASK)\b")
_CURVE_RE = re.compile(r"CURVE\s*[:=]?\s*(?:recipe\s*)?[#<]?\s*([0-9]+)\s*>?\.?", re.IGNORECASE)
_SUSPECTS_RE = re.compile(r"SUSPECTS\s*[:=]?\s*(?:recipe\s*)?[#<]?\s*([0-9]+)\s*>?\.?", re.IGNORECASE)
_SECONDS_RE = re.compile(r"SECONDS\s*[=:]?\s*([0-9]+)\.?", re.IGNORECASE)


@dataclass
class LoopOps:
    """What the loop may do to the data; supplied by the acquisition run."""
    pool: Callable[[], list]                      # the training pool (accepted labels and the user's answers)
    split: Callable[[], tuple]                    # (training part, pool validation part) of the pool as it is now
    label_more: Callable[[int], int]              # label n more inputs, then the label review; returns examples added
    review: Optional[Callable[[], None]]          # the label review (check, relabel); None without one
    inputs_left: Callable[[], int]
    label_state: Callable[[], int]                # counts the fresh labellings: it changes when labels are replaced
    gate: Callable[[], object]                    # the latest failed gate result, or None
    user_answers: Callable[[], list] = field(default=lambda: [])   # Ep115: [(input, the user's answer)] trials are scored on
    set_suspects: Optional[Callable[[list, list], None]] = None    # core guide: (lines shown, inputs) of the suspect list
    ask: Optional[Callable[[], str]] = None       # core guide: go back to asking the user; returns what came of it
    ask_line: Callable[[], str] = field(default=lambda: "")        # what can still be asked; "" = nothing
    more_fact: Callable[[], str] = field(default=lambda: "")       # what else is true about getting more inputs


def read_form(raw: str) -> tuple[Optional[str], str]:
    """(the action line in its exact form, how the reply was read) or (None, why it is unclear)."""
    text = raw.strip().strip("`*\"'").strip()
    unclear = ("it is not one line holding only one of the actions in the form shown (recipes and times are not part of "
               "an action; they are asked for afterwards)")
    if _COMMAND_RE.fullmatch(text):
        return text, "exact"
    for word, echo in _ECHOES:
        if text.startswith(echo) and "\n" not in text:
            return word, "the menu line copied; read as its action word"
    first, *rest = [x.strip().strip("`*").strip() for x in text.splitlines()] or [""]
    rest = [x for x in rest if x]
    recipe_lines = all(_APPENDED_RE.match(x) for x in rest) and not any(_OTHER_ACTION_RE.search(x) for x in rest)
    if rest and not recipe_lines:
        return None, unclear
    if first.rstrip(".:").upper() == "TRY":
        return "TRY", "TRY with recipe lines after it; the lines were not used" if rest else "TRY with punctuation"
    if _TRY_NUMBERS_RE.fullmatch(first):
        return "TRY", "TRY with numbers after it; the numbers were not used"
    if _TRY_RECIPE_RE.fullmatch(first) and not _OTHER_ACTION_RE.search(first):
        return "TRY", "TRY with a recipe on the same line; the recipe was not used"
    if rest:
        return None, unclear
    for pattern, word in ((_MORE_RE, "MORE"), (_TRAIN_RE, "TRAIN"), (_CURVE_RE, "CURVE"), (_SUSPECTS_RE, "SUSPECTS")):
        m = pattern.fullmatch(first)
        if m:
            return f"{word} {m.group(1)}", f"{word} with its number written another way"
    if _CHECK_RE.fullmatch(first):
        return "CHECK", "CHECK with the word labels"
    return None, unclear


def parse_command(raw: str, allowed: set, inputs_left: int, trainable: set,
                  more_fact: str = "") -> tuple[Optional[str], Optional[str]]:
    """("TRY" | "CHECK" | "ASK" | "STOP" | "MORE n" | "TRAIN n", None) or (None, why)."""
    text, how = read_form(raw)
    if text is None:
        return None, how
    m = _COMMAND_RE.fullmatch(text)
    word = (m.group(1) or m.group(2)).upper()
    more = f"; {more_fact}" if more_fact else ""
    if word not in allowed:
        why = f"{word} is not one of the actions offered now"
        if word == "MORE" and inputs_left == 0 and knowledge.GUIDE_ACTIVE:
            why += f": there are 0 inputs not yet used{more}"
        return None, why
    if word == "MORE":
        n = int(m.group(3).replace(",", ""))
        if not 1 <= n <= inputs_left:
            why = f"the number of inputs to label must be from 1 to {inputs_left}"
            if n > inputs_left and knowledge.GUIDE_ACTIVE:
                why += f": there are {inputs_left} inputs not yet used{more}"
            return None, why
        return f"MORE {n}", None
    if word in ("TRAIN", "CURVE", "SUSPECTS"):
        n = int(m.group(3))
        if n not in trainable:
            return None, f"recipe {n} was not trained in a trial, so it cannot be chosen"
        return f"{word} {n}", None
    return word, None


def parse_proposal(raw: str, most: int, low: int, high: int,
                   why_high: str = "") -> tuple[Optional[tuple], Optional[str]]:
    """((seconds, [recipes]), None) or (None, why)."""
    lines = [x.strip().strip("`*").strip() for x in raw.splitlines()]
    seconds = [x for x in lines if x.upper().startswith("SECONDS")]
    if len(seconds) != 1:
        return None, f"it holds {len(seconds)} SECONDS lines, and one is needed"
    m = _SECONDS_RE.fullmatch(seconds[0])
    if not m or not low <= int(m.group(1)) <= high:
        why = f"the line {seconds[0][:80]!r} is not SECONDS followed by a whole number from {low} to {high}"
        if m and why_high and int(m.group(1)) > high:
            why += f": {why_high}"
        return None, why
    recipes, why = rt.parse_recipes(raw, 1, most)
    if recipes is None:
        return None, why
    return (int(m.group(1)), recipes), None


class ExperimentLoop(rt.RecipeTool):
    """One skill's experiments. Passed as `recipe_fn` to run_core_decided_acquisition, which sees `owns_loop`."""

    owns_loop = True

    def __init__(self, device: str, records: list, attempts: int = 3, max_actions: int = MAX_LOOP_ACTIONS, **kw):
        super().__init__(device, records, attempts=attempts, **kw)
        self.max_actions = max_actions
        self.actions = 0
        self.history: list[str] = []
        self.set_aside: set = set()     # requests trials are scored on; kept while the labels stand
        self.label_version = 0          # 1, 2, ... one per set of labels that replaced the one before
        self._label_state = None
        self.user_pairs: list = []      # Ep115: the user's own answers, scored on in trials and never trained on in them
        self.curves: list[dict] = []    # Ep115: score-against-data-volume points
        self._n_train = 0               # examples a trial trains on now (the score-against-volume tool's whole)
        self.reserve_time = False       # Ep115: keep the time of a full training (and what follows) from trials

    # ---------------------------------------------------------- the data of a trial
    def _data(self, ops: LoopOps, seeds: list) -> tuple[list, list, int]:
        """(trial training pairs, scored pairs, examples of the full training). The scored requests stay the same while
        the labels stand, so that scores before and after more data can be compared."""
        state = ops.label_state()
        if state != self._label_state:
            if self._label_state is not None:
                self.history.append("the labels were replaced: trials from before this line were scored on the old "
                                    "labels, so their scores cannot be compared with later ones")
            self._label_state, self.set_aside = state, set()
            self.label_version += 1
        train_part, _val = ops.split()
        self.user_pairs = [(q, a) for q, a in ops.user_answers()]
        seed_queries = {e.query for e in seeds} | {q for q, _a in self.user_pairs}
        own = [e for e in train_part if e.query not in seed_queries]
        pool = {e.query: e.answer for e in ops.pool() if e.query not in seed_queries}
        if not self.set_aside:
            order = list(range(len(own)))
            random.Random(f"loop-trials:{self.label_version}").shuffle(order)
            n = min(rt.MAX_SCORED, int(len(own) * rt.SET_ASIDE_SHARE))
            if n >= rt.MIN_SCORED:
                self.set_aside = {own[i].query for i in order[:n]}
        score = [(q, pool[q]) for q in sorted(self.set_aside) if q in pool]
        train = [(e.query, e.answer) for e in own if e.query not in self.set_aside] + [(e.query, e.answer)
                                                                                      for e in seeds]
        self._n_train = len(train)
        in_pool = {e.query for e in ops.pool()}     # a kept-back answer is in no pool; a checked one is in the full training
        return train, score, len(own) + len(seeds) + sum(q in in_pool for q, _a in self.user_pairs)

    # ---------------------------------------------------------- what the core is shown
    def table(self, trials: list, scores: Optional[list] = None) -> str:
        if not trials:
            return "none"
        rows = []
        for i, t in enumerate(trials):
            row = super().table([t], None if scores is None else [scores[i]])
            if t.get("n_train_trial") is not None:
                row += (f" | tried for at most {t['trial_seconds']:g} s on {t['n_train_trial']} training examples, "
                        f"label set {t['label_version']}")
            rows.append(row)
        return "\n".join(rows)

    def _failure(self, ops: LoopOps) -> str:
        gate = ops.gate()
        if gate is None:
            return ""
        return (f"\nThe last full training failed the registration test.\n{render_failure_block(gate)}\n\nUser "
                f"validation examples (not shown): accuracy {gate.user_val_accuracy:.0%}, needed "
                f"{USER_VAL_THRESHOLD:.0%}\n")

    def full_costs(self) -> list[tuple[int, float]]:
        """[(recipe number, seconds of a full training)] of the tried recipes that trained, from each trial's measured
        speed; code stops a full training at the time cap."""
        return [(t["number"], min(float(t["full_seconds"]), float(cl.MAX_TRAIN_WALL_CLOCK_S))) for t in self.trials
                if t.get("fits") and not t.get("error") and t.get("full_seconds") is not None]

    def reserve_s(self) -> float:
        """Seconds kept from trials: the quickest full training measured so far, and what comes after training."""
        costs = self.full_costs()
        return min(s for _n, s in costs) + POST_TRAIN_RESERVE_S if self.reserve_time and costs else 0.0

    def trial_room(self, run) -> float:
        """Seconds that trials and the score-against-volume tool may still use."""
        return run.deadline - run.now() - self.reserve_s()

    def cost_facts(self, run) -> str:
        lines = []
        costs = self.full_costs()
        if costs:
            lines.append("what a full training costs, from the measured speed of each tried recipe, on all your training "
                         "examples: " + "; ".join(f"recipe {n}: {rt._duration(sec)}" for n, sec in costs)
                         + f" (code stops a full training after {rt._minutes(cl.MAX_TRAIN_WALL_CLOCK_S)})")
        if self.reserve_time and costs:
            left = run.deadline - run.now()
            lines.append(f"time kept for training in full and what follows (the registration test, the card, the check "
                         f"stage): {rt._duration(self.reserve_s())}, the quickest full training above plus "
                         f"{rt._duration(POST_TRAIN_RESERVE_S)}. Time left for the task: {rt._duration(max(0.0, left))}; "
                         f"time left for trials after that: {rt._duration(max(0.0, self.trial_room(run)))}")
        return ("\nCosts, as observed:\n" + "\n".join(lines) + "\n") if lines else ""

    def _head(self, run, seeds: list, ops: LoopOps, n_score: int) -> str:
        return (self._head_text(run, seeds, ops, n_score) + self.cost_facts(run) + self.probe_facts()
                + knowledge.block("loop_action"))

    def probe_facts(self) -> str:
        """Core guide: the tried recipes of this label set side by side (what differs, the score), and the seed part."""
        if not knowledge.GUIDE_ACTIVE:
            return ""
        same = [t for t in self.trials if t.get("label_version") == self.label_version]
        lines = case_tools.probe_table(same)
        return ("\n" + "\n".join(lines) + "\n" if lines else "") + SEED_LINE

    def _head_text(self, run, seeds: list, ops: LoopOps, n_score: int) -> str:
        free = rt.free_mb(self.device)
        return prompts.LOOP_HEAD_TEMPLATE.format(
            hard_epochs=HARD_MAX_EPOCHS, free_mb=f"{free:,} MB" if free is not None else "none (no GPU: CPU only)",
            minutes_left=max(0, int((run.deadline - run.now()) // 60)), train_cap_min=rt._minutes(cl.MAX_TRAIN_WALL_CLOCK_S),
            n_score=n_score, examples="\n".join(fit([f"{e.query} -> {e.answer}" for e in seeds])), evidence=run.evidence(),
            history="\n".join(f"- {h}" for h in self.history) or "- nothing yet",
            trials=self.table(self.trials), failure=self._failure(ops))

    def _actions(self, run, ops: LoopOps, trainable: set, can_try: bool) -> list[tuple[str, str]]:
        spent = self.actions >= self.max_actions or run.now() >= run.deadline
        menu = []
        no_room = self.reserve_time and self.trial_room(run) < MIN_TRIAL_SECONDS    # only a full training fits now
        if not spent and not no_room:
            menu.append(("TRY", "TRY = try recipes now (this line is only the word; you are asked for the recipes and their time next)" if can_try else
                         "TRY = train one recipe in full; too few training examples to try recipes (this line is only the word; you are "
                         "asked for the recipe next)"))
            if trainable and self.curve_points() and self.trial_room(run) >= self.curve_cost():
                menu.append(("CURVE", f"CURVE <recipe number> = score against data volume: train that tried recipe from "
                                      f"scratch on {', '.join(f'{f:.0%}' for f in CURVE_FRACTIONS)} of the training examples "
                                      f"a trial uses ({len(CURVE_FRACTIONS)} trainings of at most {self.trial_seconds:g} s "
                                      f"each, {rt._duration(self.curve_cost())} at most), scored on the same examples "
                                      f"as the trials; the scores come back as a line of what you have done "
                                      f"({', '.join(str(n) for n in sorted(trainable))})"))
            if (trainable and ops.set_suspects is not None and knowledge.GUIDE_ACTIVE
                    and self.trial_room(run) >= self.suspects_cost() and self._n_train >= SUSPECT_FOLDS * MIN_FOLD):
                menu.append(("SUSPECTS", f"SUSPECTS <recipe number> = find the labels trial organs disagree with: that tried "
                                         f"recipe is trained {SUSPECT_FOLDS} times, each time on all but a third of the training "
                                         f"examples, and asked about the third it did not see ({SUSPECT_FOLDS} trainings of at "
                                         f"most {self.trial_seconds:g} s each, {rt._duration(self.suspects_cost())} at most); the list "
                                         f"comes back as a line of what you have done and you may ask the user about its top "
                                         f"items at CHECK ({', '.join(str(n) for n in sorted(trainable))})"))
        if not spent:
            if ops.inputs_left() > 0:
                menu.append(("MORE", f"MORE <number> = label that many more of the user's inputs (1 to "
                                     f"{ops.inputs_left()}) and add them to the training examples"))
            if ops.review is not None:
                menu.append(("CHECK", "CHECK = look at the quality of your training labels again; there you may ask the "
                                      "user about inputs, or discard the labels and label again"))
            if ops.ask is not None and knowledge.GUIDE_ACTIVE and ops.ask_line():
                menu.append(("ASK", "ASK = go back to asking the user for what you need (examples of cases, real inputs, answers "
                                    "to keep back, requests to refuse) or writing inputs; new examples become worked and "
                                    f"training examples, new inputs can be labelled with MORE ({ops.ask_line()})"))
        if trainable:
            menu.append(("TRAIN", f"TRAIN <recipe number> = train that tried recipe in full on all training examples "
                                  f"({', '.join(str(n) for n in sorted(trainable))})"))
        menu.append(("STOP", "STOP = this skill is not learned"))
        return menu

    # ---------------------------------------------------------- score against data volume (Ep115)
    def curve_points(self) -> list[int]:
        """Numbers of training examples the tool trains on: fractions of what a trial uses, each at least 20."""
        return sorted({int(self._n_train * f) for f in CURVE_FRACTIONS if int(self._n_train * f) >= MIN_CURVE_EXAMPLES})

    def curve_cost(self) -> float:
        return len(self.curve_points()) * self.trial_seconds

    def _curve(self, core, run, logger, round_number: int, seeds: list, base_cfg, checkpoint_dir: Path, ops: LoopOps,
               number: int, record: dict) -> None:
        """Trains tried recipe `number` from scratch on parts of the trial's training examples, for the seconds that
        trial was given, and scores each on the trials' scored examples (and the user's own answers). Nothing is chosen
        or extrapolated by code; the numbers go into the history."""
        train, score, n_full = self._data(ops, seeds)
        recipe = self.trials[number - 1]["recipe"]
        order = list(range(len(train)))
        random.Random(f"curve:{self.label_version}:{number}").shuffle(order)
        longest = max(len(q.encode("utf-8")) + len(a.encode("utf-8")) + 3 for q, a in train + score)
        points = []
        for size in self.curve_points():
            if self.trial_room(run) < self.trial_seconds:
                break
            t = self._trial(recipe, number, round_number, [train[i] for i in order[:size]], score, n_full,
                            min(256, longest), base_cfg, Path(checkpoint_dir) / "curve", self.user_pairs)
            row = {"recipe": number, "n_train": size, "right": t.get("right"), "n_scored": t.get("n_scored"),
                   "user_right": t.get("user_right"), "n_user": t.get("n_user"), "epochs": t.get("epochs"),
                   "seconds": None if t.get("seconds") is None else round(t["seconds"]), "stop": t.get("stop_reason"),
                   "error": t.get("error"), "label_version": self.label_version}
            points.append(row)
            self.curves.append(row)
            maybe_log(logger, "curve_point", **row)
        record.setdefault("curves", []).extend(points)

        def text(r: dict) -> str:
            if r["error"] or r["right"] is None:
                return f"{r['n_train']:,} examples: trial failed ({r['error']})"
            user = f", the user's own answers {r['user_right']} of {r['n_user']}" if r["n_user"] else ""
            return (f"{r['n_train']:,} examples: {r['right']} of {r['n_scored']} exact{user} (ran {r['epochs']} epochs "
                    f"in {r['seconds']} s, stopped by {r['stop']})")

        self.history.append(f"score against data volume, recipe {number} from scratch, label set {self.label_version}: "
                            + "; ".join(text(r) for r in points) if points else
                            f"score against data volume for recipe {number}: not run, not enough time")

    # ---------------------------------------------------------- suspect labels (core guide, step 14)
    def suspects_cost(self) -> float:
        return SUSPECT_FOLDS * self.trial_seconds

    def _suspects(self, core, run, logger, round_number: int, seeds: list, base_cfg, checkpoint_dir: Path, ops: LoopOps,
                  number: int, record: dict) -> None:
        """Trains tried recipe `number` three times, each on two thirds of the labelled examples, and asks each organ
        for the third it did not see; labels the organs disagree with go on a list the core may ask the user about.
        Nothing is removed or changed by code."""
        train, score, n_full = self._data(ops, seeds)
        recipe = self.trials[number - 1]["recipe"]
        pairs = train + score
        order = list(range(len(pairs)))
        random.Random(f"suspects:{self.label_version}:{number}").shuffle(order)
        longest = max(len(q.encode("utf-8")) + len(a.encode("utf-8")) + 3 for q, a in pairs)
        folds, trained = [], 0
        for k in range(SUSPECT_FOLDS):
            if self.trial_room(run) < self.trial_seconds:
                break
            held = [pairs[i] for i in order[k::SUSPECT_FOLDS]]
            held_q = {q for q, _a in held}
            rest = [p for p in pairs if p[0] not in held_q]
            t = self._trial(recipe, number, round_number, rest, held, n_full, min(256, longest), base_cfg,
                            Path(checkpoint_dir) / "suspects", self.user_pairs, predict=[q for q, _a in held])
            if t.get("predictions"):
                folds.append(t["predictions"])
                trained += 1
            maybe_log(logger, "suspect_fold", recipe=number, fold=k + 1, n_held=len(held), error=t.get("error"),
                      right=t.get("right"))
        labels = dict(pairs)
        if not folds:
            self.history.append(f"suspect finder for recipe {number}: not run, not enough time or the trainings failed")
            return
        lines = case_tools.suspects(folds, labels)
        asked = [q for q in labels if any(q in f and f[q] != labels[q] for f in folds)]
        asked.sort(key=lambda q: (-sum(f[q] != labels[q] for f in folds if q in f) / sum(q in f for f in folds), q))
        ops.set_suspects(lines, asked)
        record.setdefault("suspects", []).append({"recipe": number, "folds": trained, "listed": len(asked)})
        self.history.append(f"suspect finder, recipe {number}, {trained} trainings, label set {self.label_version}: "
                            + lines[0] + (" - the list is shown with your labels" if asked else ""))

    # ---------------------------------------------------------- one turn's trials
    def _try(self, core, run, logger, round_number: int, seeds: list, base_cfg, checkpoint_dir: Path, ops: LoopOps,
             head: str, record: dict) -> Optional[rt.Recipe]:
        """Runs one batch of trials, or returns a recipe to train in full when no trial is possible. An unusable
        proposal is written into the history."""
        train, score, n_full = self._data(ops, seeds)
        if len(score) < rt.MIN_SCORED:
            base = head + prompts.RECIPE_ONLY_QUESTION
            try:
                (recipe,) = self._decide(core, base, prompts.RECIPE_ONLY_RULE,
                                         lambda raw: rt.parse_recipes(raw, 1, 1), rt.RECIPE_TOKENS, record,
                                         "recipe_only", logger, round_number)
            except NoDecision as exc:
                self._unusable(record, exc)
                return None
            return recipe
        high = max(MIN_TRIAL_SECONDS, int(self.trial_room(run) if self.reserve_time else run.deadline - run.now()))
        chosen: dict = {}

        def read(raw: str):
            limit = ""
            if knowledge.GUIDE_ACTIVE:
                limit = (f"{high} seconds is the time left for trials in this task"
                         + (" after the time kept for a full training and what follows" if self.reserve_time else ""))
            value, why = parse_proposal(raw, MAX_TRIALS_PER_TURN, MIN_TRIAL_SECONDS, high, limit)
            if value is None:
                return None, why
            chosen["seconds"] = value[0]
            return value[1], None

        base = (head + (knowledge.block("loop_propose") if knowledge.GUIDE_ACTIVE else "")
                + prompts.LOOP_PROPOSE_QUESTION.format(most=MAX_TRIALS_PER_TURN, low=MIN_TRIAL_SECONDS, high=high))
        try:
            recipes = self._decide(core, base, prompts.LOOP_PROPOSE_RULE.format(most=MAX_TRIALS_PER_TURN), read,
                                   rt.RECIPE_TOKENS * MAX_TRIALS_PER_TURN, record, "loop_propose", logger, round_number)
        except NoDecision as exc:
            self._unusable(record, exc)
            return None
        self.trial_seconds = float(chosen["seconds"])
        longest = max(len(q.encode("utf-8")) + len(a.encode("utf-8")) + 3 for q, a in train + score)
        numbers = []
        for recipe in recipes:
            t = self._trial(recipe, len(self.trials) + 1, round_number, train, score, n_full,
                                      min(256, longest), base_cfg, Path(checkpoint_dir), self.user_pairs)
            t.update(trial_seconds=self.trial_seconds, n_train_trial=len(train), label_version=self.label_version)
            self.trials.append(t)
            numbers.append(t["number"])
            entry = {k: (v.text() if isinstance(v, rt.Recipe) else v) for k, v in t.items()}
            record["trials"].append(entry)
            maybe_log(logger, "recipe_trial", **entry)
            self.on_trial(entry)
        self.history.append(f"tried recipes {', '.join(map(str, numbers))} (see the table)")
        return None

    def _unusable(self, record: dict, exc: NoDecision) -> None:
        why = record["steps"][-1]["rejected"][-1]["why"] if record["steps"] and record["steps"][-1]["rejected"] \
            else exc.raw[:200]
        self.history.append(f"your recipe proposal could not be used and nothing was trained: {why}")

    # ---------------------------------------------------------- the loop
    def __call__(self, core, run, logger, round_number: int, seeds: list, base_cfg, checkpoint_dir: Path,
                 ops: LoopOps) -> Optional[rt.Recipe]:
        """Experiments until the core names a recipe to train in full (returned) or stops (None)."""
        record: dict = {"round": round_number, "steps": [], "trials": [], "actions": [], "readings": [], "kept": None}
        self.records.append(record)
        gate = ops.gate()
        if gate is not None and run.history:
            h = run.history[-1]
            self.history.append(
                f"full training {len([x for x in self.history if x.startswith('full training')]) + 1} of recipe "
                f"{h.get('recipe')}: ran {h['epochs']} epochs on {h['pool_size']} examples ({h['stop_reason']}), lowest "
                f"validation loss {h['best_val_loss']:.4f} at epoch {h.get('best_epoch')}; failed the test (seed examples {h['seed_accuracy']:.0%}, pool "
                f"validation {h['pool_val_accuracy']:.0%}, user validation {h['user_val_accuracy']:.0%})")
        while True:
            _train, score, _n = self._data(ops, seeds)
            trainable = {t["number"] for t in self.trials if t["fits"] and not t.get("error")}
            menu = rotate(self._actions(run, ops, trainable, len(score) >= rt.MIN_SCORED), self.actions)
            allowed = {a for a, _d in menu}
            if allowed == {"STOP"}:
                raise NoDecision("experiment", "no action left and no recipe was tried")
            head = self._head(run, seeds, ops, len(score))
            base = head + prompts.LOOP_QUESTION.format(actions_left=max(0, self.max_actions - self.actions),
                                                       actions="\n".join(d for _a, d in menu))
            forms = ", ".join(d.split(" = ")[0] for _a, d in menu)
            left = ops.inputs_left()
            try:
                command = self._decide(core, base, prompts.LOOP_RULE.format(forms=forms),
                                       lambda raw: parse_command(raw, allowed, left, trainable, ops.more_fact()),
                                       COMMAND_TOKENS, record,
                                       "loop_action", logger, round_number)
            except NoDecision as exc:
                if self.actions >= self.max_actions or run.now() >= run.deadline:
                    raise       # no actions left to spend on asking again
                why = record["steps"][-1]["rejected"][-1]["why"]
                self.history.append(f"your action could not be read and nothing was done: you wrote {exc.raw[:120]!r}; {why}")
                record["actions"].append("UNREADABLE")
                self.actions += 1
                continue
            record["actions"].append(command)
            raw = record["steps"][-1]["raw"]
            how = read_form(raw)[1]
            if how != "exact":      # recorded, and told to the core
                record["readings"].append({"raw": raw, "read_as": command, "how": how})
                maybe_log(logger, "action_reading", raw_output=raw, read_as=command, how=how)
                self.history.append(f"your action line {raw[:120]!r} was read as {command} ({how})")
            self.actions += 1
            word, _, arg = command.partition(" ")
            if word == "STOP":
                return None
            if word == "TRAIN":
                t = self.trials[int(arg) - 1]
                record.update(kept=t["recipe"].text(), kept_number=t["number"])
                self.history.append(f"chose recipe {arg} for a full training")
                return t["recipe"]
            if word == "CURVE":
                self._curve(core, run, logger, round_number, seeds, base_cfg, checkpoint_dir, ops, int(arg), record)
            elif word == "SUSPECTS":
                self._suspects(core, run, logger, round_number, seeds, base_cfg, checkpoint_dir, ops, int(arg), record)
            elif word == "MORE":
                added = ops.label_more(int(arg))
                self.history.append(f"labelled {arg} more of the user's inputs: {added} examples added, "
                                    f"{len(ops.pool())} training examples now")
            elif word == "ASK":
                before = len(ops.pool())
                got = ops.ask()
                self.history.append(f"went back to asking the user: {got}; training examples before {before}, now "
                                    f"{len(ops.pool())}")
            elif word == "CHECK":
                before = len(ops.pool())
                ops.review()
                self.history.append(f"reviewed the labels: {before} training examples before, {len(ops.pool())} after")
            else:
                recipe = self._try(core, run, logger, round_number, seeds, base_cfg, checkpoint_dir, ops, head, record)
                if recipe is not None:
                    record["kept"] = recipe.text()
                    return recipe
