"""Ep100 (pre-registered in ep100_label_review_prereg_DRAFT.md): after every labelling, and on request after a failed
gate, the core sees evidence about the quality of its own training labels and decides what to do: train, ask the user for
the correct answers of some inputs, label again (optionally keeping only labels further derivations agree with), or not
learn the task.

Code only gathers evidence, parses strictly and executes. The evidence is the core's own agreement with itself and
whatever the core asked the user. Nothing is compared with an answer the user was not asked for, and no label is
dropped or corrected unless the core asked for it.

Limits (resource caps, not training choices): user checks per task, relabellings per task, actions per task. With the
core guide on they are shown to the core as facts with the evidence, and the core may go back to asking the user (`ask_more`).
"""
from __future__ import annotations

import random
from typing import Callable, Optional

from organism.core import prompts, sandbox
from organism.core.frozen_core import Example
from organism.loop.core_decided import MIN_POOL, Declined, _ask_number, choose_amount, parse_whole
from organism.loop import case_tools, knowledge
from organism.loop.decide import Decider
from organism.loop.input_supply import LABEL_TOKENS, InputSupply
from organism.loop.session_log import maybe_log

USER_CHECK_BUDGET = 30     # correct answers the user will give per task
MAX_RELABELS = 3
MAX_ACTIONS = 8            # actions per task that do not end a review; afterwards only train or stop
SELF_TEST_SAMPLE = 40      # accepted labels derived again
SELF_TEST_DERIVATIONS = 2
STRICT_AGREEMENT = 2       # further derivations that must agree under strict relabelling
WORKED_TESTED = 12         # worked examples derived from the others
LABELS_SHOWN = 6
DISAGREEMENTS_SHOWN = 4
CHECKS_SHOWN = 10
CONTRAST_SAMPLE = 40       # accepted program labels derived again by reading, to find inputs where the two differ


HOLDOUT_PROMPT_TEMPLATE = """You may ask the user for the correct answers of some inputs and keep them back: they are not given to your labelling as worked examples and nothing trains on them. Code then scores your current labelling on them and shows you the number. Code picks the inputs at random. {budget_line} Decide how many to ask for now. Use the evidence. Output one whole number between {low} and {high} and nothing else.

Evidence:
{evidence}

Output (one whole number):
"""


def read_calls(core, seeds: list[Example]) -> int:
    """Model calls one input costs when the core derives its label: 1 when the seeds give a structural check, else a
    second, sampled derivation must agree (input_supply)."""
    kinds = core._detect_json_field_kinds(seeds)
    return 1 if core._build_structural_validator(seeds, field_kinds=kinds) is not None else 2


class LabelReview:
    strict_agreement = STRICT_AGREEMENT
    choose_method = False      # Ep114: the core also chooses how a relabelling is made (a program, or reading each input)
    holdout_enabled = False    # Ep115: the core may keep some of the user's answers back and score its labelling on them
    observed_costs = False     # Ep115: costs are the observed time and calls of each labelling pass, never an estimate
    _read_calls = "1 or 2"     # model calls one input costs when the core reads it; set from the seeds in review()

    def __init__(self, seeds: list[Example], supply: InputSupply, ask_user_fn: Callable[[list], list], decider: Decider,
                 report: dict, tag: str, budget: Optional[int] = USER_CHECK_BUDGET):
        """`ask_user_fn(queries) -> answers` is the user. It is called only with inputs the core asked to have checked."""
        self.seeds, self.supply, self.ask_user_fn, self.decider = list(seeds), supply, ask_user_fn, decider
        self.report, self.tag, self.budget = report, tag, budget
        self.checked: dict[str, str] = {}
        self.checks: list[dict] = []
        self.relabels = 0
        self.actions = 0
        self._cache: Optional[tuple] = None
        self._method: Optional[tuple] = None  # (state of the labels, right, asked, mismatches)
        self.askable: Callable[[str], bool] = lambda q: True     # inputs the user can give the exact answer to
        self.case_of: dict = {}                # input -> case numbers (from the case stage), for per-case kept-back lines
        self.n_cells = 0
        self.provenance: dict = {}             # input -> where it came from (user input, written by the core, ...)
        self.contrast_lines: list = []         # what the last contrast look found (shown with the labels)
        self.suspect_queries: list = []        # core guide: inputs whose label trial organs disagreed with (set by the loop)
        self.suspect_lines: list = []          # the list as shown to the core (case_tools.suspects)
        self.holdout: dict[str, str] = {}      # Ep115: the user's answers kept back (never worked, never trained on)
        self.added: dict[str, str] = {}        # examples the user gave when the core came back to ask (worked and trained on)
        self.ask_more: Optional[Callable] = None     # ask_more(core, logger, where): the core goes back to asking the user
        self.ask_line: Callable[[], str] = lambda: ""     # what it can still ask; "" = nothing more can be asked
        self._hold: Optional[tuple] = None     # (state, right, n, wrong) of the current labelling on them
        report.update(decisions=[], checks=self.checks, self_tests=[])

    # ------------------------------------------------------------ the data
    def worked(self) -> list[Example]:
        """The user's seeds and every input the user has answered since: the worked examples of any further labelling."""
        return (self.seeds + [Example(q, a) for q, a in self.added.items() if q not in self.checked]
                + [Example(q, a) for q, a in self.checked.items()])

    def with_checked(self, pool: list[Example]) -> list[Example]:
        """The user's answers first (so they are trained on), then the core's labels of the other inputs. An input whose
        answer is kept back is in no pool."""
        mine = {**self.added, **self.checked}
        return ([Example(q, a) for q, a in mine.items() if q not in self.holdout]
                + [e for e in pool if e.query not in mine and e.query not in self.holdout])

    def user_answers(self) -> list[tuple]:
        """Every answer the user has given for the inputs asked about (checked and kept back): what trials may be scored on."""
        return (list(self.checked.items()) + [(q, a) for q, a in self.added.items() if q not in self.checked]
                + list(self.holdout.items()))

    def answers_left(self) -> float:
        if self.budget is None:          # no limit: the user gives as many answers as the core asks for
            return float("inf")
        return self.budget - len(self.checked) - len(self.holdout)

    def _left(self, left=None) -> str:
        if self.budget is None:
            return "no limit on answers"
        return f"{self.answers_left() if left is None else left} of {self.budget} answers left"

    def _offered(self) -> list[list]:
        """[query, label, accepted] of every input of the current set of labels (since the last fresh labelling)."""
        rows: dict = {}
        for call in self.supply.calls:
            if call.get("fresh"):
                rows = {}
            for q, label, ok in call.get("labeled", []):
                rows[q] = [q, label, ok]
        return list(rows.values())

    # ------------------------------------------------------------ evidence
    def evidence_lines(self) -> list[str]:
        """For every other decision of this task: what the user's answers say about the labels now in use."""
        if self.holdout and self._hold is not None and self._hold[0] == self._hold_key():
            _k, right, n, _wrong, how = self._hold
            extra = (f"; your current labelling ({how}) equals the user's answer for {right} of {n} of the {len(self.holdout)} "
                     "answers kept back")
        else:
            extra = ""
        if not self.checks:
            return [f"answers the user gave and you kept back for testing your labelling: {len(self.holdout)}{extra}"] \
                if self.holdout else []
        line = f"inputs the user has given the correct answer for: {len(self.checks)}"
        if self._method is not None and self._method[0] == self._state_key() and self._method[2]:
            _key, right, n, _wrong, _fitted = self._method
            line += f"; your current labels equal the user's answer for {right} of {n} of them"
        if self.holdout:
            line += f". Answers kept back for testing your labelling: {len(self.holdout)}{extra}"
        return [line]

    def _labels_set(self) -> int:
        """Counts the fresh labellings: it changes when the labels are replaced."""
        return sum(bool(c.get("fresh")) for c in self.supply.calls)

    def _state_key(self) -> tuple:
        return (len(self.supply.calls), len(self.checked), len(self.added))

    def method_check(self, core, rule: str) -> list[str]:
        """Evidence about the labels now in use (2026-12-11), on the inputs the user has answered. For an input asked
        about while these labels stood, its label. For one asked about before they were replaced: under direct
        derivation, the derivation run again with that answer withheld from the worked examples. A program is not scored
        on such an input (Ep114): it was written to reproduce those answers, so agreeing with them says nothing."""
        if not self.checks:
            return []
        key = self._state_key()
        if self._method is None or self._method[0] != key:
            fn, now = self.supply.fn, self._labels_set()
            got = {c["query"]: c["label"] for c in self.checks if c["labels_set"] == now}
            old = [c["query"] for c in self.checks if c["query"] not in got]
            fitted = 0
            if fn is not None:
                fitted = len(old)
            elif old:
                worked = self.worked()
                asks = [prompts.render_amplify_check_prompt(
                    rule, core._render_seed_block([e for e in worked if e.query != q]), q) for q in old]
                out = core.generate_many(asks, temperature=0.0, max_new_tokens=LABEL_TOKENS)
                got.update({q: o.strip() for q, o in zip(old, out)})
            scored = [c for c in self.checks if c["query"] in got]
            wrong = [(c["query"], got[c["query"]], c["answer"]) for c in scored if got[c["query"]] != c["answer"]]
            n = len(scored)
            self._method = (key, n - len(wrong), n, wrong, fitted)
            self.report.setdefault("method_checks", []).append(
                {"mode": "code" if fn is not None else "direct", "right": n - len(wrong), "n": n,
                 "relabelled": 0 if fn is not None else len(old), "fitted": fitted})
        _key, right, n, wrong, fitted = self._method
        if self.supply.fn is None:
            lines = [f"the current labels (your direct derivation) on the {n} inputs the user has answered (for one "
                     f"answered before the labels were replaced, derived again without its own answer): equal to the "
                     f"user's answer for {right} of {n}"]
        elif n:
            lines = [f"the current labels (your program) on the {n} inputs the user answered after this program was "
                     f"written: equal to the user's answer for {right} of {n}"]
        else:
            lines = ["no answer the user has given so far tests your current program"]
        lines += [f'  - request "{q}": it gives "{g}", the user\'s answer is "{a}"' for q, g, a in wrong[:CHECKS_SHOWN]]
        if fitted:
            lines.append(f"{fitted} inputs the user answered were among the worked examples this program was written to "
                         "reproduce, so its agreement on them says nothing about other inputs")
        return lines

    # ------------------------------------------------------------ Ep115: the independent check
    def _hold_key(self) -> tuple:
        return (len(self.supply.calls), len(self.checked), len(self.holdout), len(self.added))

    def _labelling_name(self) -> str:
        last = self.supply.calls[-1] if self.supply.calls else {}
        return "program" if last.get("mode") == "code" else "reading each input"

    def holdout_check(self, core, rule: str) -> list[str]:
        """The current labelling scored on the user's answers kept back: a program is run on each input; a direct
        derivation is made again from the worked examples (which never include a kept-back answer). Once per state."""
        if not self.holdout:
            return []
        key = self._hold_key()
        if self._hold is None or self._hold[0] != key:
            qs = list(self.holdout)
            if self.supply.fn is not None:
                got = []
                for q in qs:
                    try:
                        got.append(str(sandbox.call_with_timeout(self.supply.fn, q, timeout_s=1.0)).strip())
                    except Exception:  # noqa: BLE001  (a program that fails on an input is wrong on it)
                        got.append(None)
            else:
                block = core._render_seed_block(self.worked())
                got = [o.strip() for o in core.generate_many(
                    [prompts.render_amplify_check_prompt(rule, block, q) for q in qs], temperature=0.0,
                    max_new_tokens=LABEL_TOKENS)]
            wrong = [(q, g, self.holdout[q]) for q, g in zip(qs, got) if g != self.holdout[q]]
            self._hold = (key, len(qs) - len(wrong), len(qs), wrong, self._labelling_name())
            self._hold_labels = {q: ("\x00failed" if g is None else g) for q, g in zip(qs, got)}
            self.report.setdefault("holdout_checks", []).append(
                {"labels_set": self._labels_set(), "method": self._labelling_name(), "right": len(qs) - len(wrong),
                 "n": len(qs), "looks": len(self.report.get("holdout_checks", [])) + 1})
        _key, right, n, wrong, how = self._hold
        looks = len(self.report.get("holdout_checks", []))
        lines = [f"independent check: the user's answers kept back ({n}; never a worked example, never trained on, never "
                 f"shown to whatever wrote your labelling): your current labelling ({how}) equals the user's answer for "
                 f"{right} of {n}"]
        lines += [f'  - request "{q}": it gives {"nothing (it failed)" if g is None else chr(34) + g + chr(34)}, the '
                  f'user\'s answer is "{a}"' for q, g, a in wrong[:CHECKS_SHOWN]]
        if looks > 1:
            lines.append("earlier labellings on the kept-back answers: " + "; ".join(
                f"{h['method']} {h['right']} of {h['n']}" for h in self.report["holdout_checks"][:-1]))
        if knowledge.GUIDE_ACTIVE:
            lines.append(f"with 95% confidence the true share of inputs your labelling gets right is at least "
                         f"{case_tools.lower_bound(right, n):.0%} (from {right} of {n} kept-back answers)")
            if self.case_of and getattr(self, "_hold_labels", None):
                table, _per = case_tools.kept_back_table({how: self._hold_labels}, self.holdout, self.case_of)
                if "per case:" in table[0]:
                    lines.append("kept-back answers by case: " + table[0].split("per case: ", 1)[1].split(";")[0])
        lines.append(f"this check has been shown {looks} time(s); a labelling changed after seeing which answers it got "
                     "wrong is no longer tested by them")
        return lines

    def pass_costs(self) -> list[str]:
        """What each labelling pass of this task took, as observed (time and model calls); nothing is estimated."""
        rows = []
        for i, c in enumerate(self.supply.calls, 1):
            how = ("a program" if c.get("mode") == "code" else "read by the core")
            if c.get("agree_extra"):
                how += f", each label kept only if {c['agree_extra']} further derivations equal it"
            took = (f"{c['seconds']:g} s" if c.get("seconds") is not None else "time not recorded")
            calls = (f", {c['model_calls']} model calls" if c.get("model_calls") is not None else "")
            rows.append(f"  labelling pass {i} ({how}): {c.get('offered', 0)} inputs offered, {c.get('kept', 0)} kept, "
                        f"{took}{calls}")
        modes = {c.get("mode") for c in self.supply.calls}
        notes = []
        if "direct" not in modes:
            notes.append("  reading each input has not been run in this task: its time and calls are not known yet")
        if "code" not in modes:
            notes.append("  a program has not been run in this task: its time and calls are not known yet")
        return (["observed cost of the labelling passes so far:"] + rows + notes) if rows or notes else []

    def _self_test(self, core, rule: str) -> list[str]:
        """The core against itself. Computed once per state of the labels."""
        key = (len(self.supply.calls), len(self.checked), len(self.added))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        worked = self.worked()
        tested = worked[:WORKED_TESTED]
        asks = [prompts.render_amplify_check_prompt(
            rule, core._render_seed_block([e for e in worked if e.query != t.query]), t.query) for t in tested]
        got = [o.strip() for o in core.generate_many(asks, temperature=0.0, max_new_tokens=LABEL_TOKENS)]
        right = sum(g == t.answer for g, t in zip(got, tested))
        lines = ["a second opinion: your own direct derivation, which is not the user and may be wrong itself (when "
                 "it differs from a label, one of the two is wrong, and this does not say which)",
                 f"you derived the output of {len(tested)} of the user's worked examples from the others: {right} of "
                 f"{len(tested)} equal the user's output"]
        lines += [f'  - request "{t.query}": you derived "{g}", the user\'s output is "{t.answer}"'
                  for g, t in zip(got, tested) if g != t.answer][:DISAGREEMENTS_SHOWN]
        accepted = [r for r in self._offered() if r[2] and r[0] not in self.checked]
        sample = random.Random(f"{self.tag}:self:{key}").sample(accepted, min(SELF_TEST_SAMPLE, len(accepted)))
        agree = [0] * len(sample)
        other: list = [None] * len(sample)
        if sample:
            block = core._render_seed_block(worked)
            asks = [prompts.render_amplify_check_prompt(rule, block, q) for q, _l, _ok in sample]
            for _ in range(SELF_TEST_DERIVATIONS):
                out = core.generate_many(asks, temperature=0.8, max_new_tokens=LABEL_TOKENS)
                for i, o in enumerate(out):
                    if o.strip() == sample[i][1]:
                        agree[i] += 1
                    else:
                        other[i] = o.strip()
            n = SELF_TEST_DERIVATIONS
            lines.append(f"{len(sample)} accepted labels were each derived {n} more times: all {n} derivations equal the "
                         f"label for {sum(a == n for a in agree)}, none equals it for {sum(a == 0 for a in agree)}")
            lines += [f'  - request "{r[0]}": label "{r[1]}", another derivation "{o}"'
                      for r, o in zip(sample, other) if o is not None][:DISAGREEMENTS_SHOWN]
        self.report["self_tests"].append({"worked": [right, len(tested)], "sample": len(sample),
                                          "all_agree": sum(a == SELF_TEST_DERIVATIONS for a in agree),
                                          "none_agree": sum(a == 0 for a in agree)})
        self._cache = (key, lines)
        return lines

    def label_evidence(self, core, rule: str, pool: list[Example]) -> str:
        offered = self._offered()
        accepted = [r for r in offered if r[2]]
        last = self.supply.calls[-1] if self.supply.calls else {}
        mode_direct = last.get("mode") != "code"
        method = ("a program you wrote, which reproduced every worked example it was tested on, computed the labels"
                  if last.get("mode") == "code" else
                  "you derived each label directly, reading one input at a time (you chose this over a program)"
                  if self.supply.method == "direct" else
                  "you derived each label directly (no program of yours reproduced every worked example)")
        lines = [f"how the latest labels were made: {method}",
                 f"inputs labelled in the current set: {len(offered)}; labels accepted: {len(accepted)}; training examples "
                 f"now (accepted labels and the user's answers): {len(pool)}"]
        if last.get("agree_extra"):
            lines.append(f"a label was accepted only if {last['agree_extra']} further derivations equalled it")
        shown = random.Random(f"{self.tag}:show:{len(self.supply.calls)}").sample(accepted,
                                                                                  min(LABELS_SHOWN, len(accepted)))
        if shown:
            lines.append("some accepted labels:")
            lines += [f'  - request "{q}", label "{a}"' for q, a, _ok in shown]
        lines += self._self_test(core, rule)
        if last.get("agree_extra") and mode_direct:
            lines.append("these labels were only accepted when further direct derivations agreed with them, so the "
                         "agreement above is expected and says little about whether they are correct")
        if self.checks:
            lines += self.method_check(core, rule)
        elif not self.holdout:
            lines.append("the user has not been asked about any input")
        lines += self.holdout_check(core, rule)   # the observed cost lines reach every decision through the run's notes
        lines += self.suspect_lines + self.contrast_lines
        if knowledge.GUIDE_ACTIVE and self.provenance:
            lines += case_tools.pool_report([(e.query, e.answer, self.provenance.get(e.query, "user")) for e in pool],
                                            self.case_of or None, self.n_cells)
        if self.added:
            lines.append(f"examples the user gave when you went back to ask: {len(self.added)} (worked examples and training "
                         "examples from then on; labels made earlier were made without them)")
        if knowledge.GUIDE_ACTIVE:
            lines.append(self.limits_line())
        return "\n".join(lines)

    def limits_line(self) -> str:
        """The resource caps of the label review, as facts."""
        return (f"limits of the label review: actions left in this task: {max(0, MAX_ACTIONS - self.actions)} of {MAX_ACTIONS} "
                "(every action other than train or stop uses one; when none is left only train or stop are offered); "
                f"relabellings left: {max(0, MAX_RELABELS - self.relabels)} of {MAX_RELABELS}; answers you may still ask the "
                f"user for by checking or keeping back: "
                + ("no limit" if self.budget is None else f"{max(0, self.answers_left())} of {self.budget}"))

    # ------------------------------------------------------------ decisions
    def menu(self, pool: list[Example]) -> list[tuple[str, str]]:
        menu: list[tuple[str, str]] = []
        if len(pool) >= MIN_POOL:
            menu.append(("train", f"train on these labels ({len(pool)} training examples)"))
        if self.actions < MAX_ACTIONS:
            left = self.answers_left()
            if left > 0 and any(r[0] not in self.checked and self.askable(r[0]) for r in self._offered()):
                menu.append(("check", f"ask the user for the correct answers of some inputs ({self._left(left)})"))
            if left > 0 and knowledge.GUIDE_ACTIVE and self.supply.fn is not None and self._contrast_rows():
                menu.append(("contrast", f"derive a sample of your accepted labels again by reading each input, and ask the user "
                             f"for the correct answers of the inputs where reading and your program give different labels "
                             f"({self._left(left)})"))
            if left > 0 and self._open_suspects():
                menu.append(("suspects", f"ask the user for the correct answers of the inputs on the suspect list, top of the "
                             f"list first ({len(self._open_suspects())} left on it; {self._left(left)})"))
            if self.holdout_enabled and left > 0 and self._spare_inputs():
                menu.append(("holdout", "ask the user for the correct answers of some inputs and keep them back: they are "
                             "not used as worked examples and nothing trains on them; your current labelling is scored on "
                             f"them and you are shown the number ({self._left(left)})"))
            if self.relabels < MAX_RELABELS and self.choose_method:
                tail = (f"; the {len(self.checked)} inputs the user has answered are used as additional worked examples "
                        f"({MAX_RELABELS - self.relabels} relabellings left)")
                last = self.supply.calls[-1] if self.supply.calls else {}
                current = "a program" if last.get("mode") == "code" else "read by you"
                if self.observed_costs:     # Ep115: no estimate here; the observed costs are in the evidence
                    menu.append(("relabel", "discard your labels and label inputs again with a program: you write it, it "
                                 "must reproduce every worked example, and it then computes each label (if no program of "
                                 "yours reproduces them, you derive the labels directly)" + tail))
                    menu.append(("read", "discard your labels and label inputs again by reading each input yourself and "
                                 "deriving its label, without a program" + tail))
                    menu.append(("strict", f"discard your labels and label inputs again in the way the current ones were "
                                 f"made ({current}), keeping a label only if {STRICT_AGREEMENT} further derivations equal "
                                 f"it" + tail))
                else:
                    menu.append(("relabel", "discard your labels and label inputs again with a program: you write it, it "
                                 "must reproduce every worked example, and it then computes each label at no model call "
                                 "per input (if no program of yours reproduces them, you derive the labels directly)" + tail))
                    menu.append(("read", "discard your labels and label inputs again by reading each input yourself and "
                                 f"deriving its label, without a program ({self._read_calls} model calls per input)" + tail))
                    menu.append(("strict", f"discard your labels and label inputs again in the way the current ones were "
                                 f"made ({current}), keeping a label only if {STRICT_AGREEMENT} further derivations equal "
                                 f"it ({STRICT_AGREEMENT} more model calls per input)" + tail))
            elif self.relabels < MAX_RELABELS:
                tail = (f"; the {len(self.checked)} inputs the user has answered are used as additional worked examples "
                        f"({MAX_RELABELS - self.relabels} relabellings left)")
                menu.append(("relabel", "discard your labels and label inputs again" + tail))
                menu.append(("strict", f"discard your labels and label inputs again, keeping a label only if "
                             f"{STRICT_AGREEMENT} further derivations equal it" + tail))
        if self.actions < MAX_ACTIONS and self.ask_more is not None and knowledge.GUIDE_ACTIVE and self.ask_line():
            menu.append(("ask", "go back to asking the user for what you need (examples of cases, real inputs, answers to keep "
                         "back, requests to refuse) or writing inputs; new examples become worked and training examples, new "
                         f"inputs can be labelled ({self.ask_line()})"))
        menu.append(("stop", "stop: this task is not learned"))
        return menu

    def _contrast_rows(self) -> list:
        return [r for r in self._offered() if r[2] and r[0] not in self.checked and r[0] not in self.holdout
                and self.askable(r[0])]

    def _contrast(self, core, run, rule: str, evidence: str, logger, round_number: int) -> None:
        """Two ways of labelling the same inputs: the program (accepted labels) and reading each input. Where they differ,
        the user's answer is the test; the core chooses how many of those inputs to ask about. Nothing is changed by code."""
        rows = self._contrast_rows()
        sample = random.Random(f"{self.tag}:contrast:{len(self.checks)}:{len(self.supply.calls)}").sample(
            rows, min(CONTRAST_SAMPLE, len(rows)))
        block = core._render_seed_block(self.worked())
        read = [o.strip() for o in core.generate_many(
            [prompts.render_amplify_check_prompt(rule, block, r[0]) for r in sample], temperature=0.0,
            max_new_tokens=LABEL_TOKENS)]
        methods = {"program": {r[0]: r[1] for r in sample}, "reading": {r[0]: g for r, g in zip(sample, read)}}
        lines, found = case_tools.disagreements(methods, [r[0] for r in sample])
        self.contrast_lines = [f"contrast look at {len(sample)} accepted labels: " + lines[0]] + lines[1:CHECKS_SHOWN + 1]
        self.report.setdefault("contrasts", []).append({"sample": len(sample), "differ": len(found)})
        maybe_log(logger, "contrast_look", sample=len(sample), differ=len(found))
        if not found:
            return
        high = min(self.answers_left(), len(found))
        prompt = knowledge.put(prompts.USER_CHECK_PROMPT_TEMPLATE.format(
            low=1, high=high, evidence=evidence + "\n" + "\n".join(self.contrast_lines)), "user_check")
        n = _ask_number(core, "user_check", prompt, parse_whole, 1, high, logger, round_number, run.attempts,
                        self._why_high(len(found)))
        offered = {r[0]: r for r in self._offered()}
        picked = found[:n]
        for q, answer in zip(picked, self.ask_user_fn(picked)):
            self.checked[q] = answer
            _q, label, ok = offered.get(q, [q, None, False])
            self.checks.append({"query": q, "label": label, "accepted": ok, "answer": answer,
                                "labels_set": self._labels_set(), "from": "contrast"})
        maybe_log(logger, "contrast_asked", n=n, queries=picked)

    def _why_high(self, inputs: int) -> str:
        left = "no limit" if self.budget is None else f"{max(0, self.answers_left())} of {self.budget}"
        return (f"answers you may still ask the user for: {left}; inputs that can be "
                f"asked about here: {inputs}")

    def set_suspects(self, lines: list, queries: list) -> None:
        """The suspect list the loop found (lines shown to the core, inputs top first)."""
        self.suspect_lines, self.suspect_queries = list(lines), list(queries)

    def _open_suspects(self) -> list[str]:
        return [q for q in self.suspect_queries if q not in self.checked and q not in self.holdout and self.askable(q)]

    def _ask_suspects(self, core, run, evidence: str, logger, round_number: int) -> None:
        """The user's answers to the top of the suspect list (the core chooses how many); they become worked examples."""
        candidates = self._open_suspects()
        high = min(self.answers_left(), len(candidates))
        prompt = knowledge.put(prompts.USER_CHECK_PROMPT_TEMPLATE.format(low=1, high=high, evidence=evidence), "user_check")
        n = _ask_number(core, "user_check", prompt, parse_whole, 1, high, logger, round_number, run.attempts,
                        self._why_high(len(candidates)))
        picked = candidates[:n]
        answers = self.ask_user_fn(picked)
        offered = {r[0]: r for r in self._offered()}
        for q, answer in zip(picked, answers):
            self.checked[q] = answer
            _q, label, ok = offered.get(q, [q, None, False])
            self.checks.append({"query": q, "label": label, "accepted": ok, "answer": answer,
                                "labels_set": self._labels_set(), "from": "suspect list"})
        maybe_log(logger, "suspects_asked", n=n, queries=picked)

    def _spare_inputs(self) -> list[str]:
        return [q for q in self.supply.inputs if q not in self.checked and q not in self.holdout and self.askable(q)]

    def _ask_holdout(self, core, run, evidence: str, logger, round_number: int) -> None:
        """The user's answers to inputs picked at random from all the inputs, kept back from every labelling and training."""
        candidates = self._spare_inputs()
        high = min(self.answers_left(), len(candidates))
        prompt = knowledge.put(HOLDOUT_PROMPT_TEMPLATE.format(low=1, high=high, evidence=evidence, budget_line="There is no limit on these answers." if self.budget is None
                               else f"They use the same {self.budget} answers as your other checks."),
                               "holdout_amount")
        n = _ask_number(core, "holdout_amount", prompt, parse_whole, 1, high, logger, round_number, run.attempts,
                        self._why_high(len(candidates)))
        picked = random.Random(f"{self.tag}:hold:{len(self.holdout)}").sample(candidates, n)
        answers = self.ask_user_fn(picked)
        for q, answer in zip(picked, answers):
            self.holdout[q] = answer
        self.supply.reserved.update(picked)
        maybe_log(logger, "holdout_asked", n=n, queries=picked)

    def _ask_user(self, core, run, evidence: str, logger, round_number: int) -> None:
        candidates = [r for r in self._offered() if r[0] not in self.checked and self.askable(r[0])]
        high = min(self.answers_left(), len(candidates))
        prompt = knowledge.put(prompts.USER_CHECK_PROMPT_TEMPLATE.format(low=1, high=high, evidence=evidence), "user_check")
        n = _ask_number(core, "user_check", prompt, parse_whole, 1, high, logger, round_number, run.attempts,
                        self._why_high(len(candidates)))
        picked = random.Random(f"{self.tag}:check:{len(self.checked)}").sample(candidates, n)
        answers = self.ask_user_fn([r[0] for r in picked])
        for (q, label, ok), answer in zip(picked, answers):
            self.checked[q] = answer
            self.checks.append({"query": q, "label": label, "accepted": ok, "answer": answer,
                                "labels_set": self._labels_set()})
        maybe_log(logger, "user_check", n=n, rows=self.checks[-n:])

    def review(self, core, run, pool: list[Example], rule: str, relabel_fn: Callable, logger, round_number: int,
               organ_params: Optional[int] = None) -> list[Example]:
        """The training pool the core decides to train on. `relabel_fn(n, strict)` labels inputs afresh. Raises Declined
        or NoDecision."""
        pool = self.with_checked(pool)
        if self.choose_method:
            self._read_calls = str(read_calls(core, self.seeds))
        while True:
            run.state.pool = pool
            evidence = f"{run.evidence(organ_params)}\n\nYour training labels:\n{self.label_evidence(core, rule, pool)}"
            action = self.decider.menu(core, "label_review", prompts.LABEL_REVIEW_PROMPT_TEMPLATE, self.menu(pool),
                                       logger, round_number, {"evidence": evidence})
            self.report["decisions"].append({"round": round_number, "action": action, "pool": len(pool),
                                             "checked": len(self.checked), "evidence": evidence})
            if action == "train":
                return pool
            if action == "stop":
                raise Declined("core stopped at the label review: the task is not learned")
            self.actions += 1
            if action == "check":
                self._ask_user(core, run, evidence, logger, round_number)
                pool = self.with_checked(pool)
                continue
            if action == "ask":
                self.ask_more(core, logger, "the label review")
                pool = self.with_checked(pool)
                continue
            if action == "contrast":
                self._contrast(core, run, rule, evidence, logger, round_number)
                pool = self.with_checked(pool)
                continue
            if action == "suspects":
                self._ask_suspects(core, run, evidence, logger, round_number)
                pool = self.with_checked(pool)
                continue
            if action == "holdout":
                self._ask_holdout(core, run, evidence, logger, round_number)
                pool = self.with_checked(pool)
                continue
            self.relabels += 1
            if action == "read":
                self.supply.method = "direct"
            elif action == "relabel" and self.choose_method:
                self.supply.method = None
            amount = choose_amount(core, run, "training examples for a fresh set", MIN_POOL, run.total_inputs, logger,
                                   round_number, organ_params)
            res = relabel_fn(amount, action == "strict")
            rule, pool = res.rule, self.with_checked(list(res.examples))
