"""The case stage (core guide section 1, 2, 7; tools 2 and 3): before any labelling, the core drafts the checklist of the
task's cases and asks the user for what it needs, one typed ask at a time, until it says it is ready or stops.

The user is a `UserChannel`. A real run's user types; a measured run's simulated user answers from a task generator and is
declared in the pre-registration. Code carries the asks to the user, records what came back, counts the items asked, and
prints the case list. It never writes a cell, never invents an example, never picks an ask and never decides the list is
complete (the closing rule is printed as facts). Resource caps (user effort per task, asks per task) are listed in the
pre-registration.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from organism.core.fit import fit
from organism.core.frozen_core import Example
from organism.loop import cases as cs
from organism.loop import case_tools as ct
from organism.loop import knowledge
from organism.loop.decide import REASON_REQUEST, REASON_TOKENS, _THEN, rotate
from organism.loop.reask import ask_until
from organism.loop.session_log import maybe_log

MAX_ASKS = 20              # typed asks of the stage before the first labelling
MAX_LATER_ASKS = 10        # typed asks in all of the core's returns from later steps (its own allowance, so that a stage
                           # that used its asks up can still be returned to)
MAX_UNREAD = 10            # asks that could not be read (3 attempts each) before the stage ends
MAX_WRITE_PER_ASK = 500    # inputs the core may write in one ask
MAX_WRITTEN = 6000         # inputs the core may write per task (calls, not the user's effort)
DRAFT_TOKENS = 700
SORT_TOKENS = 400
ASK_TOKENS = 24
SORT_CHUNK = 40            # real inputs sorted into cases in one reply
SHOWN_REPLY = 200


class UserChannel(Protocol):
    def example_for(self, category: str, case_text: str) -> object:
        """The user's input and exact output for a case, as (input, answer); "NA" if the case does not apply; None if the
        user cannot give one."""

    def real_inputs(self, n: int) -> list:
        """Up to n real inputs from the user's own work, without answers (fewer when the user has no more)."""

    def answers(self, inputs: list) -> list:
        """The user's exact answers to these inputs."""

    def refusal_examples(self, n: int) -> list:
        """Up to n requests the organ should refuse (out of scope, malformed, another operation)."""

    def answer_question(self, text: str) -> Optional[str]:
        """The user's reply to a question of the core's, or None."""

    def can_answer(self, query: str) -> bool:
        """Whether the user can give the exact answer to this input (a person can for any input of their task; a simulated
        user only for inputs it holds an answer for)."""


@dataclass
class StageResult:
    cases: cs.CaseList
    seeds: list = field(default_factory=list)          # Example per user example of a case, in cell order
    inputs: list = field(default_factory=list)         # the user's real inputs (unlabelled, minus the kept-back ones)
    holdout: dict = field(default_factory=dict)        # input -> the user's answer, kept back from labelling and training
    refusal_inputs: list = field(default_factory=list)
    history: list = field(default_factory=list)
    declined: Optional[str] = None                     # the core's reason when it refused the task
    records: list = field(default_factory=list)
    written: list = field(default_factory=list)        # inputs the core wrote itself, in the order written
    written_case: dict = field(default_factory=dict)   # written input -> the case number it was written for
    provenance: dict = field(default_factory=dict)     # input -> "user" | "invented" (as the pool report names them)
    dropped: dict = field(default_factory=dict)        # what the writer dropped: repeats, too long, copies of examples


# ---------------------------------------------------------------------------------------------- prompts
DRAFT_TEMPLATE = """You are to teach a small new model (an organ, trained from scratch) one task from examples the user gives. The user described the task like this:
{task}

Examples the user has given so far:
{examples}
{knowledge}
Write the checklist of this task's cases. One entry per line, each line starting with one of these words:
CATEGORY <the name of a group of cases>
CELL <one case: one output label or form, a branch of the rule, an input form, an edge, a kind of noise, or a kind of request to refuse>
RULE <a rule you believe, in one line>
QUESTION <something you cannot decide and the user must answer>
CELL lines belong to the CATEGORY line above them. If the task needs facts the input does not contain, write one line REFUSE followed by your reason instead.
"""
DRAFT_RULE = "\nOutput the checklist, one entry per line, and nothing else.\n"

SORT_TEMPLATE = """The cases of the task:
{table}

Real inputs the user gave, without answers:
{inputs}

For each input write the numbers of the cases it belongs to, or NONE if it fits no listed case.
"""
SORT_RULE = "\nOutput one line per input in the form `<input number>: <case numbers separated by commas, or NONE>` and nothing else.\n"

ASK_TEMPLATE = """{task_line}You are asking the user for what you need to teach the organ. {status}

What has been done so far:
{history}
{facts}{knowledge}
The asks you may make now (items asked of the user so far: {asked}{cap}; asks left: {asks_left}):
{menu}

Question: which ask do you make next?
"""
ASK_RULE = "\nOutput exactly one line and nothing else: the ask, in the form shown ({forms}).\n"


# ---------------------------------------------------------------------------------------------- reading an ask
_ASK_RE = re.compile(
    r"(?P<word>CASES|CASE|QUESTION|INPUTS|ANSWER|WRITE|REFUSE[\s_-]*EXAMPLES|CONTRAST|READY|STOP)\s*[:=#]?\s*(?:<?\s*(?P<n>[0-9][0-9,]*)\s*>?)?"
    r"(?:\s+(?:more\s+)?(?:inputs?|answers?|examples?|items?|requests?|real\s+inputs?))?\.?", re.IGNORECASE)
_WORDS = {"REFUSE EXAMPLES": "REFUSE-EXAMPLES", "REFUSE-EXAMPLES": "REFUSE-EXAMPLES", "REFUSE_EXAMPLES": "REFUSE-EXAMPLES"}


_ITEM = r"(?:CASES?\s*[:=#]?\s*)?<?\s*\d+\s*>?\s*[,;]?\s*(?:and\s+)?"
_SEVERAL = re.compile(r"CASES?\s*[:=#]?\s*<?\s*\d+\s*>?\s*[,;]?\s*(?:and\s+)?(?:" + _ITEM + r")*\.?", re.IGNORECASE)


def _several_cases(line: str) -> Optional[list]:
    """The case numbers of a line that names several cases (`CASE 3 CASE 4`, `CASE 3, 4, 5`, `CASES 3 4 5`), else None. The
    core wrote these lines again and again in the Ep116 replay; they say exactly which cases it wants an example of."""
    if _SEVERAL.fullmatch(line.strip()) is None:
        return None
    nums = [int(x) for x in re.findall(r"\d+", line)]
    return list(dict.fromkeys(nums)) if len(set(nums)) > 1 else None


def read_ask(raw: str, allowed: dict, bounds: Optional[dict] = None) -> tuple[Optional[tuple], str]:
    """((word, n or None), how it was read) or (None, why). `allowed` maps an ask word to (low, high) of its number
    ((0, 0) for a word with no number). The reply must be one line holding one ask; markdown marks, a trailing full stop,
    the menu's own wording copied (`CASE <n> = ...`) and a number written `#3`, `3,` or `<3>` are read; anything else is
    returned to the core."""
    text = raw.strip().strip("`*\"'").strip()
    lines = [x.strip().strip("`*\"'").strip() for x in text.splitlines() if x.strip()]
    if len(lines) != 1:
        return None, ("it is not one line holding one ask in the form shown (an ask has its word and its number, and nothing "
                      "else; the reasons are not part of the line)")
    line = lines[0]
    copied = line.split(" = ")[0].strip() if " = " in line else line
    how = "exact" if copied == line else "the menu line copied; read from its form"
    m = _ASK_RE.fullmatch(copied.replace("<number>", "").replace("<case number>", "").replace("<question number>", "").strip())
    if m is None:
        several = _several_cases(line)
        if several is not None:
            if "CASE" not in allowed:
                return None, f"{line!r}: CASE is not an ask now"
            low, high = allowed["CASE"]
            bad = [x for x in several if not low <= x <= high]
            if bad:
                return None, f"{line!r}: the case numbers must be from {low} to {high}"
            return ("CASE", several), "several cases named on one line; one example of each is asked"
        words = re.findall(r"\b(?:CASES|CASE|QUESTION|INPUTS|ANSWER|WRITE|REFUSE[\s_-]*EXAMPLES|CONTRAST|READY|STOP)\b", line, re.IGNORECASE)
        if len(words) > 1:
            return None, (f"{line!r} holds {len(words)} asks; an ask is one word with its number (several CASE numbers may share a "
                          "line); make one ask per reply")
        return None, f"{line!r} is not one of the asks in the form shown"
    word = re.sub(r"[\s_-]+", " ", m.group("word").upper()).replace("REFUSE EXAMPLES", "REFUSE-EXAMPLES")
    if word == "CASES" and "CASES" not in allowed and "CASE" in allowed:
        return None, "CASES is not an ask now; CASE takes one case number"
    if word not in allowed:
        return None, f"{word} is not one of the asks offered now"
    low, high = allowed[word]
    n = m.group("n")
    if (low, high) == (0, 0):
        if n:
            return None, f"{word} has no number"
        return (word, None), how
    if n is None:
        return None, f"{word} needs a number from {low} to {high}"
    n = int(n.replace(",", ""))
    if not low <= n <= high:
        why = f"the number for {word} must be from {low} to {high}"
        if n > high and bounds and word in bounds:
            why += f": {bounds[word]}"
        return None, why
    return (word, n), how


# ---------------------------------------------------------------------------------------------- the stage
class CaseStage:
    def __init__(self, user: UserChannel, task: str, first_examples: Optional[list] = None, max_items: Optional[int] = None,
                 max_asks: int = MAX_ASKS, attempts: int = 3, contrast_fn: Optional[Callable[[], list]] = None,
                 kept_back_fn: Optional[Callable[[cs.CaseList], dict]] = None, facts_fn: Optional[Callable[[], str]] = None,
                 writer=None, later_asks: int = MAX_LATER_ASKS, used_fn: Optional[Callable[[], set]] = None):
        """`first_examples`: the (input, answer) pairs the user gave with the task. `contrast_fn() -> inputs` lists inputs on
        which two labelling methods differ (offered as CONTRAST only when given). `kept_back_fn(cases) -> {cell: (right,
        n)}` scores the core's labelling on kept-back answers per case when there is one. `max_items`: None = the user is
        asked for as many items as the core asks for (teaching is the user's job; the user may always give more or fewer)."""
        self.user, self.task = user, task
        self.first = list(first_examples or [])
        self.max_items = float("inf") if max_items is None else max_items
        self.max_asks, self.attempts = max_asks, attempts
        self.contrast_fn, self.kept_back_fn, self.facts_fn = contrast_fn, kept_back_fn, facts_fn
        self.writer = writer      # an InputWriter; WRITE is offered only with one
        self.later_left = later_asks
        self.returning = False    # the core came back from a later step
        self.used_fn = used_fn    # inputs already labelled, checked or trained on: they can no longer be kept back
        self.later_facts = ""     # on a return: what the later step measured, as facts
        self.bounds: dict = {}    # ask word -> the facts behind its highest number (shown when a number above it is refused)
        self.cases = cs.CaseList()
        self.result = StageResult(self.cases)
        self.asks = 0             # typed asks made (an ask that could not be read is not one)
        self.unread = 0           # asks that could not be read, each after its attempts
        self.max_unread = MAX_UNREAD

    # ---- one reasoned call (the decide.py pattern): reasoning first, then the answer in its form
    def _decide(self, core, prompt: str, rule: str, parse: Callable, tokens: int, kind: str, logger):
        thought = core.generate(f"{prompt}\n{REASON_REQUEST}\n", temperature=0.0, max_new_tokens=REASON_TOKENS)
        full = prompt + _THEN.format(reasoning=thought) + rule
        value, raw, sent, rejected = ask_until(core, full, parse, tokens, self.attempts)
        self.result.records.append({"kind": kind, "reasoning": thought, "raw": raw, "rejected": rejected, "prompt": sent,
                                    "parsed": None if value is None else str(value)[:300]})
        maybe_log(logger, "case_stage", kind=kind, prompt=sent, raw_output=raw, reasoning=thought, rejected=rejected,
                  parsed=None if value is None else str(value)[:300])
        return value, raw, rejected

    # ---- the draft
    def draft(self, core, logger) -> bool:
        examples = "\n".join(fit([f"{q} -> {a}" for q, a in self.first])) or "none"
        prompt = DRAFT_TEMPLATE.format(task=self.task, examples=examples, knowledge=knowledge.block("cases"))

        def parse(raw: str):
            first = raw.strip().strip("`*").strip()
            if re.match(r"^REFUSE\b", first, re.IGNORECASE):
                return ("REFUSE", first[6:].lstrip(" :-").strip() or "no reason given"), None
            cl, how = cs.parse_checklist(raw)
            return (("LIST", cl, how), None) if cl is not None else (None, how)

        value, raw, _rej = self._decide(core, prompt, DRAFT_RULE, parse, DRAFT_TOKENS, "cases", logger)
        if value is None:
            self.result.declined = f"the checklist could not be read: {raw[:SHOWN_REPLY]!r}"
            return False
        if value[0] == "REFUSE":
            self.result.declined = value[1]
            return False
        _tag, cl, how = value
        self.cases.cells, self.cases.rules, self.cases.questions = cl.cells, cl.rules, cl.questions
        self.result.history.append("you drafted the case list (" + (how if how != "exact" else "as asked") + ")")
        self._place_first(core, logger)
        return True

    def _cell_names(self) -> dict:
        """text -> number for the cases whose text is theirs alone, so a sorting that names a case by its text is read."""
        texts = [c.text.strip().lower() for c in self.cases.cells]
        return {t: c.number for t, c in zip(texts, self.cases.cells) if texts.count(t) == 1}

    def _sort_parser(self, chunk: list):
        def parse(raw: str):
            value, why = cs.parse_sorting(raw, chunk, len(self.cases.cells), self._cell_names())
            return (value, None) if value is not None else (None, why)
        return parse

    def _place_first(self, core, logger) -> None:
        """The examples the user gave with the task: the core names the cases each one is an example of."""
        if not self.first:
            return
        placed, unread = 0, ""
        for i in range(0, len(self.first), SORT_CHUNK):
            chunk = self.first[i:i + SORT_CHUNK]
            inputs = [q for q, _a in chunk]
            prompt = SORT_TEMPLATE.format(table=self.cases.table(), inputs="\n".join(f"{k}: {q}" for k, q in enumerate(inputs, 1)))
            value, raw, _rej = self._decide(core, prompt, SORT_RULE, self._sort_parser(inputs), SORT_TOKENS, "place_examples",
                                            logger)
            if value is None:
                unread = raw[:80]
                continue
            for q, a in chunk:
                for n in value.get(q, []):
                    self.cases.give_example(n, q, a)
                    placed += 1
        self.result.history.append(f"the user's {len(self.first)} examples given with the task: placed in {placed} case(s)" +
                                   ("" if not unread else f" (some of your sorting could not be read: {unread!r})"))

    # ---- the asks
    def _menu(self) -> tuple[list, dict]:
        c = self.cases
        left = self.max_items - c.items_asked
        asks = []
        allowed: dict = {}
        items = self._items_left()
        one = f"one ask may request any number; {items}" if left == float("inf") else items

        def upto(n) -> str:
            return "1 or more" if n == float("inf") else f"1 to {n}"
        answerable = len(self._unanswered())
        self.bounds = {"INPUTS": one, "REFUSE-EXAMPLES": one,
                       "ANSWER": f"real inputs given whose answers can be kept back: {answerable}; {one}",
                       "WRITE": (f"one ask may write at most {MAX_WRITE_PER_ASK} inputs; inputs you may still write in this "
                                 f"task: {max(0, MAX_WRITTEN - len(self.result.written))}")}
        if self.asks < self.max_asks and left > 0:
            op = c.open_cells()
            more = [x for x in c.cells if x.state == "example"] if self.returning else []
            if op or more:
                nums = ", ".join(str(x.number) for x in op) or "none"
                again = (f"; cases that have an example and can be asked for another: "
                         f"{', '.join(str(x.number) for x in more)}") if more else ""
                asks.append(("CASE", f"CASE <case number> = ask the user for one example (an input and the exact output they "
                                     f"want) of that case; cases with no example: {nums}{again}"))
                allowed["CASE"] = (1, len(c.cells))
            if c.open_questions():
                qn = ", ".join(str(q.number) for q in c.open_questions())
                asks.append(("QUESTION", f"QUESTION <question number> = put that question to the user; open: {qn}"))
                allowed["QUESTION"] = (1, len(c.questions))
            asks.append(("INPUTS", f"INPUTS <number> = ask the user for that many real inputs from their own work, without "
                                   f"answers ({upto(left)})"))
            allowed["INPUTS"] = (1, left)
            if c.real_inputs and self._unanswered():
                usable = (" (only inputs not yet labelled, checked or trained on can be kept back)"
                          if self.returning else "")
                asks.append(("ANSWER", f"ANSWER <number> = ask the user for the exact answers to that many of the real inputs "
                                       f"given; you keep them back from labelling and training to test with{usable} (1 to "
                                       f"{min(left, len(self._unanswered()))})"))
                allowed["ANSWER"] = (1, min(left, len(self._unanswered())))
            self._offer_write(asks, allowed)
            asks.append(("REFUSE-EXAMPLES", f"REFUSE-EXAMPLES <number> = ask the user for that many requests the organ should "
                                            f"refuse ({upto(left)})"))
            allowed["REFUSE-EXAMPLES"] = (1, left)
            if self.contrast_fn is not None:
                asks.append(("CONTRAST", "CONTRAST = ask the user for the exact answer to the input on which your two ways of "
                                         "labelling differ most"))
                allowed["CONTRAST"] = (0, 0)
        if self.asks < self.max_asks and left <= 0:      # no user effort left; writing asks the user for nothing
            self._offer_write(asks, allowed)
        if allowed or True:
            asks.append(("READY", "READY = you have what you need; go on to making the training examples"))
            allowed["READY"] = (0, 0)
            asks.append(("STOP", "STOP = this task cannot be learned by a small organ; refuse it"))
            allowed["STOP"] = (0, 0)
        return rotate(asks, self.asks), allowed

    def _items_left(self) -> str:
        if self.max_items == float("inf"):
            return "there is no limit on the items you may ask the user for"
        return f"items you may still ask the user for: {max(0, self.max_items - self.cases.items_asked)}"

    def _offer_write(self, asks: list, allowed: dict) -> None:
        c = self.cases
        if self.writer is not None and len(self.result.written) < MAX_WRITTEN and c.cells:
            room = min(MAX_WRITE_PER_ASK, MAX_WRITTEN - len(self.result.written))
            asks.append(("WRITE", f"WRITE <number> = you write that many new inputs yourself, spread over the cases (1 to "
                                  f"{room}; the user is not asked for anything; they are labelled later like the user's inputs; "
                                  f"written so far: {len(self.result.written)} of at most {MAX_WRITTEN} in this task)"))
            allowed["WRITE"] = (1, room)

    def _unanswered(self) -> list:
        used = self.used_fn() if (self.returning and self.used_fn) else set()
        return [q for q in self.cases.real_inputs if q not in self.result.holdout and q not in used]

    def _take(self, n: int) -> int:
        n = min(n, self.max_items - self.cases.items_asked)
        self.cases.items_asked += n
        return n

    def _sort_new(self, core, logger, fresh: list) -> None:
        """The core sorts newly given real inputs into cases; code counts."""
        for i in range(0, len(fresh), SORT_CHUNK):
            chunk = fresh[i:i + SORT_CHUNK]
            prompt = SORT_TEMPLATE.format(table=self.cases.table(), inputs="\n".join(f"{k}: {q}" for k, q in enumerate(chunk, 1)))
            value, raw, _rej = self._decide(core, prompt, SORT_RULE, self._sort_parser(chunk), SORT_TOKENS, "sort_inputs",
                                            logger)
            if value is None:
                self.result.history.append(f"your sorting of {len(chunk)} real inputs into cases could not be read and they were "
                                           f"left unsorted: {raw[:80]!r}")
                continue
            self.cases.sort_inputs(value)
            note = cs.parse_sorting(raw, chunk, len(self.cases.cells), self._cell_names())[1]
            if note != "exact":
                self.result.history.append(f"your sorting was read ({note})")

    def _do(self, core, word: str, n: Optional[int], logger) -> str:
        c, u = self.cases, self.user
        if word == "CASE":
            cell = c.cell(n)
            if cell is None or not (cell.state == "open" or (self.returning and cell.state == "example")):
                return f"case {n} already has an answer from the user; nothing was asked"
            if not self._take(1):
                return "the cap on items asked of the user is used up; nothing was asked"
            got = u.example_for(cell.category, cell.text)        # one (input, answer), or as many as the user gives
            pairs = got if isinstance(got, list) else [got] if got and got != "NA" else []
            c.items_asked += max(0, len(pairs) - 1)
            c.asked.append({"kind": "CASE", "n": max(1, len(pairs)), "cell": n})
            if got == "NA":
                c.mark_na(n)
                return f"the user marked case {n} not applicable"
            if not got:
                c.mark_none(n)
                return f"the user could not give an example of case {n}; it is not offered again"
            new = [(q, a) for q, a in pairs if q not in self.result.holdout]
            if not new:
                return (f"the user's example of case {n} is an input whose answer is kept back, so it was not added to the "
                        "examples")
            for q, a in new:
                c.give_example(n, q, a)
            return (f"the user gave an example of case {n}" if len(new) == 1
                    else f"the user gave {len(new)} examples of case {n}")
        if word == "QUESTION":
            q = c.questions[n - 1]
            if not self._take(1):
                return "the cap on items asked of the user is used up; nothing was asked"
            q.answer = u.answer_question(q.text) or None
            c.asked.append({"kind": "QUESTION", "n": 1, "cell": n})
            return (f"the user answered question {n}: {q.answer}" if q.answer else f"the user did not answer question {n}")
        if word == "INPUTS":
            k = self._take(n)
            got = [q for q in u.real_inputs(k) if q not in c.real_inputs]
            c.items_asked -= k - len(got)         # items the user did not give are not counted as asked
            c.real_inputs += got
            c.asked.append({"kind": "INPUTS", "n": k})
            self._sort_new(core, logger, got)
            return f"the user gave {len(got)} real inputs (asked for {k}); {c.singleton_lines()[-1]}"
        if word == "WRITE":
            known = set(c.real_inputs) | set(self.result.written)
            got = self.writer.write(core, c, n, known, c.examples() + list(self.first), logger)
            self.result.written += got
            self.result.written_case.update({q: self.writer.case_for[q] for q in got})
            self.result.dropped = dict(self.writer.dropped)
            c.asked.append({"kind": "WRITE", "n": len(got)})
            dropped = ", ".join(f"{v} {k}" for k, v in self.writer.dropped.items() if v)
            return f"you wrote {len(got)} inputs (asked for {n}{'; dropped: ' + dropped if dropped else ''})"
        if word == "ANSWER":
            pool = self._unanswered()
            pick = random.Random(f"answer:{len(self.result.holdout)}").sample(pool, min(self._take(n), len(pool)))
            for q, a in zip(pick, u.answers(pick)):
                self.result.holdout[q] = a
            c.asked.append({"kind": "ANSWER", "n": len(pick)})
            return f"the user answered {len(pick)} real inputs; they are kept back from labelling and training"
        if word == "REFUSE-EXAMPLES":
            k = self._take(n)
            got = u.refusal_examples(k)
            c.items_asked -= k - len(got)
            self.result.refusal_inputs += got
            c.asked.append({"kind": "REFUSE-EXAMPLES", "n": len(got)})
            return f"the user gave {len(got)} requests to refuse (asked for {k})"
        if word == "CONTRAST":
            todo = [q for q in (self.contrast_fn() or []) if q not in self.result.holdout]
            if not todo or not self._take(1):
                return "no input is left on which the two ways of labelling differ, or the cap is used up; nothing was asked"
            q = todo[0]
            self.result.holdout[q] = u.answers([q])[0]
            c.asked.append({"kind": "CONTRAST", "n": 1})
            return f"the user answered the input on which your labellings differ: {q[:80]!r} -> {self.result.holdout[q]!r}"
        return ""

    def run(self, core, logger=None) -> StageResult:
        if not self.draft(core, logger):
            return self._finish()
        return self._ask_loop(core, logger)

    # ---- returning from a later step (the core's choice; code never calls this on its own)
    def can_return(self) -> bool:
        return (bool(self.cases.cells) and self.result.declined is None and self.later_left > 0
                and self.unread < self.max_unread)

    def resume(self, core, logger=None, facts: str = "", where: str = "a later step") -> StageResult:
        """The same asks again, on the same case list, until READY, STOP or the allowance for returns is used up."""
        if not self.can_return():
            return self.result
        self.returning, self.later_facts = True, facts
        start, self.max_asks = self.asks, self.asks + self.later_left
        self.result.history.append(f"you came back from {where} to ask the user for more")
        try:
            return self._ask_loop(core, logger)
        finally:
            self.later_left -= self.asks - start

    def limits_line(self) -> str:
        """The resource caps of the asks, as facts."""
        later = ("" if self.returning else f"; after this stage you may come back to these asks from later steps, with "
                 f"{self.later_left} asks for all returns together")
        return (f"Limits: asks left: {max(0, self.max_asks - self.asks)}{later}; {self._items_left()}; replies that could not be read: {self.unread} (at "
                f"{self.max_unread} the asking ends and cannot be returned to)")

    def _ask_loop(self, core, logger) -> StageResult:
        while True:
            menu, allowed = self._menu()
            kept = self.kept_back_fn(self.cases) if self.kept_back_fn else None
            prompt = ASK_TEMPLATE.format(
                task_line=f"The task: {self.task}\n", status=self.cases.status(kept),
                history="\n".join(f"- {h}" for h in self.result.history[-12:]) or "- nothing yet",
                facts=(("\n" + self.facts_fn() + "\n") if self.facts_fn else "")
                      + (f"\nWhat the later step measured:\n{self.later_facts}\n" if self.returning and self.later_facts else "")
                      + f"\n{self.limits_line()}\n", knowledge=knowledge.block("case_ask"),
                asked=self.cases.items_asked,
                cap="" if self.max_items == float("inf") else f" of at most {self.max_items}", asks_left=max(0, self.max_asks - self.asks),
                menu="\n".join(d for _w, d in menu))
            forms = ", ".join(d.split(" = ")[0] for _w, d in menu)
            parsed, raw, rejected = self._decide(core, prompt, ASK_RULE.format(forms=forms),
                                                 lambda r: (lambda v: (v[0], None) if v[0] else (None, v[1]))(
                                                     read_ask(r, allowed, self.bounds)),
                                                 ASK_TOKENS, "case_ask", logger)
            if parsed is None:
                # a reply that could not be read asks nothing of the user and is not one of the typed asks; a cap on unread
                # replies ends a stage that cannot be read at all
                self.unread += 1
                self.result.history.append(f"your ask could not be read and nothing was asked of the user: you wrote {raw[:120]!r}; "
                                           + (rejected[-1]["why"] if rejected else ""))
                if self.unread >= self.max_unread:
                    self.result.history.append("too many of your asks could not be read; the stage ends")
                    return self._finish()
                continue
            self.asks += 1
            word, n = parsed
            how = read_ask(raw, allowed)[1]
            if how != "exact":
                self.result.history.append(f"your ask {raw[:100]!r} was read as {word}{'' if n is None else ' ' + str(n)} ({how})")
            if word == "READY":
                self.result.history.append("you said you have what you need")
                return self._finish()
            if word == "STOP":
                self.result.declined = "the core stopped at the case stage: this task cannot be learned by a small organ"
                return self._finish()
            for k in (n if isinstance(n, list) else [n]):
                self.result.history.append(self._do(core, word, k, logger))
            if self.asks >= self.max_asks:
                self.result.history.append("the asks you were allowed are used up")
                return self._finish()

    def _finish(self) -> StageResult:
        r, c = self.result, self.cases
        given = {q for q, _a in c.examples()}
        r.seeds = [Example(q, a) for q, a in c.examples()] + [Example(q, a) for q, a in self.first if q not in given]
        r.refusal_inputs = list(dict.fromkeys(r.refusal_inputs + c.refusal_examples()))
        real = [q for q in c.real_inputs if q not in r.holdout]
        r.inputs = real + [q for q in r.written if q not in real]
        r.provenance = {**{q: "invented" for q in r.written}, **{q: "user" for q in real},
                        **{q: "user" for q, _a in c.examples()}, **{e.query: "user" for e in r.seeds}}
        return r
