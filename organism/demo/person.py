"""A person as the task's user: the examples they type are everything the core is given, and the held-out and must-refuse
requests they type are what the gate judges on. The core never receives a held-out request; the gate draws them from here, in
this process, exactly as it does for the stand-in user. Nothing is generated on the person's behalf.

The person's text is `request => answer` per line for answered examples, and one request per line for requests to refuse.
"""
from __future__ import annotations

import random
import time
from typing import Callable

SEPARATOR = "=>"
# The only floors in code. The page tells people to give far more (the more kinds of case the examples cover, the better the
# organ and the stronger the gate's verdict); these are what the gate cannot work without: at least one example to learn from,
# and at least 3 held-out requests of each kind, because the bar is 80% of what it is given and 80% of 2 requests is 1.6.
MIN_EXAMPLES = 1
MIN_HELD_CORRECT = 3
MIN_HELD_REFUSE = 3
MIN_TRIES = 3             # requests (no answers) the core tries before any example is asked for
MAX_LINE_CHARS = 300


class SpecError(ValueError):
    """What the person typed cannot be used; the message says what to fix."""


def parse_answered(text: str, what: str) -> list:
    rows, seen = [], set()
    for number, raw in enumerate(str(text).splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if SEPARATOR not in line:
            raise SpecError(f"{what}, line {number}: write the request, then {SEPARATOR}, then the exact answer")
        request, answer = (part.strip() for part in line.split(SEPARATOR, 1))
        if not request or not answer:
            raise SpecError(f"{what}, line {number}: both the request and the answer are needed")
        if len(request) > MAX_LINE_CHARS or len(answer) > MAX_LINE_CHARS:
            raise SpecError(f"{what}, line {number}: at most {MAX_LINE_CHARS} characters on each side")
        if request in seen:
            raise SpecError(f"{what}, line {number}: this request is there twice")
        seen.add(request)
        rows.append((request, answer))
    return rows


def parse_requests(text: str, what: str) -> list:
    rows = []
    for number, raw in enumerate(str(text).splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if len(line) > MAX_LINE_CHARS:
            raise SpecError(f"{what}, line {number}: at most {MAX_LINE_CHARS} characters")
        if line not in rows:
            rows.append(line)
    return rows


def _named(title: str, description: str) -> tuple:
    title, description = str(title).strip()[:60], str(description).strip()
    if not title:
        raise SpecError("Give the task a short name.")
    if len(description) < 15:
        raise SpecError("Describe the task in a sentence or two, as you would to a colleague.")
    if len(description) > 1500:
        raise SpecError("The description is at most 1500 characters.")
    return title, description


def make_task(title: str, description: str, requests: str) -> dict:
    """What a person gives at the start: a name, a description and a few requests without answers."""
    title, description = _named(title, description)
    rows = parse_requests(requests, "Requests to try")
    if len(rows) < MIN_TRIES:
        raise SpecError(f"At least {MIN_TRIES} requests to try are needed; you gave {len(rows)}.")
    return {"title": title, "description": description, "requests": rows}


def make_spec(title: str, description: str, examples: str, refusals: str, held_correct: str, held_refuse: str) -> dict:
    """The person's form, checked. Raises SpecError with what to fix."""
    title, description = _named(title, description)
    spec = {"title": title, "description": description,
            "examples": parse_answered(examples, "Examples for the core"),
            "refusals": parse_requests(refusals, "Requests to refuse that the core may see"),
            "held_correct": parse_answered(held_correct, "Held-out examples for the gate"),
            "held_refuse": parse_requests(held_refuse, "Held-out requests to refuse for the gate")}
    for key, needed, what in (("examples", MIN_EXAMPLES, "answered examples for the core"),
                              ("held_correct", MIN_HELD_CORRECT, "held-out answered examples for the gate"),
                              ("held_refuse", MIN_HELD_REFUSE, "held-out requests to refuse for the gate")):
        if len(spec[key]) < needed:
            raise SpecError(f"At least {needed} {what} are needed; you gave {len(spec[key])}.")
    shown = {q for q, _a in spec["examples"]} | set(spec["refusals"])
    held = {q for q, _a in spec["held_correct"]} | set(spec["held_refuse"])
    if shown & held:
        raise SpecError(f"A held-out request is also one the core is given: {sorted(shown & held)[0]!r}. They must differ, "
                        "or the gate would be judging memorised requests.")
    if {q for q, _a in spec["held_correct"]} & set(spec["held_refuse"]):
        raise SpecError("A request is both held out to be answered and held out to be refused.")
    return spec


class PersonUser:
    """Same interface as `organism.agent.user.SimulatedUser`. Asked for more than the person typed, it asks the person (through
    `more`) and waits; with no answer it gives what it has."""
    IS_SIMULATION = False

    def __init__(self, spec: dict, more: Callable[[str, int], list] = None):
        self.pool = {"examples": list(spec["examples"]), "refusals": list(spec["refusals"])}
        self.held_correct, self.held_refuse = list(spec["held_correct"]), list(spec["held_refuse"])
        self.truth: dict = {}
        self.counts = {"examples": 0, "inputs": 0, "answers": 0, "refusals": 0, "questions": 0, "asked_the_person": 0}
        self.more, self.asking, self.no_more = more, False, set()

    def _take(self, kind: str, n: int) -> list:
        """Up to n rows. The person is asked at most once per call: fewer than asked for is accepted as it is."""
        out, pool, asked = [], self.pool[kind], False
        while len(out) < max(n, 0):
            if not pool and not asked and self.asking and self.more and kind not in self.no_more:
                asked = True
                self.counts["asked_the_person"] += 1
                got = self.more(kind, n - len(out)) or []
                if not got:
                    self.no_more.add(kind)
                pool += got
            if not pool:
                break
            out.append(pool.pop(0))
        return out

    def examples(self, n: int) -> list:
        out = self._take("examples", n)
        self.truth.update(out)
        self.counts["examples"] += len(out)
        return out

    def refusals(self, n: int) -> list:
        out = self._take("refusals", n)
        self.counts["refusals"] += len(out)
        return out

    def inputs(self, n: int) -> list:
        return []           # the person types answered examples; there are no requests without answers

    def answers(self, inputs: list) -> list:
        out = [(q, self.truth[q]) for q in inputs if q in self.truth]
        self.counts["answers"] += len(out)
        return out

    def held_out(self, seed: str, n_correct: int, n_refuse: int) -> tuple:
        rng = random.Random(f"{seed}:held-out")
        pick = lambda rows, n: list(rows) if len(rows) <= n else rng.sample(rows, n)      # noqa: E731
        return pick(self.held_correct, n_correct), pick(self.held_refuse, n_refuse)


def wait_for(poll: Callable[[], object], check_stop: Callable[[], None], seconds: float = None) -> object:
    """Polls until `poll` returns something other than None or the person stops the job (or `seconds`, if given, end)."""
    end = None if seconds is None else time.time() + seconds
    while end is None or time.time() < end:
        check_stop()
        got = poll()
        if got is not None:
            return got
        time.sleep(0.5)
    return None
