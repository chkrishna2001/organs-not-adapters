"""The person behind the page, as the case stage's `UserChannel` (organism/loop/case_stage.py), and the files they gave.

The person confirms everything that reaches the core. Uploaded files only pre-fill cards. The held-out examples are
never shown, offered or accepted here: an input that equals one of them is turned away.
"""
from __future__ import annotations

import csv
import io
import json
import random
from typing import Optional

from ui.chat.state import ChatState

MIN_HELD_CORRECT = 30       # the user's choice (2026-12-17): split evenly into gate, served-path and certification checks
MIN_HELD_REFUSE = 20        # split evenly into served-path and certification checks
MAX_REQUEST_BYTES = 180     # an organ reads 256 bytes, request and answer together


class BadInput(ValueError):
    pass


def parse_lines(text: str) -> list[str]:
    return list(dict.fromkeys(x.strip() for x in (text or "").splitlines() if x.strip()))


def parse_pairs(text: str) -> list[tuple[str, str]]:
    """(input, answer) from JSON lines ({"input":..,"output":..}), or tab-separated, or CSV with two columns."""
    lines = [x for x in (text or "").splitlines() if x.strip()]
    if not lines:
        return []
    out = []
    if lines[0].lstrip().startswith("{"):
        for n, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
                q = row.get("input", row.get("query"))
                a = row.get("output", row.get("answer"))
                out.append((str(q).strip(), a if isinstance(a, str) else json.dumps(a, separators=(",", ":"))))
                if q is None or a is None:
                    raise ValueError
            except (ValueError, AttributeError):
                raise BadInput(f"line {n} is not a JSON object with \"input\" and \"output\"") from None
    else:
        tab = "\t" in lines[0]
        rows = [x.split("\t") for x in lines] if tab else list(csv.reader(io.StringIO("\n".join(lines))))
        for n, row in enumerate(rows, 1):
            if len(row) != 2:
                raise BadInput(f"line {n} needs exactly two columns (input{'<tab>' if tab else ','}output), got {len(row)}")
            out.append((row[0].strip(), row[1].strip()))
        if out and (out[0][0].lower(), out[0][1].lower()) in (("input", "output"), ("query", "answer")):
            out = out[1:]
    seen: dict = {}
    for q, a in out:
        if not q or not a:
            raise BadInput("every row needs both an input and an output")
        seen[q] = a
    return list(seen.items())


class Held:
    """The held-out examples, split into the blocks the fixed code scores. The core only ever gets counts."""

    def __init__(self, correct: list, refuse: list, tag: str):
        if len(correct) < MIN_HELD_CORRECT:
            raise BadInput(f"the held-out answers file needs at least {MIN_HELD_CORRECT} different rows; it has {len(correct)}")
        if len(refuse) < MIN_HELD_REFUSE:
            raise BadInput(f"the must-refuse file needs at least {MIN_HELD_REFUSE} different lines; it has {len(refuse)}")
        correct, refuse = list(correct), list(refuse)
        random.Random(tag).shuffle(correct)
        random.Random(tag + ":refuse").shuffle(refuse)
        self.user_val, self.serve, self.cert = correct[0::3], correct[1::3], correct[2::3]
        self.serve_refuse, self.cert_refuse = refuse[0::2], refuse[1::2]
        self.queries = {q for q, _a in correct} | set(refuse)

    def counts(self) -> dict:
        return {"gate": len(self.user_val), "served path": len(self.serve), "certification": len(self.cert),
                "served path (refuse)": len(self.serve_refuse), "certification (refuse)": len(self.cert_refuse)}


class WebUser:
    IS_SIMULATION = False

    def __init__(self, state: ChatState, examples: list, inputs: list, held: Held, known_answers: Optional[dict] = None):
        """`known_answers` (sample tasks only) pre-fills answer cards; the person still sends them."""
        self.state, self.held = state, held
        self.examples = list(examples)
        self.file_inputs = [q for q in inputs if q not in held.queries]
        self.dropped_held = len(inputs) - len(self.file_inputs)
        self.used: set = {q for q, _a in self.examples}
        self.known = dict(known_answers or {})
        self.log: list = []

    def initial_examples(self, n: Optional[int] = None) -> list:
        return self.examples[:n]                     # None: every example the person gave

    def file_left(self) -> int:
        return sum(q not in self.used for q in self.file_inputs)

    def _turned_away(self, lines: list) -> list:
        bad = [q for q in lines if q in self.held.queries]
        if bad:
            self.state.emit("system", f"{len(bad)} line(s) left out",
                            "They are in your held-out files. The core must never see those, so they were not sent.")
        long = [q for q in lines if len(q.encode()) > MAX_REQUEST_BYTES]
        if long:
            self.state.emit("system", f"{len(long)} line(s) left out",
                            f"Longer than {MAX_REQUEST_BYTES} bytes; the small model cannot read them.")
        return [q for q in lines if q not in self.held.queries and len(q.encode()) <= MAX_REQUEST_BYTES]

    def example_for(self, category: str, case_text: str) -> object:
        from organism.loop import cases as cs

        refusal = any(w in category.lower() for w in cs.REFUSAL_WORDS)
        note = ""
        while True:
            r = self.state.ask_user("case", category=category, case=case_text, refusal=refusal, note=note)
            what = r.get("action")
            if what == "na":
                self.state.emit("user", "This case does not apply", case_text)
                return "NA"
            if what == "skip":
                self.state.emit("user", "No example for this case", case_text)
                return None
            try:                                     # typed rows, then a file: as many examples as the person likes
                if refusal:
                    given = [(q, "") for q in parse_lines("\n".join([str(x) for x in r.get("inputs") or []]
                                                                    + [str(r.get("file_text", ""))]))]
                else:
                    typed = [(str(q).strip(), str(a).strip()) for q, a in r.get("rows") or []]
                    half = [x for x in typed if bool(x[0]) != bool(x[1])]
                    if half:
                        note = "Each row needs both the input and the exact output."
                        continue
                    given = [x for x in typed if x[0]] + parse_pairs(str(r.get("file_text", "")))
            except BadInput as exc:
                note = f"The file could not be read: {exc}"
                continue
            if not given:
                note = "Give at least one, or choose another button."
                continue
            kept = set(self._turned_away([q for q, _a in given]))
            given = [(q, a) for q, a in dict(given).items() if q in kept]
            if not given:
                note = "That request cannot be used. Give a different one."
                continue
            self.used.update(q for q, _a in given)
            self.state.emit("user", f"{len(given)} {'request(s) to refuse' if refusal else 'example(s)'}", "",
                            rows=[[q] if refusal else [q, a] for q, a in given])
            return given[0] if len(given) == 1 else given

    def _lines(self, n: int, purpose: str) -> list:
        prefill = [q for q in self.file_inputs if q not in self.used][:n] if purpose == "inputs" else []
        rest = [q for q in self.file_inputs if q not in self.used] if purpose == "inputs" else []
        r = self.state.ask_user("lines", purpose=purpose, n=n, prefill=prefill, rest=rest, file_left=self.file_left())
        got = self._turned_away(parse_lines("\n".join(r.get("lines") or [])))     # more or fewer than asked: both are fine
        self.used.update(got)
        what = "real inputs" if purpose == "inputs" else "requests to refuse"
        self.state.emit("user", f"Sent {len(got)} {what}", "", rows=[[q] for q in got])
        return got

    def real_inputs(self, n: int) -> list:
        return self._lines(n, "inputs")

    def refusal_examples(self, n: int) -> list:
        return self._lines(n, "refusals")

    def answers(self, inputs: list, why: str = "The core asks what you want for these inputs.") -> list:
        inputs = list(inputs)
        note = ""
        while True:
            prefill = [self.known.get(q, "") for q in inputs]
            r = self.state.ask_user("answers", inputs=inputs, prefill=prefill, why=why, note=note)
            got = [str(x).strip() for x in (r.get("answers") or [])]
            if len(got) == len(inputs) and all(got):
                self.state.emit("user", f"Sent {len(got)} answers", "", rows=[[q, a] for q, a in zip(inputs, got)])
                return got
            note = "Every input needs an answer. Press Stop if you cannot go on."

    def answer_question(self, text: str) -> Optional[str]:
        r = self.state.ask_user("question", question=text)
        a = str(r.get("answer", "")).strip()
        self.state.emit("user", "Answer" if a else "No answer", a)
        return a or None

    def can_answer(self, query: str) -> bool:
        return query not in self.held.queries
