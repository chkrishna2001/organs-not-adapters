"""The case list (core guide steps 1-5, 19-20; tools 3 and the case check of tool 2).

The core drafts a checklist of the cases of a task (categories and the choices in each, the rules it believes, the questions
it cannot decide). Code keeps it: which cell has an example from the user, which the user marked not applicable, which is
open; the user's real inputs sorted into cases (by the core, one case number per input); how many cases were hit exactly once.

Code only records and counts. It never writes a cell, never fills a cell with an example it made, never decides that the
list is complete: `closing_lines` prints the four parts of the closing rule as facts and the core decides.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

REFUSAL_WORDS = ("refus", "out of scope", "out-of-scope", "malformed", "invalid", "reject", "another operation")


@dataclass
class Cell:
    number: int
    category: str
    text: str
    state: str = "open"                       # "open" | "example" | "na" | "none" (the user could not give an example)
    examples: list = field(default_factory=list)      # [(input, the user's answer)], written by the user for this cell

    @property
    def is_refusal(self) -> bool:
        low = self.category.lower()
        return any(w in low for w in REFUSAL_WORDS)


@dataclass
class Question:
    number: int
    text: str
    answer: Optional[str] = None              # the user's reply, as the user wrote it


class CaseList:
    def __init__(self):
        self.cells: list[Cell] = []
        self.rules: list[str] = []
        self.questions: list[Question] = []
        self.items_asked = 0                  # the running count of items the core has asked the user for
        self.real_inputs: list[str] = []      # the user's real inputs without answers, in the order given
        self.case_of: dict[str, list] = {}    # real input -> cell numbers the core named for it ([] = fits no case)
        self.asked: list[dict] = []           # every ask: {"kind", "n", "cell"}

    # ------------------------------------------------------------ the checklist the core drafts
    def add_cell(self, category: str, text: str) -> Cell:
        cell = Cell(len(self.cells) + 1, category.strip() or "cases", text.strip())
        self.cells.append(cell)
        return cell

    def cell(self, number: int) -> Optional[Cell]:
        return self.cells[number - 1] if 1 <= number <= len(self.cells) else None

    def table(self) -> str:
        """One line per cell, as the core and the user see it."""
        if not self.cells:
            return "no cases listed yet"
        rows, category = [], None
        for c in self.cells:
            if c.category != category:
                category = c.category
                rows.append(f"{category}:")
            state = {"open": "no example", "na": "not applicable (the user)", "none": "no example (the user could not give one)",
                     "example": f"{len(c.examples)} example{'s' if len(c.examples) != 1 else ''} from the user"}[c.state]
            rows.append(f"  {c.number}. {c.text} - {state}")
        for i, r in enumerate(self.rules, 1):
            rows.append(f"rule {i}: {r}")
        for q in self.questions:
            rows.append(f"question {q.number}: {q.text} - " + ("answered by the user" if q.answer else "open"))
        return "\n".join(rows)

    # ------------------------------------------------------------ what the user gave
    def give_example(self, number: int, query: str, answer: str) -> None:
        c = self.cells[number - 1]
        c.examples.append((query, answer))
        c.state = "example"

    def mark_na(self, number: int) -> None:
        c = self.cells[number - 1]
        if not c.examples:
            c.state = "na"

    def mark_none(self, number: int) -> None:
        """The user was asked for an example of this case and could not give one (it is not offered again)."""
        c = self.cells[number - 1]
        if not c.examples and c.state == "open":
            c.state = "none"

    def examples(self) -> list[tuple]:
        """The user's examples of the cases that are not refusals (an organ is trained on these)."""
        return [e for c in self.cells if not c.is_refusal for e in c.examples]

    def refusal_examples(self) -> list[str]:
        """The user's requests for the refusal cells: they have no output to train on, so they are inputs only."""
        return [q for c in self.cells if c.is_refusal for q, _a in c.examples]

    def open_cells(self) -> list[Cell]:
        return [c for c in self.cells if c.state == "open"]

    def open_questions(self) -> list[Question]:
        return [q for q in self.questions if q.answer is None]

    # ------------------------------------------------------------ real inputs sorted into cases
    def sort_inputs(self, assignment: dict[str, list]) -> None:
        """`assignment` maps an input to the cell numbers the core named (an empty list when it fits none). Numbers that
        are not cells are dropped and the input is kept as fitting none of the listed cases."""
        for q, nums in assignment.items():
            self.case_of[q] = [n for n in nums if 1 <= n <= len(self.cells)]

    def hit_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for nums in self.case_of.values():
            for n in set(nums):
                counts[n] = counts.get(n, 0) + 1
        return counts

    def unsorted(self) -> list[str]:
        return [q for q in self.real_inputs if q not in self.case_of]

    def fit_none(self) -> list[str]:
        return [q for q, nums in self.case_of.items() if not nums]

    def singleton_lines(self) -> list[str]:
        """Cases hit exactly once among the real inputs, and inputs fitting no case: facts for step 20. The Good-Turing
        estimate of the share of new cases is the number of cases hit once over the inputs sorted."""
        n = len(self.case_of)
        if not n:
            return ["real inputs sorted into cases: none"]
        counts = self.hit_counts()
        once = sorted(k for k, v in counts.items() if v == 1)
        never = [c.number for c in self.cells if counts.get(c.number, 0) == 0]
        lines = [f"real inputs sorted into cases: {n}; cases hit exactly once: {len(once)}; cases hit by none: {len(never)}; "
                 f"inputs that fit no listed case: {len(self.fit_none())}",
                 f"estimated share of cases not yet seen (cases hit once / inputs sorted, Good-Turing): {len(once) / n:.0%}"]
        return lines

    # ------------------------------------------------------------ the closing rule as facts
    def closing_lines(self, kept_back: Optional[dict[int, tuple]] = None) -> list[str]:
        """The four parts of the closing rule, each as what is the case now. `kept_back` maps a cell number to (right, n)
        of the core's current labelling on the user's kept-back answers sorted into that cell."""
        lines = []
        open_ = [c for c in self.cells if c.state in ("open", "none")]
        none = [c.number for c in self.cells if c.state == "none"]
        qs = self.open_questions()
        lines.append("1. every case has an example or is marked not applicable: " +
                     ("yes" if not open_ else f"no, no example for case(s) {', '.join(str(c.number) for c in open_)}" +
                      (f" (the user could not give one for case(s) {', '.join(map(str, none))})" if none else "")) +
                     "; open questions: " + (str(len(qs)) if qs else "none"))
        lines.append("2. a new batch of the user's real inputs adds no new case: " + self.singleton_lines()[-1]
                     if self.case_of else "2. a new batch of the user's real inputs adds no new case: no real inputs sorted yet")
        if kept_back:
            wrong = sorted(n for n, (r, k) in kept_back.items() if k and r < k)
            lines.append("3. kept-back answers right in every case: " +
                         ("yes" if not wrong else f"no, a miss in case(s) {', '.join(map(str, wrong))}") +
                         f" (cases with at least one kept-back answer: {sum(1 for _r, k in kept_back.values() if k)})")
        else:
            lines.append("3. kept-back answers right in every case: no kept-back answers sorted into cases yet")
        refusals = [c for c in self.cells if c.is_refusal]
        miss = [c.number for c in refusals if c.state in ("open", "none")]
        lines.append("4. every refusal kind has an example: " +
                     ("no refusal kinds listed" if not refusals else "yes" if not miss else
                      f"no, no example for refusal case(s) {', '.join(map(str, miss))}"))
        return lines

    def status(self, kept_back: Optional[dict[int, tuple]] = None) -> str:
        head = (f"The case list (items you have asked the user for so far: {self.items_asked}; "
                f"real inputs given: {len(self.real_inputs)}):")
        return head + "\n" + self.table() + "\nThe closing rule, as it stands:\n" + "\n".join(self.closing_lines(kept_back))


# ---------------------------------------------------------------------------------------------- reading the core's lists
_FENCE = re.compile(r"^```[a-zA-Z]*\s*$")
_BULLET = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_KEY = re.compile(r"^\W*(CATEGORY|CELL|CASE|RULE|QUESTION)\b\W*(?:\d+\W*)?\s*[:=\-]?\s*(.*)$", re.IGNORECASE)
_HEADING = re.compile(r"^\W*(.+?)\W*:\s*$")
_PREAMBLE = re.compile(r"^(sure|here|ok|okay|certainly|below|the following|checklist)\b", re.IGNORECASE)


def parse_checklist(raw: str, max_cells: int = 60) -> tuple[Optional[CaseList], str]:
    """(the case list, how it was read) or (None, why not). Accepted forms (the form asked for is one line per entry, each
    starting with CATEGORY, CELL, RULE or QUESTION), and the ones real replies come in: markdown bullets or numbers in front,
    bold marks, a fenced block, a bare heading line ending in a colon with bullets under it, and a sentence of introduction.
    A line that is none of these ends the reading as unclear only when no cell was found."""
    lines = [x.rstrip() for x in raw.splitlines()]
    cl = CaseList()
    category, noted = "cases", []
    for line in lines:
        s = line.strip()
        if not s or _FENCE.match(s) or s.startswith("#"):
            if s.startswith("#"):
                category = s.lstrip("# ").rstrip(":").strip() or category
            continue
        s = _BULLET.sub("", s).strip().strip("*`_ ").strip()
        m = _KEY.match(s)
        if m:
            key, rest = m.group(1).upper(), m.group(2).strip().strip("*`_| ").strip()
            if not rest:
                continue
            if key == "CATEGORY":
                category = rest
            elif key in ("CELL", "CASE"):
                if len(cl.cells) < max_cells:
                    cl.add_cell(category, rest)
            elif key == "RULE":
                cl.rules.append(rest)
            else:
                cl.questions.append(Question(len(cl.questions) + 1, rest))
            continue
        h = _HEADING.match(s)
        if h and not _BULLET.match(line):
            category = h.group(1).strip()
            continue
        if _BULLET.match(line) and len(cl.cells) < max_cells and len(s) > 1:
            cl.add_cell(category, s)
            noted.append("bullets read as cells")
            continue
        if _PREAMBLE.match(s):
            continue
        noted.append("a line that was not read")
    if not cl.cells:
        return None, ("no case was found: write one line per case, each starting with CELL, under a line starting with "
                      "CATEGORY, and RULE or QUESTION lines for the rest")
    how = "exact" if not noted else "; ".join(dict.fromkeys(noted))
    return cl, how


_NUMS = re.compile(r"\d+")


def parse_sorting(raw: str, inputs: list[str], n_cells: int,
                  names: Optional[dict[str, int]] = None) -> tuple[Optional[dict], str]:
    """The core's sorting of numbered real inputs into case numbers. One line per input: `<input number>: <case numbers>`
    or `<input number>: NONE`. A case may also be named by its exact text (`names`: text -> number). Accepts a leading bullet, `=`/`->`/`-`  as the separator, 'case 3', and fenced blocks. An input
    with no line is left unsorted (reported). Returns ({input: [cell numbers]}, how)."""
    out: dict = {}
    notes = []
    for line in raw.splitlines():
        s = _BULLET.sub("", line.strip().strip("`*")).strip()
        m = re.match(r"^(?:input\s*)?#?(\d+)\s*(?::|=|->|→|-|–)\s*(.*)$", s, re.IGNORECASE)
        if not m:
            continue
        i = int(m.group(1))
        if not 1 <= i <= len(inputs):
            notes.append(f"line for input {i} dropped (there are {len(inputs)} inputs)")
            continue
        rest = m.group(2).strip().rstrip(".")
        if rest.upper().startswith("NONE") or rest.lower() in ("no case", "none of them", "n/a"):
            out[inputs[i - 1]] = []
        else:
            nums = sorted({int(x) for x in _NUMS.findall(rest) if 1 <= int(x) <= n_cells})
            named = (names or {}).get(rest.strip("\"'`* ").lower())
            if not nums and named:
                nums = [named]
            if not nums:
                notes.append(f"input {i} left unsorted: {rest[:40]!r} names no case")
                continue
            out[inputs[i - 1]] = nums
    if not out:
        return None, ("no line was in the form `<input number>: <case numbers>` (or NONE); one line per input is needed")
    left = len(inputs) - len(out)
    if left:
        notes.append(f"{left} input(s) have no sorting")
    return out, "exact" if not notes else "; ".join(notes)
