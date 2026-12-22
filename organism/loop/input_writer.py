"""The core writes training inputs itself (core guide step 10), case by case, when the user's own inputs are too few.

The user cannot be asked for thousands of inputs. The core writes them from the case list: for each case it is asked for a
number of different inputs. Code carries the calls, drops repeats and inputs that cannot fit an organ's 256 bytes, records
where every input came from, and counts what it dropped. Code does not write, edit or pick inputs, and does not label them
(labelling is the later, separate step of the loop).

How many to write and how they are spread over the cases are harness choices (see the pre-registration): the number is the
core's `WRITE <n>` ask; the spread is round-robin over the cases that are not refusals.
"""
from __future__ import annotations

import re
from organism.loop import knowledge
from organism.loop.session_log import maybe_log

PER_CALL = 20              # inputs asked for in one call
WRITE_TOKENS = 700
WRITE_TEMPERATURE = 0.8    # as the amplify sampling: the inputs must differ from each other
MAX_INPUT_BYTES = 700      # an organ reads 1,024 bytes, input and answer together
MAX_ROUNDS = 6             # calls per input wanted, a runaway guard

TEMPLATE = """You are making training inputs for a small model that will learn this task from examples:
{task}

Examples the user gave (input -> the exact output the user wants):
{examples}
{knowledge}
Write {k} different new inputs that belong to this case: {case}
Make them differ from each other and from the examples: vary the wording, the length, the values and the noise. Write only the inputs, not the outputs.
"""
RULE = "\nOutput exactly {k} lines, one input per line, and nothing else.\n"

_BULLET = re.compile(r"^\s*(?:[-*•]+|\d+[.)]|input\s*\d+\s*[:.)])\s*", re.IGNORECASE)


def read_lines(raw: str) -> list:
    """The inputs in a reply: one per line; bullets, numbers, quotes and fences are taken off; a line that introduces the
    list (ends with a colon) or repeats the instruction is not an input."""
    out = []
    for line in raw.splitlines():
        s = _BULLET.sub("", line.strip()).strip().strip("`\"'").strip()
        if not s or s.startswith("```") or s.endswith(":") or re.match(r"^(here are|sure|certainly|these are)\b", s, re.I):
            continue
        out.append(s)
    return out


class InputWriter:
    def __init__(self, task: str, attempts: int = MAX_ROUNDS):
        self.task, self.attempts = task, attempts
        self.dropped = {"repeat": 0, "too long": 0, "an example": 0}
        self.calls = 0
        self.case_for: dict = {}      # written input -> the case number it was written for

    def write(self, core, case_list, n: int, known: set, examples: list, logger=None) -> list:
        """Up to n new inputs, none in `known`; `case_list` supplies the cases (refusal cells are skipped).
        `known` is updated with what is returned."""
        cells = [c for c in case_list.cells if not c.is_refusal] or case_list.cells
        if not cells or n <= 0:
            return []
        given = {q for q, _a in examples}
        shown = "\n".join(f"{q} -> {a}" for q, a in examples[:12]) or "none"
        out: list = []
        rounds = 0
        while len(out) < n and rounds < self.attempts * max(1, n // PER_CALL + 1):
            batch = []
            for k in range(min(len(cells), max(1, (n - len(out) + PER_CALL - 1) // PER_CALL))):
                cell = cells[(rounds + k) % len(cells)]
                want = min(PER_CALL, n - len(out))
                batch.append((cell, want, TEMPLATE.format(task=self.task, examples=shown, knowledge=knowledge.block("write_inputs"),
                                                          k=want, case=f"{cell.category}: {cell.text}") + RULE.format(k=want)))
            rounds += len(batch)
            replies = core.generate_many([p for _c, _w, p in batch], temperature=WRITE_TEMPERATURE, max_new_tokens=WRITE_TOKENS)
            self.calls += len(batch)
            for (cell, want, _p), raw in zip(batch, replies):
                for q in read_lines(raw)[:2 * want]:
                    if q in known or q in out:
                        self.dropped["repeat"] += 1
                    elif q in given:
                        self.dropped["an example"] += 1
                    elif len(q.encode("utf-8")) > MAX_INPUT_BYTES:
                        self.dropped["too long"] += 1
                    elif len(out) < n:
                        out.append(q)
                        self.case_for[q] = cell.number
                maybe_log(logger, "inputs_written", case=cell.number, asked=want, kept_so_far=len(out))
        known.update(out)
        return out
