"""The training guide as a lookup the core chooses (2026-12-12, development; record in
docs/analysis/phase3-remediation-experiments/guide_and_core_dev.md).

Before a decision the core is told the guide exists and shown its section titles; it names the sections it wants to read,
or NONE. The named sections are added to that decision's prompt. Code applies nothing from the guide, picks no section
and reads no meaning into an unclear reply (then nothing is added). Off unless a TrainingGuide is passed in.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from organism.loop.session_log import maybe_log

GUIDE_PATH = Path(__file__).resolve().parents[1] / "guide" / "training_guide.md"
MAX_SECTIONS = 3          # per decision, so the prompt stays within the core's context
CONSULT_TOKENS = 24

_ASK = ("\n\nBefore you decide: a training guide is available to you (advice on training very small models and on "
        "test requests that must be refused; code applies nothing from it). Its sections:\n{index}\nYou may read up to "
        "{most} of them for this decision.\nReply with the numbers of the sections you want, separated by commas, or "
        "NONE, and nothing else.\n")
_BLOCK = ("\n\nFrom the training guide (the sections you asked to read; advice only, the choice is yours):\n{text}\n")
_NUMBERS_RE = re.compile(r"(?:sections?\s*:?\s*)?#?\d+(?:(?:\s*,\s*|\s+and\s+|\s+&\s+|\s+)#?\d+)*\s*\.?",
                         re.IGNORECASE)
_HEADING_RE = re.compile(r"^## (\d+)\. (.+)$")


class TrainingGuide:
    def __init__(self, path: Path = GUIDE_PATH, max_sections: int = MAX_SECTIONS):
        self.sections: dict[int, tuple[str, str]] = {}
        self.max_sections = max_sections
        self.consults: list[dict] = []
        number, title, body = None, "", []
        for line in Path(path).read_text(encoding="utf-8").splitlines() + ["## end"]:
            if line.startswith("## "):
                if number is not None:
                    self.sections[number] = (title, "\n".join(body).strip())
                m = _HEADING_RE.match(line)
                number, title, body = (int(m.group(1)), m.group(2).strip(), []) if m else (None, "", [])
            elif number is not None:
                body.append(line)
        if not self.sections:
            raise ValueError(f"no numbered sections in {path}")

    def index(self) -> str:
        return "\n".join(f"{n}: {title}" for n, (title, _body) in sorted(self.sections.items()))

    def read_reply(self, raw: str) -> tuple[Optional[list], str]:
        """(section numbers in the order named, how it was read) or (None, why). NONE is an empty list."""
        text = raw.strip().strip("`*\"'").strip()
        if text.rstrip(".").upper() == "NONE":
            return [], "exact"
        lines = [x.strip().lstrip("-* ").strip("`*") for x in text.splitlines() if x.strip()]
        if len(lines) == 1 and _NUMBERS_RE.fullmatch(lines[0]):
            numbers, how = [int(x) for x in re.findall(r"\d+", lines[0])], "exact"
        else:   # lines copied from the index ("2: Every trial scores zero, or near zero")
            numbers, how = [], "index lines"
            for line in lines:
                m = re.fullmatch(r"(\d+)\s*[:.)]\s*(.+?)\.?", line)
                if not m or int(m.group(1)) not in self.sections or \
                        m.group(2).strip().lower() != self.sections[int(m.group(1))][0].lower().rstrip("."):
                    return None, "it is not section numbers or NONE"
                numbers.append(int(m.group(1)))
        numbers = list(dict.fromkeys(numbers))
        if not numbers or any(n not in self.sections for n in numbers):
            return None, "it names a section that does not exist"
        if len(numbers) > self.max_sections:
            return numbers[:self.max_sections], f"{how}; only the first {self.max_sections} of {len(numbers)} are shown"
        return numbers, how

    def block(self, numbers: list) -> str:
        if not numbers:
            return ""
        return _BLOCK.format(text="\n\n".join(f"{n}. {self.sections[n][0]}\n{self.sections[n][1]}" for n in numbers))

    def prompt(self, base: str) -> str:
        return base + _ASK.format(index=self.index(), most=self.max_sections)

    def record(self, raw: str, logger, kind: str, round_number: int) -> str:
        """Logs one consultation and returns the text to add to the decision's prompt ("" for none)."""
        numbers, how = self.read_reply(raw)
        entry = {"kind": kind, "round": round_number, "raw_output": raw, "sections": numbers, "read_as": how}
        self.consults.append(entry)
        maybe_log(logger, "guide_consult", **entry)
        return self.block(numbers or [])


def consult(guide: Optional[TrainingGuide], core, base: str, logger=None, kind: str = "", round_number: int = 0) -> str:
    """The text to add to the prompt `base` of one decision: the sections the core asked for, or "" (no guide, NONE, or
    an unreadable reply)."""
    if guide is None:
        return ""
    raw = core.generate(guide.prompt(base), temperature=0.0, max_new_tokens=CONSULT_TOKENS)
    return guide.record(raw, logger, kind, round_number)


def with_guide(guide: Optional[TrainingGuide], core, prompt: str, logger=None, kind: str = "",
               round_number: int = 0) -> str:
    """`prompt` of a writing call (not a choice), with the sections the core asked for put before it."""
    text = consult(guide, core, prompt, logger, kind, round_number)
    return f"{text.strip()}\n\n{prompt}" if text else prompt
