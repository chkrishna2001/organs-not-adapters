"""General knowledge shown at the decision point (Ep115; the user, 2026-12-15: "add better instructions or proper guide for
core"). In Ep107 a guide existed as a lookup and the core never read it at recipe proposals or settings rows, so here the
text is simply part of the prompt of the decisions it concerns.

It states how things work, as facts and as what past runs of this system observed. It never says what to choose, and it is
not changed until the core picks a wanted answer. Off unless `ACTIVE` is set (a run's configure() sets it).
"""
from __future__ import annotations

import re
from pathlib import Path

ACTIVE = False
GUIDE_ACTIVE = False        # the core guide (organism/guide/core_guide.md) and the measured facts replace the two blocks below

LABELLING = """\
General knowledge about labelling (how it works; the choice is yours):
- A labelling program that reproduces the worked examples it was written from can still be wrong on other inputs. The only
  way to know is to test it on inputs it was not written from, against answers the user gave.
- An answer the user gave can be used in two ways: as a worked example (the labelling then learns from it, so agreeing with
  it says nothing about other inputs), or kept back (the labelling never sees it, so agreeing with it is a real test).
  Keeping some answers back for the test leaves fewer worked examples.
- Quiet format traps change a label without making it look wrong: a leading zero dropped from a number, case or spacing
  changed, a rounded value, a date written another way, a list value that appears in other inputs but in none of the
  worked examples.
- A labelling that gives most inputs the same label (for example `unknown`) can look safe. An organ trained on it learns
  that label and nothing else; the count of each label is worth reading.
- Reading each request yourself is slower (the observed time and calls of each labelling pass are in the lines above) but
  is not limited to the patterns of the few worked examples; a program is fast and consistent but only as right as its rules.
- Labels that agree with other answers of the same labeller are not proof: a systematic mistake agrees with itself.
"""

DATA = """\
General knowledge about training data (how it works; the choice is yours):
- A small organ trained from scratch generally needs thousands of examples to answer exactly. In this system's earlier
  runs a pool of 2,000 examples registered in 4 of 4 trainings of one task; pools of 500 or fewer mostly did not.
- Data and organ size are separate causes. An organ too small cannot fit even its own training examples; an organ with too
  little data fits its training examples and fails on new inputs.
- Changing data volume, organ size and training settings together leaves the cause unreadable; trying a bigger pool
  before changing other things tells which cause it was.
- The score against data volume tool trains one tried recipe on parts of the current examples, so the slope shows whether
  more examples still help. It says nothing about sizes it did not try.
- More labelled examples cost time and model calls; the observed cost of each labelling pass is in the lines above.
"""

_BY_KIND = {
    "label_review": ("labelling",),
    "user_check": ("labelling",),
    "holdout_amount": ("labelling",),
    "data_amount": ("data",),
    "remediation": ("data", "labelling"),
    "loop_action": ("data", "labelling"),
    "loop_propose": ("data",),
}
_TEXT = {"labelling": LABELLING, "data": DATA}


# Which sections of the core guide are shown at which decision (a harness choice, listed in the pre-registration).
GUIDE_PATH = Path(__file__).resolve().parents[1] / "guide" / "core_guide.md"
GUIDE_BY_KIND = {
    "cases": (1, 2, 3), "case_ask": (1, 2, 7), "case_check": (1, 2, 7), "refusal_check": (3,),
    "write_inputs": (4,), "label_review": (2, 5, 7), "user_check": (2, 5, 7), "holdout_amount": (2, 5),
    "data_amount": (4, 6, 7), "remediation": (4, 5, 6, 7), "loop_action": (4, 5, 6, 7), "loop_propose": (6,),
}
_HEADING = re.compile(r"^## (\d+)\. (.+)$")
_guide_cache: dict = {}


def guide_sections(path: Path = GUIDE_PATH) -> dict:
    """{section number: (title, text)} of the core guide; the steps keep their numbers."""
    key = str(path)
    if key not in _guide_cache:
        sections, number, title, body = {}, None, "", []
        for line in Path(path).read_text(encoding="utf-8").splitlines() + ["## 0. end"]:
            m = _HEADING.match(line)
            if m:
                if number:
                    sections[number] = (title, "\n".join(body).strip())
                number, title, body = int(m.group(1)), m.group(2).strip(), []
            elif number is not None:
                body.append(line)
        _guide_cache[key] = sections
    return _guide_cache[key]


def guide_block(kind: str) -> str:
    numbers = GUIDE_BY_KIND.get(kind, ())
    secs = guide_sections()
    if not numbers:
        return ""
    return ("\nFrom the guide to building an organ from a user's examples (steps, not choices; the decision is yours):\n"
            + "\n\n".join(f"{n}. {secs[n][0]}\n{secs[n][1]}" for n in numbers if n in secs) + "\n")


def activate_guide(on: bool = True) -> None:
    """The core guide and its facts at the decisions, in place of the two blocks of general knowledge."""
    global GUIDE_ACTIVE
    from organism.loop import facts
    GUIDE_ACTIVE = facts.ACTIVE = on


def block(kind: str) -> str:
    """The knowledge of a decision kind ("" when off or when the kind has none), to add after its evidence."""
    if GUIDE_ACTIVE:
        from organism.loop import facts
        return guide_block(kind) + facts.block(kind)
    if not ACTIVE:
        return ""
    names = _BY_KIND.get(kind, ())
    return "\n" + "\n".join(_TEXT[n] for n in names) if names else ""


def put(prompt: str, kind: str) -> str:
    """`prompt` with the knowledge of `kind` before its last "Output" line (the answer form stays last)."""
    text = block(kind)
    if not text:
        return prompt
    at = prompt.rfind("\nOutput")
    return prompt + text if at < 0 else prompt[:at] + text + prompt[at:]
