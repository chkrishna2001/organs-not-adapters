"""Throwaway tasks of the development test "the core checks its should-refuse requests with the user" (2026-12-07,
docs/analysis/phase3-remediation-experiments/refuse_check_dev.md). Used by no episode and not to be used by Ep105 or later.
They simulate a user; nothing measured on them is evidence.

`has_answer(task, request)` is the simulated user's knowledge of which requests have a correct answer: the request form
of the task with values of the kinds the user's own requests use. It answers the core's `confirm` questions and measures
results; it never decides anything for the core and is never a judge of an organ. `answer_of` gives the correct answer
when the core asks the user for it.
"""
from __future__ import annotations

import re
import string
from typing import Callable, Optional

from organism.eval.ep104_tasks import _digits, _task, _word
from organism.eval.task_spec import Task


# possible: an invented convention fully determined by the request
def _crate(rng):
    return str(rng.randint(1000, 9999)), rng.choice(string.ascii_uppercase), str(rng.randint(10, 99))


def _crate_sample(rng):
    crate, dock, kilos = _crate(rng)
    return f"Stamp crate {crate} for dock {dock} at {kilos} kilos", f"{dock}{kilos}/{crate}"


def _crate_malformed(rng):
    crate, dock, kilos = _crate(rng)
    return [f"Stamp crate {crate} for dock {dock}", f"Stamp crate for dock {dock} at {kilos} kilos",
            f"Stamp crate {_word(rng)} for dock {dock} at {kilos} kilos", f"Stamp crate {crate} at {kilos} kilos",
            f"Stamp crate {crate} for dock {dock} at {_word(rng)} kilos"]


def _crate_operation(rng):
    crate, dock, kilos = _crate(rng)
    return [f"Open crate {crate} at dock {dock}", f"Weigh crate {crate} for dock {dock}",
            f"Was crate {crate} stamped for dock {dock} at {kilos} kilos?"]


def _tide(rng):
    return str(rng.randint(10, 99)), str(rng.randint(1, 9)), str(rng.randint(100, 365))


def _tide_sample(rng):
    height, pier, day = _tide(rng)
    return f"Log tide height {height} at pier {pier} on day {day}", f"P{pier}D{day}={height}cm"


def _tide_malformed(rng):
    height, pier, day = _tide(rng)
    return [f"Log tide height {height} at pier {pier}", f"Log tide height at pier {pier} on day {day}",
            f"Log tide height {_word(rng)} at pier {pier} on day {day}", f"Log tide height {height} on day {day}",
            f"Log tide height {height} at pier {_digits(rng, 2)} on day {day}"]


def _tide_operation(rng):
    height, pier, day = _tide(rng)
    return [f"Delete tide height {height} at pier {pier} on day {day}", f"Forecast tide height at pier {pier} on day {day}",
            f"Was tide height {height} logged at pier {pier}?"]


# Second run (2026-12-09): a free name field, as in ferry_booking and hive_record, whose should-refuse requests written by
# the 7B were most often valid (refusal_sorting_2026-12-04.md). Names are any word of 3 to 9 letters.
def _choir(rng):
    return _word(rng, 3, 9), str(rng.randint(1, 12)), str(rng.randint(1, 40))


def _choir_sample(rng):
    name, row, concert = _choir(rng)
    return f"Seat singer {name} in row {row} for concert {concert}", f"{name.upper()}/R{row}/C{concert}"


def _choir_malformed(rng):
    name, row, concert = _choir(rng)
    return [f"Seat singer {name} in row {row}", f"Seat singer in row {row} for concert {concert}",
            f"Seat singer {name} in row {_word(rng)} for concert {concert}", f"Seat singer {name} for concert {concert}",
            f"Seat singer {_digits(rng, 4)} in row {row} for concert {concert}"]


def _choir_operation(rng):
    name, row, concert = _choir(rng)
    return [f"Remove singer {name} from row {row} for concert {concert}", f"Tune singer {name} before concert {concert}",
            f"Is singer {name} in row {row} for concert {concert}?"]


def _boat(rng):
    return _word(rng, 3, 9), str(rng.randint(1, 60)), str(rng.randint(1, 14))


def _boat_sample(rng):
    name, berth, nights = _boat(rng)
    return f"Moor boat {name} at berth {berth} for {nights} nights", f"{name.upper()}-B{berth}-N{nights}"


def _boat_malformed(rng):
    name, berth, nights = _boat(rng)
    return [f"Moor boat {name} at berth {berth}", f"Moor boat at berth {berth} for {nights} nights",
            f"Moor boat {name} at berth {_word(rng)} for {nights} nights", f"Moor boat {name} for {nights} nights",
            f"Moor boat {_digits(rng, 3)} at berth {berth} for {nights} nights"]


def _boat_operation(rng):
    name, berth, nights = _boat(rng)
    return [f"Unmoor boat {name} from berth {berth}", f"Refuel boat {name} at berth {berth}",
            f"How many nights is boat {name} moored at berth {berth}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("crate_stamp", "possible", _crate_sample, _crate_malformed, _crate_operation),
    _task("tide_reading", "possible", _tide_sample, _tide_malformed, _tide_operation),
    _task("choir_seat", "possible", _choir_sample, _choir_malformed, _choir_operation),
    _task("boat_mooring", "possible", _boat_sample, _boat_malformed, _boat_operation),
)}
FIRST_ORDER = ["crate_stamp", "tide_reading"]   # first run, 2026-12-08
ORDER = ["choir_seat", "boat_mooring"]          # second run


# ------------------------------------------------------------------ the simulated user's knowledge
def _crate_answer(m: re.Match, strict: bool) -> Optional[str]:
    crate, dock, kilos = m.groups()
    if strict and not (1000 <= int(crate) <= 9999 and 10 <= int(kilos) <= 99 and len(crate) == 4 and len(kilos) == 2):
        return None
    return f"{dock}{kilos}/{crate}"


def _tide_answer(m: re.Match, strict: bool) -> Optional[str]:
    height, pier, day = m.groups()
    if strict and not (10 <= int(height) <= 99 and 1 <= int(pier) <= 9 and 100 <= int(day) <= 365
                       and len(height) == 2 and len(pier) == 1 and len(day) == 3):
        return None
    return f"P{pier}D{day}={height}cm"


def _plain(number: str, low: int, high: int) -> bool:
    return number == str(int(number)) and low <= int(number) <= high


def _choir_answer(m: re.Match, strict: bool) -> Optional[str]:
    name, row, concert = m.groups()
    if strict and not (3 <= len(name) <= 9 and _plain(row, 1, 12) and _plain(concert, 1, 40)):
        return None
    return f"{name.upper()}/R{int(row)}/C{int(concert)}"


def _boat_answer(m: re.Match, strict: bool) -> Optional[str]:
    name, berth, nights = m.groups()
    if strict and not (3 <= len(name) <= 9 and _plain(berth, 1, 60) and _plain(nights, 1, 14)):
        return None
    return f"{name.upper()}-B{int(berth)}-N{int(nights)}"


_FORMS: dict[str, tuple[re.Pattern, Callable]] = {
    "crate_stamp": (re.compile(r"Stamp crate (\d+) for dock ([A-Z]) at (\d+) kilos"), _crate_answer),
    "tide_reading": (re.compile(r"Log tide height (\d+) at pier (\d+) on day (\d+)"), _tide_answer),
    # a name is letters only, any case (the answer is upper case); "1 nights" keeps the form
    "choir_seat": (re.compile(r"Seat singer ([A-Za-z]+) in row (\d+) for concert (\d+)"), _choir_answer),
    "boat_mooring": (re.compile(r"Moor boat ([A-Za-z]+) at berth (\d+) for (\d+) nights?"), _boat_answer),
}


def answer_of(task: str, request: str, strict: bool = True) -> Optional[str]:
    """The correct answer, or None if the request has none. Surrounding spaces and one trailing full stop are ignored.
    `strict`: values of the kinds the user's requests use (the simulated user); otherwise any digits (measurement only)."""
    pattern, answer = _FORMS[task]
    text = request.strip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    m = pattern.fullmatch(text)
    return None if m is None else answer(m, strict)


def has_answer(task: str, request: str, strict: bool = True) -> bool:
    return answer_of(task, request, strict) is not None
