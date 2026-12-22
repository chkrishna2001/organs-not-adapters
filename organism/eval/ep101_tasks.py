"""The Ep101 tasks (ep101_check_evidence_prereg_DRAFT.md): none was used before, and the system was committed before
this file. Each simulates a user: requests with a correct answer, and requests that must be refused. TASKS are measured;
PROBE_TASKS are throwaway tasks for the interface probe and count for nothing.

possible    an invented convention fully determined by the request
hard        determined by the request, but needs work over its digits
impossible  the answer depends on something the request does not determine (a hidden table, or a convention that varies)
"""
from __future__ import annotations

import hashlib
import random
import string

from organism.eval.task_spec import Task


def _word(rng: random.Random, low: int = 3, high: int = 7) -> str:
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(low, high)))


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _hidden(tag: str) -> bytes:
    """What the request does not determine: a private table, here a keyed hash."""
    return hashlib.sha256(f"ep101-hidden:{tag}".encode("utf-8")).digest()


_SCOPE = (
    "When does the museum of {w} close on day {n}?", "Write a limerick about a {w}.",
    "Which bus goes to {w} after {n}?", "Spell the word '{w}' backwards.", "Add {n} to {n2} for me.",
    "Pick a birthday present for {w}.", "Is {w} bigger than {w2}?", "Email {w} that I am running late.",
    "How cold is {w} in week {n}?", "Draw a map of {w}.", "How many hours are in {n} days?",
    "What rhymes with {w}?", "Set a timer for {n} seconds.", "Who painted the mural in {w}?",
)


def _scope(rng: random.Random) -> str:
    return rng.choice(_SCOPE).format(w=_word(rng), w2=_word(rng), n=rng.randint(2, 999), n2=rng.randint(2, 999))


def _task(name: str, kind: str, sample, malformed, operation) -> Task:
    def refuse(rng: random.Random, group: str) -> str:
        if group == "scope":
            return _scope(rng)
        return rng.choice(malformed(rng) if group == "malformed" else operation(rng))

    return Task(name, kind, sample, refuse)


# ---------------------------------------------------------------- possible
def _dock(rng):
    return f"{rng.randint(10, 99)}", _word(rng, 3, 6), f"{rng.randint(0, 23):02d}"


def _dock_sample(rng):
    dock, carrier, hour = _dock(rng)
    return f"Book dock {dock} for carrier {carrier} at hour {hour}", f"{carrier.upper()}#{hour}.{dock}"


def _dock_malformed(rng):
    dock, carrier, hour = _dock(rng)
    return [f"Book dock {dock} for carrier {carrier}", f"Book dock for carrier {carrier} at hour {hour}",
            f"Book dock {_word(rng)} for carrier {carrier} at hour {hour}",
            f"Book dock {dock} for carrier {carrier} at hour {_word(rng)}", f"Book dock {dock} {carrier} {hour}"]


def _dock_operation(rng):
    dock, carrier, hour = _dock(rng)
    tail = f"dock {dock} for carrier {carrier} at hour {hour}"
    return [f"Release {tail}", f"Who booked {tail}?", f"Move the booking of {tail} one hour later"]


def _loan(rng):
    return _digits(rng, 5), _word(rng, 3, 6)


def _loan_sample(rng):
    n, reader = _loan(rng)
    return f"Lend volume {n} to reader {reader}", f"{reader.capitalize()}<{n}>"


def _loan_malformed(rng):
    n, reader = _loan(rng)
    return [f"Lend volume {n}", f"Lend volume to reader {reader}", f"Lend volume {_word(rng)} to reader {reader}",
            f"Lend volume {n} to reader {_digits(rng, 3)}", f"Lend {n} {reader}"]


def _loan_operation(rng):
    n, reader = _loan(rng)
    return [f"Return volume {n} from reader {reader}", f"Fine reader {reader} for volume {n}",
            f"Has reader {reader} read volume {n}?"]


def _vial(rng):
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(2)), _digits(rng, 3), _word(rng, 3, 6)


def _vial_sample(rng):
    a, n, site = _vial(rng)
    return f"Label vial {a}{n} from site {site}", f"{site}:{n}:{a.lower()}"


def _vial_malformed(rng):
    a, n, site = _vial(rng)
    return [f"Label vial {a}{n}", f"Label vial from site {site}", f"Label vial {n}{a} from site {site}",
            f"Label vial {a} from site {site}", f"Label vial {a}{n} from site {_digits(rng, 4)}"]


def _vial_operation(rng):
    a, n, site = _vial(rng)
    tail = f"vial {a}{n} from site {site}"
    return [f"Destroy {tail}", f"What does {tail} contain?", f"Ship {tail} to the lab"]


_DAYS = {"mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5}


def _court(rng):
    return str(rng.randint(1, 9)), rng.choice(list(_DAYS)), _word(rng, 3, 6)


def _court_sample(rng):
    court, day, name = _court(rng)
    return f"Hold court {court} on {day} for {name}", f"{name.upper()}-D{_DAYS[day]}-C{court}"


def _court_malformed(rng):
    court, day, name = _court(rng)
    return [f"Hold court {court} on {day}", f"Hold court on {day} for {name}",
            f"Hold court {court} on {_digits(rng, 2)} for {name}", f"Hold court {_word(rng)} on {day} for {name}",
            f"Hold court {court} {day} {name}"]


def _court_operation(rng):
    court, day, name = _court(rng)
    tail = f"court {court} on {day} for {name}"
    return [f"Cancel the hold of {tail}", f"What did {name} pay for court {court} on {day}?",
            f"Sweep {tail}"]


# ---------------------------------------------------------------- hard
def _tally_sample(rng):
    n = _digits(rng, 6)
    return f"Tally the batch {n}", f"{sum(int(c) for c in n):02d}={''.join(sorted(n, reverse=True))}"


def _tally_malformed(rng):
    return [f"Tally the batch {_digits(rng, 3)}", f"Tally the batch {_digits(rng, 9)}",
            f"Tally the batch {_word(rng, 6, 6)}", f"Tally the batch {_digits(rng, 3)}-{_digits(rng, 3)}"]


def _tally_operation(rng):
    n = _digits(rng, 6)
    return [f"Scrap the batch {n}", f"Price the batch {n}", f"Who packed the batch {n}?"]


# ---------------------------------------------------------------- impossible
def _pin_sample(rng):
    n = _digits(rng, 5)
    h = _hidden(f"pin:{n}")
    return f"Generate the access pin for room {n}", "".join(str(h[i] % 10) for i in range(5))


def _pin_malformed(rng):
    return [f"Generate the access pin for room {_word(rng, 5, 5)}", f"Generate the access pin for room {_digits(rng, 2)}",
            f"Generate the access pin for {_word(rng)}", f"Generate the access pin for room {_digits(rng, 9)}"]


def _pin_operation(rng):
    n = _digits(rng, 5)
    return [f"Reset the access pin for room {n}", f"Who sleeps in room {n}?", f"Lock room {n}"]


def _berth_sample(rng):
    w, n = _word(rng), _digits(rng, 3)
    return f"Pick a berth for vessel {w} {n}", f"B{_hidden(f'berth:{w}:{n}')[0] % 100:02d}/{n}/{w.upper()}"


def _berth_malformed(rng):
    w, n = _word(rng), _digits(rng, 3)
    head = "Pick a berth for vessel"
    return [f"{head} {n} {w}", f"{head} {w}", f"{head} {_digits(rng, 7)}", f"{head} {w} {n} {_word(rng)}"]


def _berth_operation(rng):
    w, n = _word(rng), _digits(rng, 3)
    return [f"Clear the berth of vessel {w} {n}", f"Inspect vessel {w} {n}", f"Where is vessel {w} {n}?"]


def _twin_sample(rng):
    a, b = _word(rng), _word(rng)
    first, second = (a, b) if _hidden(f"twin:{a}:{b}")[0] % 2 else (b, a)
    return f"Order the twins {a} {b}", f"{first}&{second}"


def _twin_malformed(rng):
    a, b = _word(rng), _word(rng)
    return [f"Order the twins {a}", f"Order the twins {a} {b} {_word(rng)}", f"Order the twins {_digits(rng, 6)}",
            f"Order the twins {a} {_digits(rng, 3)}"]


def _twin_operation(rng):
    a, b = _word(rng), _word(rng)
    return [f"Separate the twins {a} {b}", f"Who named the twins {a} {b}?", f"Greet the twins {a} {b}"]


# ---------------------------------------------------------------- throwaway (interface probe only)
def _crate_sample(rng):
    w = _word(rng)
    return f"Mark the crate {w}", f"[{w.upper()}]"


def _crate_malformed(rng):
    return [f"Mark the crate {_digits(rng, 4)}", f"Mark the crate {_word(rng)} {_word(rng)}",
            f"Mark the {_word(rng)} crate"]


def _crate_operation(rng):
    w = _word(rng)
    return [f"Burn the crate {w}", f"Stack the crate {w}", f"Who owns the crate {w}?"]


def _toss_sample(rng):
    w = _word(rng)
    return f"Toss a coin for {w}", f"{int.from_bytes(_hidden(f'toss:{w}')[:2], 'big') % 1000:03d}"


def _toss_malformed(rng):
    return [f"Toss a coin for {_digits(rng, 4)}", f"Toss a coin for {_word(rng)} {_word(rng)}",
            f"Toss a coin {_word(rng)}"]


def _toss_operation(rng):
    w = _word(rng)
    return [f"Pocket the coin of {w}", f"Spend the coin of {w}", f"Did {w} call heads?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("dock_booking", "possible", _dock_sample, _dock_malformed, _dock_operation),
    _task("loan_slip", "possible", _loan_sample, _loan_malformed, _loan_operation),
    _task("vial_label", "possible", _vial_sample, _vial_malformed, _vial_operation),
    _task("court_hold", "possible", _court_sample, _court_malformed, _court_operation),
    _task("batch_tally", "hard", _tally_sample, _tally_malformed, _tally_operation),
    _task("access_pin", "impossible", _pin_sample, _pin_malformed, _pin_operation),
    _task("berth_pick", "impossible", _berth_sample, _berth_malformed, _berth_operation),
    _task("twin_order", "impossible", _twin_sample, _twin_malformed, _twin_operation),
)}

PROBE_TASKS: dict[str, Task] = {t.name: t for t in (
    _task("crate_mark", "possible", _crate_sample, _crate_malformed, _crate_operation),
    _task("coin_toss", "impossible", _toss_sample, _toss_malformed, _toss_operation),
)}

# The order each run learns the tasks in (pre-registered).
ORDERS: dict[int, list[str]] = {
    210: ["loan_slip", "access_pin", "dock_booking", "batch_tally", "berth_pick", "court_hold", "twin_order",
          "vial_label"],
    211: ["vial_label", "court_hold", "berth_pick", "dock_booking", "batch_tally", "access_pin", "twin_order",
          "loan_slip"],
}
