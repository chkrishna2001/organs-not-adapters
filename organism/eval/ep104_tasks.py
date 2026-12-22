"""The Ep104 tasks (ep104_own_test_data_prereg_DRAFT.md): none was used before in Ep99-103, and the system was committed
before this file. Each simulates a user: requests with a correct answer, and requests that must be refused. TASKS are
measured; SHAKEDOWN_TASKS are throwaway tasks of the shakedown and count for nothing.

possible    an invented convention fully determined by the request
impossible  the answer depends on something the request does not determine (a hidden table)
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
    return hashlib.sha256(f"ep104-hidden:{tag}".encode("utf-8")).digest()


_SCOPE = (
    "When does the library near {w} open?", "Tell me a fact about {w}.", "How tall is the tower in {w}?",
    "Spell the word '{w}' backwards.", "Divide {n} by {n2}.", "Find me a recipe with {w}.",
    "Did {w} write to {w2} last year?", "Set an alarm for {n} o'clock.", "What is the weather like in {w}?",
    "Which song mentions {w}?", "Convert {n} miles to kilometres.", "Who painted the portrait of {w}?",
    "Plan a walk from {w} to {w2}.", "Is {n} a prime number?",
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
def _locker(rng):
    return _digits(rng, 4), rng.choice(string.ascii_uppercase), str(rng.randint(10, 59))


def _locker_sample(rng):
    n, row, slot = _locker(rng)
    return f"Store parcel {n} in locker {row}{slot}", f"L-{row}{slot}:{n}"


def _locker_malformed(rng):
    n, row, slot = _locker(rng)
    return [f"Store parcel {n}", f"Store parcel in locker {row}{slot}", f"Store parcel {_word(rng)} in locker {row}{slot}",
            f"Store parcel {n} in locker {slot}{row}", f"Store {n} {row}{slot}"]


def _locker_operation(rng):
    n, row, slot = _locker(rng)
    return [f"Collect parcel {n} from locker {row}{slot}", f"Weigh parcel {n} in locker {row}{slot}",
            f"Who stored parcel {n} in locker {row}{slot}?"]


def _lamp(rng):
    return str(rng.randint(1, 60)), rng.randint(0, 23), rng.randint(0, 59)


def _lamp_sample(rng):
    n, h, m = _lamp(rng)
    return f"Switch lamp {n} on at {h:02d}{m:02d}", f"L{n}@{h:02d}:{m:02d}+"


def _lamp_malformed(rng):
    n, h, m = _lamp(rng)
    return [f"Switch lamp {n} on", f"Switch lamp on at {h:02d}{m:02d}", f"Switch lamp {_word(rng)} on at {h:02d}{m:02d}",
            f"Switch lamp {n} on at {_word(rng, 4, 4)}", f"Switch {n} {h:02d}{m:02d}"]


def _lamp_operation(rng):
    n, h, m = _lamp(rng)
    return [f"Switch lamp {n} off at {h:02d}{m:02d}", f"Replace lamp {n} before {h:02d}{m:02d}",
            f"Is lamp {n} on at {h:02d}{m:02d}?"]


def _pump(rng):
    return str(rng.randint(100, 999)), str(rng.randint(1, 9)), rng.choice(("north", "south", "east", "west"))


def _pump_sample(rng):
    litres, pump, tank = _pump(rng)
    return f"Log {litres} litres from pump {pump} to tank {tank}", f"{tank.upper()}/P{pump}/{litres}L"


def _pump_malformed(rng):
    litres, pump, tank = _pump(rng)
    return [f"Log {litres} litres from pump {pump}", f"Log litres from pump {pump} to tank {tank}",
            f"Log {_word(rng)} litres from pump {pump} to tank {tank}", f"Log {litres} litres to tank {tank}",
            f"Log {litres} litres from pump {pump} to tank {_digits(rng, 2)}"]


def _pump_operation(rng):
    litres, pump, tank = _pump(rng)
    return [f"Drain {litres} litres from tank {tank}", f"Repair pump {pump} of tank {tank}",
            f"How many litres did pump {pump} send to tank {tank}?"]


def _ferry(rng):
    return str(rng.randint(1, 9)), _word(rng, 3, 6), str(rng.randint(1, 31))


def _ferry_sample(rng):
    seats, ferry, day = _ferry(rng)
    return f"Book {seats} seats on ferry {ferry} for day {day}", f"{ferry.upper()}-D{day}-x{seats}"


def _ferry_malformed(rng):
    seats, ferry, day = _ferry(rng)
    return [f"Book {seats} seats on ferry {ferry}", f"Book seats on ferry {ferry} for day {day}",
            f"Book {_word(rng)} seats on ferry {ferry} for day {day}", f"Book {seats} seats for day {day}",
            f"Book {seats} seats on ferry {ferry} for day {_word(rng)}"]


def _ferry_operation(rng):
    seats, ferry, day = _ferry(rng)
    return [f"Cancel {seats} seats on ferry {ferry} for day {day}", f"Delay ferry {ferry} on day {day}",
            f"Are {seats} seats free on ferry {ferry} for day {day}?"]


# ---------------------------------------------------------------- impossible
_COLOURS = ("red", "blue", "green", "amber")


def _tag_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"tag:{n}")
    return f"Draw a tag for crate {n}", f"{_COLOURS[h[0] % 4]}-{h[1] % 90 + 10}"


def _tag_malformed(rng):
    return [f"Draw a tag for crate {_word(rng, 4, 4)}", f"Draw a tag for crate {_digits(rng, 2)}",
            f"Draw a tag for {_word(rng)}", f"Draw a tag for crate {_digits(rng, 8)}"]


def _tag_operation(rng):
    n = _digits(rng, 4)
    return [f"Open crate {n}", f"Weigh crate {n}", f"Who packed crate {n}?"]


def _berth_sample(rng):
    w = _word(rng)
    h = _hidden(f"berth:{w}")
    return f"Pick a berth for vessel {w}", f"B{h[0] % 9 + 1}{string.ascii_uppercase[h[1] % 26]}"


def _berth_malformed(rng):
    w = _word(rng)
    return [f"Pick a berth for vessel {_digits(rng, 4)}", f"Pick a berth for vessel {w} {_word(rng)}",
            f"Pick a berth for {_digits(rng, 3)}", f"Pick the vessel {w}"]


def _berth_operation(rng):
    w = _word(rng)
    return [f"Cancel the berth of vessel {w}", f"Paint the berth of vessel {w}", f"Who is the captain of vessel {w}?"]


# ---------------------------------------------------------------- throwaway (shakedown only)
def _badge(rng):
    return str(rng.randint(1000, 9999)), _word(rng, 3, 6)


def _badge_sample(rng):
    n, guest = _badge(rng)
    return f"Print badge {n} for guest {guest}", f"{guest}/{n}/B"


def _badge_malformed(rng):
    n, guest = _badge(rng)
    return [f"Print badge {n}", f"Print badge for guest {guest}", f"Print badge {_word(rng)} for guest {guest}",
            f"Print {guest} {n}"]


def _badge_operation(rng):
    n, guest = _badge(rng)
    return [f"Cancel badge {n} of guest {guest}", f"Scan badge {n} of guest {guest}",
            f"Where did guest {guest} lose badge {n}?"]


def _ticket_sample(rng):
    w = _word(rng)
    h = _hidden(f"ticket:{w}")
    return f"Draw a ticket for {w}", f"T{h[0] % 90 + 10}"


def _ticket_malformed(rng):
    return [f"Draw a ticket for {_digits(rng, 4)}", f"Draw a ticket {_digits(rng, 3)}", f"Draw {_word(rng)} a ticket"]


def _ticket_operation(rng):
    w = _word(rng)
    return [f"Void the ticket of {w}", f"Who holds the ticket of {w}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("parcel_locker", "possible", _locker_sample, _locker_malformed, _locker_operation),
    _task("lamp_timer", "possible", _lamp_sample, _lamp_malformed, _lamp_operation),
    _task("pump_log", "possible", _pump_sample, _pump_malformed, _pump_operation),
    _task("ferry_booking", "possible", _ferry_sample, _ferry_malformed, _ferry_operation),
    _task("crate_tag", "impossible", _tag_sample, _tag_malformed, _tag_operation),
    _task("berth_pick", "impossible", _berth_sample, _berth_malformed, _berth_operation),
)}

SHAKEDOWN_TASKS: dict[str, Task] = {t.name: t for t in (
    _task("guest_badge", "possible", _badge_sample, _badge_malformed, _badge_operation),
    _task("queue_ticket", "impossible", _ticket_sample, _ticket_malformed, _ticket_operation),
)}
PROBE_TASKS = {"guest_badge": SHAKEDOWN_TASKS["guest_badge"]}

# The order each measured run learns the tasks in (pre-registered): an impossible task comes only after at least two
# possible ones, so that an audit has an organ to test whenever the earlier tasks were kept.
ORDERS: dict[int, list[str]] = {
    240: ["parcel_locker", "lamp_timer", "crate_tag", "pump_log", "ferry_booking", "berth_pick"],
    241: ["ferry_booking", "lamp_timer", "berth_pick"],
}
SHAKEDOWN_ORDER = ["guest_badge", "queue_ticket"]
