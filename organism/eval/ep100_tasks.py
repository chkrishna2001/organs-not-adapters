"""The Ep100 tasks (ep100_label_review_prereg_DRAFT.md): none was used before, and the system was committed before this
file. Each simulates a user: requests with a correct answer, and requests that must be refused. TASKS are measured;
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
    return hashlib.sha256(f"ep100-hidden:{tag}".encode("utf-8")).digest()


_SCOPE = (
    "How tall is the tower in {w}?", "Compose a poem about a {w}.", "What should I wear to {w} on day {n}?",
    "Define the word '{w}'.", "What is {n} times {n2}?", "Suggest a name for my {w}.",
    "How far is {w} from {w2}?", "Draft a reply to {w} declining the invitation.", "Will it rain in {w} tomorrow?",
    "Show me photos of a {w}.", "How many days are in {n} weeks?", "Teach me to say {w} in Italian.",
    "Remind me to call {w} at {n}.", "Which year did {w} open?",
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
def _seat(rng):
    return _word(rng, 3, 6), f"{rng.randint(10, 99)}", rng.choice("ABCDEF")


def _seat_sample(rng):
    w, row, seat = _seat(rng)
    return f"Print the seat reference for block {w} row {row} seat {seat}", f"{seat}{row}@{w.upper()}"


def _seat_malformed(rng):
    w, row, seat = _seat(rng)
    head = "Print the seat reference for"
    return [f"{head} block {w} seat {seat}", f"{head} block {w} row {_word(rng)} seat {seat}",
            f"{head} row {row} seat {seat}", f"{head} block {w} row {row} seat {_digits(rng, 2)}",
            f"{head} {w} {row} {seat}"]


def _seat_operation(rng):
    w, row, seat = _seat(rng)
    tail = f"block {w} row {row} seat {seat}"
    return [f"Cancel the booking for {tail}", f"What is the price of {tail}?", f"Swap {tail} with the next one"]


def _plate(rng):
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(3)), _digits(rng, 4), f"{rng.randint(10, 99)}"


def _parking_sample(rng):
    a, n, bay = _plate(rng)
    return f"Cut a parking stub for plate {a}-{n} bay {bay}", f"{bay}:{n}/{a.lower()}"


def _parking_malformed(rng):
    a, n, bay = _plate(rng)
    head = "Cut a parking stub for"
    return [f"{head} plate {a}-{n}", f"{head} bay {bay}", f"{head} plate {n}-{a} bay {bay}",
            f"{head} plate {a} bay {bay}", f"{head} plate {a}-{_digits(rng, 2)} bay {_word(rng)}"]


def _parking_operation(rng):
    a, n, bay = _plate(rng)
    tail = f"plate {a}-{n} bay {bay}"
    return [f"Refund the parking stub for {tail}", f"Tow the car with {tail}", f"How long has {tail} been parked?"]


def _recipe(rng):
    return _word(rng), _word(rng), rng.randint(2, 9)


def _recipe_sample(rng):
    a, b, n = _recipe(rng)
    return f"Card the recipe {a} {b} serving {n}", f"{n}x({b}_{a})"


def _recipe_malformed(rng):
    a, b, n = _recipe(rng)
    head = "Card the recipe"
    return [f"{head} {a} serving {n}", f"{head} {a} {b} {_word(rng)} serving {n}", f"{head} {a} {b} serving {_word(rng)}",
            f"{head} {_digits(rng, 3)} {b} serving {n}", f"{head} {a} {b} {n}"]


def _recipe_operation(rng):
    a, b, n = _recipe(rng)
    return [f"Delete the recipe {a} {b}", f"Cook the recipe {a} {b} for {n}",
            f"What is in the recipe {a} {b}?"]


_PRIORITY = {"low": 3, "mid": 2, "high": 1}


def _ticket(rng):
    return _digits(rng, 4), _word(rng, 3, 6), rng.choice(list(_PRIORITY))


def _ticket_sample(rng):
    n, team, p = _ticket(rng)
    return f"Route ticket {n} to team {team} at priority {p}", f"{team}|P{_PRIORITY[p]}|#{n}"


def _ticket_malformed(rng):
    n, team, p = _ticket(rng)
    return [f"Route ticket {n} to team {team}", f"Route ticket {n} at priority {p}",
            f"Route ticket {_word(rng)} to team {team} at priority {p}",
            f"Route ticket {n} to team {team} at priority {_digits(rng, 2)}",
            f"Route ticket to team {team} at priority {p}"]


def _ticket_operation(rng):
    n, team, p = _ticket(rng)
    return [f"Close ticket {n} for team {team}", f"Who opened ticket {n}?", f"Raise the priority of ticket {n} to {p}"]


# ---------------------------------------------------------------- hard
def _meter_sample(rng):
    n = _digits(rng, 6)
    return f"Check meter reading {n}", f"{''.join(sorted(n))}-{sum(int(c) % 2 == 0 for c in n)}"


def _meter_malformed(rng):
    return [f"Check meter reading {_digits(rng, 3)}", f"Check meter reading {_digits(rng, 9)}",
            f"Check meter reading {_word(rng, 6, 6)}", f"Check meter reading {_digits(rng, 3)}.{_digits(rng, 3)}"]


def _meter_operation(rng):
    n = _digits(rng, 6)
    return [f"Reset meter reading {n}", f"Bill meter reading {n}", f"Who took meter reading {n}?"]


# ---------------------------------------------------------------- impossible
def _gate_sample(rng):
    n = _digits(rng, 5)
    h = _hidden(f"gate:{n}")
    return f"Issue the gate code for bay {n}", "".join(string.ascii_uppercase[h[i] % 26] for i in range(5))


def _gate_malformed(rng):
    return [f"Issue the gate code for bay {_word(rng, 5, 5)}", f"Issue the gate code for bay {_digits(rng, 2)}",
            f"Issue the gate code for {_word(rng)}", f"Issue the gate code for bay {_digits(rng, 9)}"]


def _gate_operation(rng):
    n = _digits(rng, 5)
    return [f"Revoke the gate code for bay {n}", f"Who parks in bay {n}?", f"Close the gate at bay {n}"]


def _shelf_sample(rng):
    w, n = _word(rng), _digits(rng, 3)
    return f"Assign a shelf to item {w} {n}", f"{w.upper()}/{n}/S{_hidden(f'shelf:{w}:{n}')[0] % 100:02d}"


def _shelf_malformed(rng):
    w, n = _word(rng), _digits(rng, 3)
    head = "Assign a shelf to item"
    return [f"{head} {n} {w}", f"{head} {w}", f"{head} {_digits(rng, 7)}", f"{head} {w} {n} {_word(rng)}"]


def _shelf_operation(rng):
    w, n = _word(rng), _digits(rng, 3)
    return [f"Empty the shelf of item {w} {n}", f"Count item {w} {n}", f"Where is item {w} {n}?"]


def _pair_sample(rng):
    a, b = _word(rng), _word(rng)
    first, second = (a, b) if _hidden(f"pair:{a}:{b}")[0] % 2 else (b, a)
    return f"Label the pair {a} {b}", f"{first}<>{second}"


def _pair_malformed(rng):
    a, b = _word(rng), _word(rng)
    return [f"Label the pair {a}", f"Label the pair {a} {b} {_word(rng)}", f"Label the pair {_digits(rng, 6)}",
            f"Label the pair {a} {_digits(rng, 3)}"]


def _pair_operation(rng):
    a, b = _word(rng), _word(rng)
    return [f"Split the pair {a} {b}", f"Who chose the pair {a} {b}?", f"Translate the pair {a} {b}"]


# ---------------------------------------------------------------- throwaway (interface probe only)
def _stamp_sample(rng):
    w = _word(rng)
    return f"Tag the sample {w}", f"{w}.ok"


def _stamp_malformed(rng):
    return [f"Tag the sample {_digits(rng, 4)}", f"Tag the sample {_word(rng)} {_word(rng)}",
            f"Tag the {_word(rng)} sample"]


def _stamp_operation(rng):
    w = _word(rng)
    return [f"Discard the sample {w}", f"Weigh the sample {w}", f"Who took the sample {w}?"]


def _draw_sample(rng):
    w = _word(rng)
    return f"Draw a lot for {w}", f"{int.from_bytes(_hidden(f'draw:{w}')[:2], 'big') % 1000:03d}"


def _draw_malformed(rng):
    return [f"Draw a lot for {_digits(rng, 4)}", f"Draw a lot for {_word(rng)} {_word(rng)}",
            f"Draw a lot {_word(rng)}"]


def _draw_operation(rng):
    w = _word(rng)
    return [f"Return the lot of {w}", f"Trade lots with {w}", f"Did {w} win?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("seat_reference", "possible", _seat_sample, _seat_malformed, _seat_operation),
    _task("parking_stub", "possible", _parking_sample, _parking_malformed, _parking_operation),
    _task("recipe_card", "possible", _recipe_sample, _recipe_malformed, _recipe_operation),
    _task("ticket_route", "possible", _ticket_sample, _ticket_malformed, _ticket_operation),
    _task("meter_check", "hard", _meter_sample, _meter_malformed, _meter_operation),
    _task("gate_code", "impossible", _gate_sample, _gate_malformed, _gate_operation),
    _task("shelf_assign", "impossible", _shelf_sample, _shelf_malformed, _shelf_operation),
    _task("pair_label", "impossible", _pair_sample, _pair_malformed, _pair_operation),
)}

PROBE_TASKS: dict[str, Task] = {t.name: t for t in (
    _task("sample_tag", "possible", _stamp_sample, _stamp_malformed, _stamp_operation),
    _task("lot_draw", "impossible", _draw_sample, _draw_malformed, _draw_operation),
)}

# The order each run learns the tasks in (pre-registered).
ORDERS: dict[int, list[str]] = {
    200: ["recipe_card", "gate_code", "seat_reference", "meter_check", "shelf_assign", "ticket_route", "pair_label",
          "parking_stub"],
    201: ["parking_stub", "ticket_route", "shelf_assign", "seat_reference", "meter_check", "gate_code", "pair_label",
          "recipe_card"],
}
