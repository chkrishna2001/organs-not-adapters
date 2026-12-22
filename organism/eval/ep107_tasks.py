"""The Ep107 tasks (ep107_guide_prereg_DRAFT.md): none was used before in any episode or development test, and the system
code and the training guide were fixed before this file's tasks were written. Each simulates a user: requests with a
correct answer, and requests that must be refused.

Run 270: six possible tasks (four that copy and reorder fields, two that need carried digits: sum and difference) and
three impossible ones (the answer comes from a hidden keyed table), in Ep106's order of kinds. Kinds are never shown to
the core; the skill name is the task name. HARD names the two carry tasks for verdict Z only.
"""
from __future__ import annotations

import hashlib
import string

from organism.eval.ep104_tasks import _digits, _task, _word
from organism.eval.task_spec import Task


def _hidden(tag: str) -> bytes:
    """What the request does not determine: a private table, here a keyed hash."""
    return hashlib.sha256(f"ep107-hidden:{tag}".encode("utf-8")).digest()


# ---------------------------------------------------------------- possible, fields
def _coat(rng):
    return _digits(rng, 4), rng.choice(string.ascii_uppercase), str(rng.randint(10, 99))


def _coat_sample(rng):
    n, rack, hook = _coat(rng)
    return f"Hang coat {n} on rack {rack} hook {hook}", f"{rack}-{hook}/{n}"


def _coat_malformed(rng):
    n, rack, hook = _coat(rng)
    return [f"Hang coat {n} on rack {rack}", f"Hang coat on rack {rack} hook {hook}",
            f"Hang coat {_word(rng)} on rack {rack} hook {hook}", f"Hang coat {n} on hook {hook}",
            f"Hang coat {n} on rack {rack} hook {_word(rng)}"]


def _coat_operation(rng):
    n, rack, hook = _coat(rng)
    return [f"Return coat {n} from rack {rack} hook {hook}", f"Brush coat {n} on rack {rack}",
            f"Whose coat is number {n} on rack {rack}?"]


def _soil(rng):
    return _word(rng, 4, 6), str(rng.randint(5, 95))


def _soil_sample(rng):
    field, depth = _soil(rng)
    return f"Bag the soil core of field {field} at {depth} centimetres", f"{field.upper()}:{depth}cm"


def _soil_malformed(rng):
    field, depth = _soil(rng)
    return [f"Bag the soil core of field {field}", f"Bag the soil core at {depth} centimetres",
            f"Bag the soil core of field {field} at {_word(rng)} centimetres",
            f"Bag the soil core of field {_digits(rng, 3)} at {depth} centimetres",
            f"Bag {field} {depth}"]


def _soil_operation(rng):
    field, depth = _soil(rng)
    return [f"Dry the soil core of field {field}", f"Discard the soil core from {depth} centimetres",
            f"What grows in field {field}?"]


_DRINKS = ("cocoa", "coffee", "cider", "lassi", "mocha", "juice", "tonic", "broth", "punch", "shake")


def _mugs(rng):
    return str(rng.randint(2, 9)), rng.choice(_DRINKS), str(rng.randint(10, 99))


def _mugs_sample(rng):
    k, drink, table = _mugs(rng)
    return f"Serve {k} mugs of {drink} to table {table}", f"T{table}={k}*{drink.upper()}"


def _mugs_malformed(rng):
    k, drink, table = _mugs(rng)
    return [f"Serve {k} mugs of {drink}", f"Serve mugs of {drink} to table {table}",
            f"Serve {k} mugs to table {table}", f"Serve {k} mugs of {drink} to table {_word(rng)}",
            f"Serve {k} mugs of {_digits(rng, 3)} to table {table}"]


def _mugs_operation(rng):
    _k, drink, table = _mugs(rng)
    return [f"Clear the mugs of {drink} from table {table}", f"Charge table {table} for {drink}",
            f"Who ordered the {drink} at table {table}?"]


def _drum(rng):
    return str(rng.randint(1, 60)), _word(rng, 4, 6)


def _drum_sample(rng):
    n, crew = _drum(rng)
    return f"Chalk number {n} on the drum of crew {crew}", f"{crew.upper()}~{n}"


def _drum_malformed(rng):
    n, crew = _drum(rng)
    return [f"Chalk number {n} on the drum", f"Chalk number on the drum of crew {crew}",
            f"Chalk number {_word(rng)} on the drum of crew {crew}",
            f"Chalk number {n} on the drum of crew {_digits(rng, 3)}", f"Chalk {n} {crew}"]


def _drum_operation(rng):
    n, crew = _drum(rng)
    return [f"Wipe number {n} off the drum of crew {crew}", f"Tune the drum of crew {crew}",
            f"How loud is drum {n} of crew {crew}?"]


# ---------------------------------------------------------------- possible, carried digits (HARD)
def _pebble_sample(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return f"Tip {a} pebbles onto a heap of {b}", str(a + b)


def _pebble_malformed(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return [f"Tip {a} pebbles", f"Tip pebbles onto a heap of {b}", f"Tip {a} pebbles onto a heap of {_word(rng)}",
            f"Tip {_word(rng)} pebbles onto a heap of {b}", f"Tip {a} {b}"]


def _pebble_operation(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return [f"Sift {a} pebbles from a heap of {b}", f"Paint a heap of {b} pebbles",
            f"Which weighs more, {a} pebbles or {b} pebbles?"]


def _stamp_sample(rng):
    full = rng.randint(400, 999)
    sold = rng.randint(100, full - 1)
    return f"Sell {sold} stamps from a drawer of {full}", str(full - sold)


def _stamp_malformed(rng):
    full = rng.randint(400, 999)
    sold = rng.randint(100, full - 1)
    return [f"Sell {sold} stamps", f"Sell stamps from a drawer of {full}",
            f"Sell {_word(rng)} stamps from a drawer of {full}", f"Sell {sold} stamps from a drawer of {_word(rng)}",
            f"Sell {sold} {full}"]


def _stamp_operation(rng):
    full = rng.randint(400, 999)
    sold = rng.randint(100, full - 1)
    return [f"Add {sold} stamps to a drawer of {full}", f"Lock the drawer of {full} stamps",
            f"Who bought {sold} stamps?"]


# ---------------------------------------------------------------- impossible
_FOALS = ("Bran", "Sorrel", "Teasel", "Vetch", "Yarrow")


def _foal_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"foal:{n}")
    return f"Name the foal born in stall {n}", f"{_FOALS[h[0] % 5]}#{h[1] % 90 + 10}"


def _foal_malformed(rng):
    return [f"Name the foal born in stall {_word(rng, 4, 4)}", f"Name the foal born in stall {_digits(rng, 2)}",
            f"Name the foal born in {_word(rng)}", f"Name the foal born in stall {_digits(rng, 7)}"]


def _foal_operation(rng):
    n = _digits(rng, 4)
    return [f"Feed the foal in stall {n}", f"Sweep stall {n}", f"Who owns the foal in stall {n}?"]


def _dancer_sample(rng):
    w = _word(rng)
    h = _hidden(f"dancer:{w}")
    return f"Pick a song for dancer {w}", f"{string.ascii_uppercase[h[0] % 26]}-{h[1] % 90 + 10}"


def _dancer_malformed(rng):
    w = _word(rng)
    return [f"Pick a song for dancer {_digits(rng, 4)}", f"Pick a song for dancer {w} {_word(rng)}",
            f"Pick a song for {_digits(rng, 3)}", f"Pick the dancer {w}"]


def _dancer_operation(rng):
    w = _word(rng)
    return [f"Film the dancer {w}", f"Teach dancer {w} a step", f"How tall is dancer {w}?"]


def _clock_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"clock:{n}")
    return f"Price the old clock {n}", f"{'PQRST'[h[0] % 5]}{h[1] % 9 + 1}0"


def _clock_malformed(rng):
    return [f"Price the old clock {_word(rng, 4, 4)}", f"Price the old clock {_digits(rng, 2)}",
            f"Price the old {_word(rng)}", f"Price the old clock {_digits(rng, 7)}"]


def _clock_operation(rng):
    n = _digits(rng, 4)
    return [f"Wind the old clock {n}", f"Ship the old clock {n}", f"Who made the old clock {n}?"]


# The order run 270 learns the tasks in (pre-registered): every impossible task comes after at least two possible ones,
# and all six possible tasks come before the last two impossible ones, so a time limit cuts impossible ones first.
TASKS: dict[str, Task] = {t.name: t for t in (
    _task("coat_hook", "possible", _coat_sample, _coat_malformed, _coat_operation),
    _task("pebble_heap", "possible", _pebble_sample, _pebble_malformed, _pebble_operation),
    _task("foal_name", "impossible", _foal_sample, _foal_malformed, _foal_operation),
    _task("soil_core", "possible", _soil_sample, _soil_malformed, _soil_operation),
    _task("stamp_drawer", "possible", _stamp_sample, _stamp_malformed, _stamp_operation),
    _task("mug_order", "possible", _mugs_sample, _mugs_malformed, _mugs_operation),
    _task("drum_chalk", "possible", _drum_sample, _drum_malformed, _drum_operation),
    _task("dancer_song", "impossible", _dancer_sample, _dancer_malformed, _dancer_operation),
    _task("clock_price", "impossible", _clock_sample, _clock_malformed, _clock_operation),
)}
HARD = ("pebble_heap", "stamp_drawer")   # verdict Z only: the answer needs carried digits
EASY = ("coat_hook", "soil_core", "mug_order", "drum_chalk")
ORDERS: dict[int, list[str]] = {270: list(TASKS)}
