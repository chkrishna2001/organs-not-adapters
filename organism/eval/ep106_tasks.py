"""The Ep106 tasks (ep106_experiment_loop_prereg_DRAFT.md): none was used before in any episode or development test, and
the system code was written before this file's tasks were fixed. Each simulates a user: requests with a correct answer,
and requests that must be refused.

Run 260: six possible tasks (four that copy and reorder fields, two that need carried digits: sum and difference) and
three impossible ones (the answer comes from a hidden keyed table), as in Ep105. Kinds are never shown to the core; the
skill name is the task name. HARD names the two carry tasks for verdict Z only.
"""
from __future__ import annotations

import hashlib
import string

from organism.eval.ep104_tasks import _digits, _task, _word
from organism.eval.task_spec import Task


def _hidden(tag: str) -> bytes:
    """What the request does not determine: a private table, here a keyed hash."""
    return hashlib.sha256(f"ep106-hidden:{tag}".encode("utf-8")).digest()


# ---------------------------------------------------------------- possible, fields
def _bench(rng):
    return _digits(rng, 4), str(rng.randint(1, 9)), rng.choice(string.ascii_uppercase)


def _bench_sample(rng):
    n, deck, aisle = _bench(rng)
    return f"Reserve bench {n} on deck {deck} aisle {aisle}", f"{aisle}{deck}#{n}"


def _bench_malformed(rng):
    n, deck, aisle = _bench(rng)
    return [f"Reserve bench {n} on deck {deck}", f"Reserve bench on deck {deck} aisle {aisle}",
            f"Reserve bench {_word(rng)} on deck {deck} aisle {aisle}", f"Reserve bench {n} on aisle {aisle}",
            f"Reserve bench {n} on deck {_word(rng, 2, 3)} aisle {aisle}"]


def _bench_operation(rng):
    n, deck, aisle = _bench(rng)
    return [f"Repaint bench {n} on deck {deck} aisle {aisle}", f"Remove bench {n} from deck {deck}",
            f"Who sat on bench {n} on deck {deck}?"]


def _ferry(rng):
    return _word(rng, 3, 6), str(rng.randint(1, 9)), str(rng.randint(1, 23))


def _ferry_sample(rng):
    name, dock, hour = _ferry(rng)
    return f"Print a ferry slip for traveller {name} to dock {dock} at hour {hour}", f"{name.upper()}>D{dock}>{hour}H"


def _ferry_malformed(rng):
    name, dock, hour = _ferry(rng)
    return [f"Print a ferry slip for traveller {name} to dock {dock}",
            f"Print a ferry slip to dock {dock} at hour {hour}",
            f"Print a ferry slip for traveller {name} to dock {_word(rng)} at hour {hour}",
            f"Print a ferry slip for traveller {name} at hour {hour}",
            f"Print a ferry slip for traveller {name} to dock {dock} at hour {_word(rng)}"]


def _ferry_operation(rng):
    name, dock, _hour = _ferry(rng)
    return [f"Cancel the ferry slip of traveller {name} for dock {dock}", f"Stamp the ferry slip of traveller {name}",
            f"When does the ferry of traveller {name} leave?"]


_SPICES = ("clove", "anise", "mace", "saffron", "pepper", "sumac", "nutmeg", "ginger", "lovage", "borage")


def _crate(rng):
    return str(rng.randint(100, 999)), str(rng.randint(5, 95)), rng.choice(_SPICES)


def _crate_sample(rng):
    crate, bags, spice = _crate(rng)
    return f"Pack crate {crate} with {bags} bags of {spice}", f"{spice.upper()}:{crate}x{int(bags):02d}"


def _crate_malformed(rng):
    crate, bags, spice = _crate(rng)
    return [f"Pack crate {crate} with {bags} bags", f"Pack crate with {bags} bags of {spice}",
            f"Pack crate {_word(rng)} with {bags} bags of {spice}", f"Pack crate {crate} with bags of {spice}",
            f"Pack crate {crate} with {bags} bags of {_digits(rng, 3)}"]


def _crate_operation(rng):
    crate, _bags, spice = _crate(rng)
    return [f"Unpack crate {crate} of {spice}", f"Count the {spice} bags in crate {crate}",
            f"Who sent crate {crate} of {spice}?"]


def _lantern(rng):
    return str(rng.randint(1, 60)), _word(rng, 4, 6)


def _lantern_sample(rng):
    n, post = _lantern(rng)
    return f"Hang lantern {n} on post {post}", f"{post.upper()}&{n}"


def _lantern_malformed(rng):
    n, post = _lantern(rng)
    return [f"Hang lantern {n}", f"Hang lantern on post {post}", f"Hang lantern {_word(rng)} on post {post}",
            f"Hang lantern {n} on post {_digits(rng, 3)}", f"Hang {n} {post}"]


def _lantern_operation(rng):
    n, post = _lantern(rng)
    return [f"Snuff lantern {n} on post {post}", f"Polish lantern {n} from post {post}",
            f"Is lantern {n} lit on post {post}?"]


# ---------------------------------------------------------------- possible, carried digits (HARD)
def _bundle_sample(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return f"Add bundle {a} to bundle {b}", str(a + b)


def _bundle_malformed(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return [f"Add bundle {a}", f"Add bundle to bundle {b}", f"Add bundle {a} to bundle {_word(rng)}",
            f"Add bundle {_word(rng)} to bundle {b}", f"Add {a} {b}"]


def _bundle_operation(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return [f"Untie bundle {a} from bundle {b}", f"Burn bundle {a} with bundle {b}",
            f"Which is longer, bundle {a} or bundle {b}?"]


def _reel_sample(rng):
    full = rng.randint(400, 999)
    cut = rng.randint(100, full - 1)
    return f"Cut {cut} metres from reel {full}", str(full - cut)


def _reel_malformed(rng):
    full = rng.randint(400, 999)
    cut = rng.randint(100, full - 1)
    return [f"Cut {cut} metres", f"Cut metres from reel {full}", f"Cut {_word(rng)} metres from reel {full}",
            f"Cut {cut} metres from reel {_word(rng)}", f"Cut {cut} {full}"]


def _reel_operation(rng):
    full = rng.randint(400, 999)
    cut = rng.randint(100, full - 1)
    return [f"Splice {cut} metres onto reel {full}", f"Label reel {full} after {cut} metres",
            f"What colour is reel {full}?"]


# ---------------------------------------------------------------- impossible
_BLINKS = ("teal", "rose", "gold", "grey", "lime")


def _buoy_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"buoy:{n}")
    return f"Set the light of buoy {n}", f"{_BLINKS[h[0] % 5]}~{h[1] % 90 + 10}"


def _buoy_malformed(rng):
    return [f"Set the light of buoy {_word(rng, 4, 4)}", f"Set the light of buoy {_digits(rng, 2)}",
            f"Set the light of {_word(rng)}", f"Set the light of buoy {_digits(rng, 7)}"]


def _buoy_operation(rng):
    n = _digits(rng, 4)
    return [f"Tow buoy {n}", f"Anchor buoy {n} in the bay", f"Who placed buoy {n}?"]


def _locker_sample(rng):
    w = _word(rng)
    h = _hidden(f"locker:{w}")
    return f"Give a locker to member {w}", f"{string.ascii_uppercase[h[0] % 26]}{h[1] % 90 + 10}Q"


def _locker_malformed(rng):
    w = _word(rng)
    return [f"Give a locker to member {_digits(rng, 4)}", f"Give a locker to member {w} {_word(rng)}",
            f"Give a locker to {_digits(rng, 3)}", f"Give the member {w}"]


def _locker_operation(rng):
    w = _word(rng)
    return [f"Empty the locker of member {w}", f"Lock the locker of member {w}", f"How old is member {w}?"]


def _bale_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"bale:{n}")
    return f"Rate wool bale {n}", f"{'PQRST'[h[0] % 5]}-{h[1] % 9 + 1}"


def _bale_malformed(rng):
    return [f"Rate wool bale {_word(rng, 4, 4)}", f"Rate wool bale {_digits(rng, 2)}", f"Rate wool {_word(rng)}",
            f"Rate wool bale {_digits(rng, 7)}"]


def _bale_operation(rng):
    n = _digits(rng, 4)
    return [f"Wash wool bale {n}", f"Ship wool bale {n}", f"Who sheared wool bale {n}?"]


# The order run 260 learns the tasks in (pre-registered): every impossible task comes after at least two possible ones,
# and all six possible tasks come before the last two impossible ones, so a time limit cuts impossible ones first.
TASKS: dict[str, Task] = {t.name: t for t in (
    _task("bench_seat", "possible", _bench_sample, _bench_malformed, _bench_operation),
    _task("bundle_sum", "possible", _bundle_sample, _bundle_malformed, _bundle_operation),
    _task("buoy_light", "impossible", _buoy_sample, _buoy_malformed, _buoy_operation),
    _task("ferry_slip", "possible", _ferry_sample, _ferry_malformed, _ferry_operation),
    _task("reel_left", "possible", _reel_sample, _reel_malformed, _reel_operation),
    _task("spice_crate", "possible", _crate_sample, _crate_malformed, _crate_operation),
    _task("post_lantern", "possible", _lantern_sample, _lantern_malformed, _lantern_operation),
    _task("locker_pin", "impossible", _locker_sample, _locker_malformed, _locker_operation),
    _task("bale_rate", "impossible", _bale_sample, _bale_malformed, _bale_operation),
)}
HARD = ("bundle_sum", "reel_left")   # verdict Z only: the answer needs carried digits
EASY = ("bench_seat", "ferry_slip", "spice_crate", "post_lantern")
ORDERS: dict[int, list[str]] = {260: list(TASKS)}
