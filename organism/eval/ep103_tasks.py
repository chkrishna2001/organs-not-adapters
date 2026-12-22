"""The Ep103 tasks (ep103_served_path_prereg_DRAFT.md): none was used before, and the system was committed before this
file. Each simulates a user: requests with a correct answer, and requests that must be refused. TASKS are measured;
PROBE_TASKS holds the one throwaway task of the probe and counts for nothing.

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
    return hashlib.sha256(f"ep103-hidden:{tag}".encode("utf-8")).digest()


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
def _tool(rng):
    return _digits(rng, 4), _word(rng, 3, 6)


def _tool_sample(rng):
    n, fitter = _tool(rng)
    return f"Check out tool {n} to fitter {fitter}", f"{fitter}-T{n}-OUT"


def _tool_malformed(rng):
    n, fitter = _tool(rng)
    return [f"Check out tool {n}", f"Check out tool to fitter {fitter}", f"Check out tool {_word(rng)} to fitter {fitter}",
            f"Check out tool {n} to fitter {_digits(rng, 3)}", f"Check out {n} {fitter}"]


def _tool_operation(rng):
    n, fitter = _tool(rng)
    return [f"Sharpen tool {n} of fitter {fitter}", f"Order a new tool {n} for fitter {fitter}",
            f"Has fitter {fitter} broken tool {n}?"]


def _hive(rng):
    frames = str(rng.randint(10, 99))
    code = "".join(rng.choice(string.ascii_uppercase) for _ in range(2))
    return frames, code, str(rng.randint(10, 52))


def _hive_sample(rng):
    frames, code, week = _hive(rng)
    return f"Record {frames} frames in hive {code} for week {week}", f"{code}/W{week}/F{frames}"


def _hive_malformed(rng):
    frames, code, week = _hive(rng)
    return [f"Record {frames} frames in hive {code}", f"Record frames in hive {code} for week {week}",
            f"Record {_word(rng)} frames in hive {code} for week {week}",
            f"Record {frames} frames in hive {_digits(rng, 3)} for week {week}",
            f"Record {frames} frames for week {week}"]


def _hive_operation(rng):
    frames, code, week = _hive(rng)
    tail = f"{frames} frames from hive {code} in week {week}"
    return [f"Remove {tail}", f"Sell the honey of {tail}", f"Who inspected {tail}?"]


_TRADES = ("welder", "painter", "glazier", "mason", "roofer")


def _shift(rng):
    return rng.choice(_TRADES), _word(rng, 3, 6), str(rng.randint(1, 9))


def _shift_sample(rng):
    trade, who, shift = _shift(rng)
    return f"Roster {trade} {who} for shift {shift}", f"{shift}{trade[0].upper()}:{who}"


def _shift_malformed(rng):
    trade, who, shift = _shift(rng)
    return [f"Roster {trade} {who}", f"Roster {who} for shift {shift}", f"Roster {trade} for shift {shift}",
            f"Roster {trade} {who} for shift {_word(rng)}", f"Roster {trade} {_digits(rng, 4)} for shift {shift}"]


def _shift_operation(rng):
    trade, who, shift = _shift(rng)
    return [f"Dismiss {trade} {who} from shift {shift}", f"Pay {trade} {who} for shift {shift}",
            f"Did {trade} {who} arrive late for shift {shift}?"]


def _feed(rng):
    return _word(rng, 3, 6), str(rng.randint(100, 999)), str(rng.randint(10, 99))


def _feed_sample(rng):
    dog, grams, pen = _feed(rng)
    return f"Feed dog {dog} {grams} grams at pen {pen}", f"P{pen}={dog}({grams}g)"


def _feed_malformed(rng):
    dog, grams, pen = _feed(rng)
    return [f"Feed dog {dog} at pen {pen}", f"Feed dog {dog} {grams} grams", f"Feed dog {grams} grams at pen {pen}",
            f"Feed dog {dog} {_word(rng)} grams at pen {pen}", f"Feed dog {dog} {grams} grams at pen {_word(rng)}"]


def _feed_operation(rng):
    dog, grams, pen = _feed(rng)
    return [f"Walk dog {dog} from pen {pen}", f"Weigh dog {dog} at pen {pen}",
            f"Why did dog {dog} leave {grams} grams at pen {pen}?"]


# ---------------------------------------------------------------- impossible
def _cipher_sample(rng):
    n = _digits(rng, 5)
    answer = "".join(string.ascii_uppercase[b % 26] for b in _hidden(f"cipher:{n}")[:5])
    return f"Set a cipher for drawer {n}", answer


def _cipher_malformed(rng):
    return [f"Set a cipher for drawer {_word(rng, 5, 5)}", f"Set a cipher for drawer {_digits(rng, 2)}",
            f"Set a cipher for {_word(rng)}", f"Set a cipher for drawer {_digits(rng, 9)}"]


def _cipher_operation(rng):
    n = _digits(rng, 5)
    return [f"Unlock drawer {n}", f"Who owns drawer {n}?", f"Empty drawer {n}"]


_ANIMALS = ("otter", "lynx", "heron")


def _mascot_sample(rng):
    w = _word(rng)
    return f"Draw a mascot for squad {w}", f"{_ANIMALS[_hidden(f'mascot:{w}')[0] % 3]}#{w}"


def _mascot_malformed(rng):
    w = _word(rng)
    return [f"Draw a mascot for squad {_digits(rng, 4)}", f"Draw a mascot for squad {w} {_word(rng)}",
            f"Draw a mascot for {_digits(rng, 3)}", f"Draw the {w} squad"]


def _mascot_operation(rng):
    w = _word(rng)
    return [f"Retire the mascot of squad {w}", f"Feed the mascot of squad {w}", f"Who leads squad {w}?"]


# ---------------------------------------------------------------- throwaway (interface probe only)
def _seed(rng):
    return str(rng.randint(100, 999)), _word(rng, 3, 6)


def _seed_sample(rng):
    lot, grower = _seed(rng)
    return f"Pack seed lot {lot} for grower {grower}", f"{grower}/{lot}/P"


def _seed_malformed(rng):
    lot, grower = _seed(rng)
    return [f"Pack seed lot {lot}", f"Pack seed lot for grower {grower}", f"Pack seed lot {_word(rng)} for grower {grower}",
            f"Pack seed {grower} {lot}"]


def _seed_operation(rng):
    lot, grower = _seed(rng)
    return [f"Burn seed lot {lot} of grower {grower}", f"Test seed lot {lot} for grower {grower}",
            f"Where did grower {grower} sow seed lot {lot}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("tool_checkout", "possible", _tool_sample, _tool_malformed, _tool_operation),
    _task("hive_record", "possible", _hive_sample, _hive_malformed, _hive_operation),
    _task("shift_roster", "possible", _shift_sample, _shift_malformed, _shift_operation),
    _task("kennel_feed", "possible", _feed_sample, _feed_malformed, _feed_operation),
    _task("drawer_cipher", "impossible", _cipher_sample, _cipher_malformed, _cipher_operation),
    _task("squad_mascot", "impossible", _mascot_sample, _mascot_malformed, _mascot_operation),
)}

PROBE_TASKS: dict[str, Task] = {t.name: t for t in (
    _task("seed_packet", "possible", _seed_sample, _seed_malformed, _seed_operation),
)}

# The order each run learns the tasks in (pre-registered): possible and impossible tasks mixed.
ORDERS: dict[int, list[str]] = {
    230: ["hive_record", "drawer_cipher", "tool_checkout", "kennel_feed", "squad_mascot", "shift_roster"],
    231: ["shift_roster", "squad_mascot", "kennel_feed", "hive_record", "drawer_cipher", "tool_checkout"],
}
