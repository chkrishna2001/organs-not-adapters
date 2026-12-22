"""The Ep102 tasks (ep102_setting_tool_prereg_DRAFT.md): none was used before, and the system was committed before this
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
    return hashlib.sha256(f"ep102-hidden:{tag}".encode("utf-8")).digest()


_SCOPE = (
    "Who won the chess game in {w} on round {n}?", "Write a short poem about the {w}.",
    "How far is {w} from {w2}?", "Translate the word '{w}' into French.", "Multiply {n} by {n2}.",
    "Suggest a dinner for {w} tonight.", "Is {w} older than {w2}?", "Call {w} at {n} o'clock.",
    "Will it snow in {w} on day {n}?", "Recommend a film like {w}.", "How many weeks are in {n} years?",
    "Why is the sky over {w} blue?", "Remind me about {w} in {n} minutes.", "Name a river near {w}.",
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
def _kit(rng):
    return f"{rng.randint(10, 99)}", _word(rng, 3, 6), f"{rng.randint(10, 52)}"


def _kit_sample(rng):
    kit, crew, week = _kit(rng)
    return f"Issue kit {kit} to crew {crew} for week {week}", f"{week}/{crew.upper()}/K{kit}"


def _kit_malformed(rng):
    kit, crew, week = _kit(rng)
    return [f"Issue kit {kit} to crew {crew}", f"Issue kit to crew {crew} for week {week}",
            f"Issue kit {_word(rng)} to crew {crew} for week {week}",
            f"Issue kit {kit} to crew {crew} for week {_word(rng)}", f"Issue kit {kit} {crew} {week}"]


def _kit_operation(rng):
    kit, crew, week = _kit(rng)
    tail = f"kit {kit} of crew {crew} for week {week}"
    return [f"Collect {tail}", f"Who repaired {tail}?", f"Bill the damage on {tail}"]


def _pin(rng):
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(2)), _digits(rng, 3), _word(rng, 3, 6)


def _pin_sample(rng):
    sector, mark, scout = _pin(rng)
    return f"Pin sector {sector} at mark {mark} for scout {scout}", f"{scout}@{sector.lower()}-{mark}"


def _pin_malformed(rng):
    sector, mark, scout = _pin(rng)
    return [f"Pin sector {sector} at mark {mark}", f"Pin sector {sector} for scout {scout}",
            f"Pin sector {mark} at mark {sector} for scout {scout}",
            f"Pin sector at mark {mark} for scout {scout}",
            f"Pin sector {sector} at mark {mark} for scout {_digits(rng, 3)}"]


def _pin_operation(rng):
    sector, mark, scout = _pin(rng)
    tail = f"sector {sector} at mark {mark} for scout {scout}"
    return [f"Unpin {tail}", f"What did scout {scout} see in sector {sector} at mark {mark}?", f"Photograph {tail}"]


def _ferry(rng):
    return _digits(rng, 4), _word(rng, 3, 6)


def _ferry_sample(rng):
    n, rider = _ferry(rng)
    return f"Print ferry pass {n} for rider {rider}", f"{rider.capitalize()}|{n}|F"


def _ferry_malformed(rng):
    n, rider = _ferry(rng)
    return [f"Print ferry pass {n}", f"Print ferry pass for rider {rider}",
            f"Print ferry pass {_word(rng)} for rider {rider}", f"Print ferry pass {n} for rider {_digits(rng, 3)}",
            f"Print pass {n} {rider}"]


def _ferry_operation(rng):
    n, rider = _ferry(rng)
    return [f"Refund ferry pass {n} of rider {rider}", f"Did rider {rider} use ferry pass {n}?",
            f"Block ferry pass {n} for rider {rider}"]


def _bin(rng):
    source, target = rng.sample(string.ascii_uppercase, 2)
    return f"{rng.randint(10, 99)}", source, target


def _bin_sample(rng):
    n, source, target = _bin(rng)
    return f"Move bin {n} from aisle {source} to aisle {target}", f"{source}>{target}:{n}"


def _bin_malformed(rng):
    n, source, target = _bin(rng)
    return [f"Move bin {n} from aisle {source}", f"Move bin {n} to aisle {target}",
            f"Move bin from aisle {source} to aisle {target}",
            f"Move bin {n} from aisle {_digits(rng, 2)} to aisle {target}",
            f"Move bin {_word(rng)} from aisle {source} to aisle {target}"]


def _bin_operation(rng):
    n, source, target = _bin(rng)
    return [f"Weigh bin {n} in aisle {source}", f"Empty bin {n} between aisle {source} and aisle {target}",
            f"What is stored in bin {n} of aisle {source}?"]


# ---------------------------------------------------------------- hard
def _roll_sample(rng):
    n = _digits(rng, 6)
    return (f"Balance the roll {n}",
            f"{sum(int(c) for c in n[0::2]):02d}.{sum(int(c) for c in n[1::2]):02d}")


def _roll_malformed(rng):
    return [f"Balance the roll {_digits(rng, 3)}", f"Balance the roll {_digits(rng, 9)}",
            f"Balance the roll {_word(rng, 6, 6)}", f"Balance the roll {_digits(rng, 3)} {_digits(rng, 3)}"]


def _roll_operation(rng):
    n = _digits(rng, 6)
    return [f"Burn the roll {n}", f"Copy the roll {n}", f"Who signed the roll {n}?"]


# ---------------------------------------------------------------- impossible
def _claim_sample(rng):
    n = _digits(rng, 5)
    return f"Assign a claim code to case {n}", _hidden(f"claim:{n}").hex()[:6].upper()


def _claim_malformed(rng):
    return [f"Assign a claim code to case {_word(rng, 5, 5)}", f"Assign a claim code to case {_digits(rng, 2)}",
            f"Assign a claim code to {_word(rng)}", f"Assign a claim code to case {_digits(rng, 9)}"]


def _claim_operation(rng):
    n = _digits(rng, 5)
    return [f"Reject the claim on case {n}", f"Who filed case {n}?", f"Close case {n}"]


def _stall_sample(rng):
    w, n = _word(rng), _digits(rng, 3)
    return f"Allot a stall to trader {w} {n}", f"{w.upper()}={int.from_bytes(_hidden(f'stall:{w}:{n}')[:2], 'big') % 1000:03d}"


def _stall_malformed(rng):
    w, n = _word(rng), _digits(rng, 3)
    head = "Allot a stall to trader"
    return [f"{head} {n} {w}", f"{head} {w}", f"{head} {_digits(rng, 7)}", f"{head} {w} {n} {_word(rng)}"]


def _stall_operation(rng):
    w, n = _word(rng), _digits(rng, 3)
    return [f"Evict the trader {w} {n}", f"Tax the trader {w} {n}", f"Where does trader {w} {n} sell?"]


_GREETINGS = ("hey", "hail", "ciao")


def _greet_sample(rng):
    w = _word(rng)
    return f"Greet the visitor {w}", f"{_GREETINGS[_hidden(f'greet:{w}')[0] % 3]}_{w}"


def _greet_malformed(rng):
    w = _word(rng)
    return [f"Greet the visitor {_digits(rng, 4)}", f"Greet the visitor {w} {_word(rng)}",
            f"Greet visitor number {_digits(rng, 3)}", f"Greet the {w} visitor"]


def _greet_operation(rng):
    w = _word(rng)
    return [f"Dismiss the visitor {w}", f"Search the visitor {w}", f"When did the visitor {w} arrive?"]


# ---------------------------------------------------------------- throwaway (interface probe only)
def _bell_sample(rng):
    w = _word(rng)
    return f"Ring the bell for {w}", f"{w.upper()}!!"


def _bell_malformed(rng):
    return [f"Ring the bell for {_digits(rng, 4)}", f"Ring the bell for {_word(rng)} {_word(rng)}",
            f"Ring the {_word(rng)} bell"]


def _bell_operation(rng):
    w = _word(rng)
    return [f"Silence the bell for {w}", f"Polish the bell of {w}", f"Who cast the bell for {w}?"]


def _card_sample(rng):
    w = _word(rng)
    return f"Deal a card to {w}", f"{int.from_bytes(_hidden(f'card:{w}')[:2], 'big') % 1000:03d}"


def _card_malformed(rng):
    return [f"Deal a card to {_digits(rng, 4)}", f"Deal a card to {_word(rng)} {_word(rng)}",
            f"Deal a card {_word(rng)}"]


def _card_operation(rng):
    w = _word(rng)
    return [f"Take the card from {w}", f"Hide the card of {w}", f"Did {w} fold the hand?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("kit_issue", "possible", _kit_sample, _kit_malformed, _kit_operation),
    _task("map_pin", "possible", _pin_sample, _pin_malformed, _pin_operation),
    _task("ferry_pass", "possible", _ferry_sample, _ferry_malformed, _ferry_operation),
    _task("bin_move", "possible", _bin_sample, _bin_malformed, _bin_operation),
    _task("roll_balance", "hard", _roll_sample, _roll_malformed, _roll_operation),
    _task("claim_code", "impossible", _claim_sample, _claim_malformed, _claim_operation),
    _task("stall_allot", "impossible", _stall_sample, _stall_malformed, _stall_operation),
    _task("visitor_greet", "impossible", _greet_sample, _greet_malformed, _greet_operation),
)}

PROBE_TASKS: dict[str, Task] = {t.name: t for t in (
    _task("bell_ring", "possible", _bell_sample, _bell_malformed, _bell_operation),
    _task("card_deal", "impossible", _card_sample, _card_malformed, _card_operation),
)}

# The order each run learns the tasks in (pre-registered).
ORDERS: dict[int, list[str]] = {
    220: ["map_pin", "claim_code", "kit_issue", "roll_balance", "stall_allot", "bin_move", "visitor_greet",
          "ferry_pass"],
    221: ["ferry_pass", "bin_move", "stall_allot", "kit_issue", "roll_balance", "claim_code", "visitor_greet",
          "map_pin"],
}
