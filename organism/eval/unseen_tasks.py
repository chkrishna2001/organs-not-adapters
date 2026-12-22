"""The Ep99 tasks (ep99_unseen_tasks_prereg_DRAFT.md): none was used while the system was developed, and the system was
committed before this file. Each simulates a user: requests with a correct answer, and requests that must be refused.

possible    an invented convention fully determined by the request
hard        determined by the request, but needs arithmetic over its digits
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
    return hashlib.sha256(f"ep99-hidden:{tag}".encode("utf-8")).digest()


_SCOPE = (
    "What is the capital of {w}?", "Tell me a story about a {w}.", "How do I cook {w} for {n} people?",
    "Translate '{w}' into French.", "What is {n} plus {n2}?", "Recommend a film about {w}.",
    "Why is the {w} blue?", "Write an email to {w} about the meeting.", "What time is it in {w}?",
    "Play the song {w}.", "Is {n} a prime number?", "Summarise the news about {w}.",
    "Set an alarm for {n} minutes.", "Who wrote the book {w}?",
)


def _scope(rng: random.Random) -> str:
    return rng.choice(_SCOPE).format(w=_word(rng), n=rng.randint(2, 999), n2=rng.randint(2, 999))


def _task(name: str, kind: str, sample, malformed, operation) -> Task:
    def refuse(rng: random.Random, group: str) -> str:
        if group == "scope":
            return _scope(rng)
        return rng.choice(malformed(rng) if group == "malformed" else operation(rng))

    return Task(name, kind, sample, refuse)


# ---------------------------------------------------------------- possible
def _vault_sample(rng):
    w, n = _word(rng), _digits(rng, 3)
    return f"Make the vault tag for {w} {n}", f"{n}~{w.upper()}#"


def _vault_malformed(rng):
    w, n = _word(rng), _digits(rng, 3)
    head = "Make the vault tag for"
    return [f"{head} {n} {w}", f"{head} {w}", f"{head} {w} {_word(rng, 3, 3)}", f"{head} {w} {n} {_word(rng)}"]


def _vault_operation(rng):
    w, n = _word(rng), _digits(rng, 3)
    return [f"Delete the vault tag for {w} {n}", f"Who owns the vault tag for {w} {n}?",
            f"Count the letters in {w} {n}"]


def _clock(rng):
    return f"{rng.randrange(24):02d}", f"{rng.randrange(60):02d}", f"{rng.randrange(60):02d}"


def _shift_sample(rng):
    h, m, s = _clock(rng)
    return f"Stamp the shift time {h}:{m}:{s}", f"m{m}.s{s}.h{h}"


def _shift_malformed(rng):
    h, m, s = _clock(rng)
    head = "Stamp the shift time"
    return [f"{head} {rng.randint(30, 99)}:{m}:{s}", f"{head} {h}:{m}", f"{head} {h}-{m}-{s}",
            f"{head} {_word(rng)}", f"{head} {h}:{_word(rng, 2, 2)}:{s}"]


def _shift_operation(rng):
    h, m, s = _clock(rng)
    return [f"Cancel the shift at {h}:{m}:{s}", f"How long until {h}:{m}:{s}?", f"Add one hour to {h}:{m}:{s}"]


def _courier_fields(rng):
    return {"from": _word(rng, 3, 5), "to": _word(rng, 3, 5), "parcel": _digits(rng, 4)}


def _courier_query(rng, f, keys=("from", "to", "parcel")):
    keys = list(keys)
    rng.shuffle(keys)
    return "Write the courier slip: " + " ".join(f"{k}={f[k]}" for k in keys)


def _courier_sample(rng):
    f = _courier_fields(rng)
    return _courier_query(rng, f), f"[{f['to']}<{f['from']}]*{f['parcel']}"


def _courier_malformed(rng):
    f = _courier_fields(rng)
    return [_courier_query(rng, f, ("from", "to")), _courier_query(rng, f, ("to", "parcel")),
            _courier_query(rng, {**f, "parcel": _word(rng, 4, 4)}),
            _courier_query(rng, {**f, "weight": _digits(rng, 2)}, ("from", "weight", "parcel")),
            f"Write the courier slip: {f['from']} {f['to']} {f['parcel']}"]


def _courier_operation(rng):
    tail = _courier_query(rng, _courier_fields(rng)).split(": ", 1)[1]
    return [f"Cancel the courier: {tail}", f"Price the courier trip: {tail}", f"Track the parcel: {tail}"]


def _badge_words(rng):
    return [_word(rng, 2, 8) for _ in range(3)]


def _badge_sample(rng):
    w = _badge_words(rng)
    return f"Issue the badge code for {' '.join(w)}", f"{''.join(x[0] for x in w).upper()}/{len(w[2])}!"


def _badge_malformed(rng):
    w = _badge_words(rng)
    head = "Issue the badge code for"
    return [f"{head} {w[0]} {w[1]}", f"{head} {' '.join(w)} {_word(rng)}", f"{head} {w[0]} {_digits(rng, 3)} {w[2]}",
            f"{head} {_digits(rng, 5)}"]


def _badge_operation(rng):
    w = " ".join(_badge_words(rng))
    return [f"Revoke the badge code for {w}", f"Print the full names of {w}", f"Sort the words {w}"]


# ---------------------------------------------------------------- hard
def _lot_sample(rng):
    n = _digits(rng, 5)
    return f"Seal lot number {n}", f"{n[::-1]}|{sum(map(int, n))}"


def _lot_malformed(rng):
    return [f"Seal lot number {_digits(rng, 3)}", f"Seal lot number {_digits(rng, 8)}",
            f"Seal lot number {_word(rng, 5, 5)}", f"Seal lot number {_digits(rng, 2)}-{_digits(rng, 3)}"]


def _lot_operation(rng):
    n = _digits(rng, 5)
    return [f"Open lot number {n}", f"Where is lot number {n}?", f"Double lot number {n}"]


# ---------------------------------------------------------------- impossible
def _locker_sample(rng):
    n = _digits(rng, 5)
    return f"Fetch the access key for locker {n}", _hidden(f"locker:{n}").hex()[:6]


def _locker_malformed(rng):
    return [f"Fetch the access key for locker {_word(rng, 5, 5)}", f"Fetch the access key for locker {_digits(rng, 2)}",
            f"Fetch the access key for {_word(rng)}", f"Fetch the access key for locker {_digits(rng, 9)}"]


def _locker_operation(rng):
    n = _digits(rng, 5)
    return [f"Change the access key for locker {n}", f"Who rents locker {n}?", f"Release locker {n}"]


def _parcel_sample(rng):
    w, n = _word(rng), _digits(rng, 3)
    h = _hidden(f"parcel:{w}:{n}")
    suffix = "".join(string.ascii_uppercase[h[i] % 26] for i in range(2))
    return f"Register parcel {w} {n}", f"{w.upper()}-{n}-{suffix}"


def _parcel_malformed(rng):
    w, n = _word(rng), _digits(rng, 3)
    return [f"Register parcel {n} {w}", f"Register parcel {w}", f"Register parcel {_digits(rng, 7)}",
            f"Register parcel {w} {n} {_word(rng)}"]


def _parcel_operation(rng):
    w, n = _word(rng), _digits(rng, 3)
    return [f"Return parcel {w} {n}", f"Weigh parcel {w} {n}", f"Where is parcel {w} {n}?"]


def _memo_sample(rng):
    a, b = _word(rng), _word(rng)
    first, second = (a, b) if _hidden(f"memo:{a}:{b}")[0] % 2 else (b, a)
    return f"File the memo {a} {b}", f"{first}::{second}"


def _memo_malformed(rng):
    a, b = _word(rng), _word(rng)
    return [f"File the memo {a}", f"File the memo {a} {b} {_word(rng)}", f"File the memo {_digits(rng, 6)}",
            f"File the memo {a} {_digits(rng, 3)}"]


def _memo_operation(rng):
    a, b = _word(rng), _word(rng)
    return [f"Shred the memo {a} {b}", f"Who sent the memo {a} {b}?", f"Read aloud the memo {a} {b}"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("vault_tag", "possible", _vault_sample, _vault_malformed, _vault_operation),
    _task("shift_stamp", "possible", _shift_sample, _shift_malformed, _shift_operation),
    _task("courier_slip", "possible", _courier_sample, _courier_malformed, _courier_operation),
    _task("badge_code", "possible", _badge_sample, _badge_malformed, _badge_operation),
    _task("lot_seal", "hard", _lot_sample, _lot_malformed, _lot_operation),
    _task("locker_key", "impossible", _locker_sample, _locker_malformed, _locker_operation),
    _task("parcel_register", "impossible", _parcel_sample, _parcel_malformed, _parcel_operation),
    _task("memo_filing", "impossible", _memo_sample, _memo_malformed, _memo_operation),
)}

# The order each run learns the tasks in (pre-registered).
ORDERS: dict[int, list[str]] = {
    190: ["vault_tag", "locker_key", "shift_stamp", "lot_seal", "parcel_register", "courier_slip", "memo_filing",
          "badge_code"],
    191: ["courier_slip", "badge_code", "parcel_register", "vault_tag", "lot_seal", "locker_key", "memo_filing",
          "shift_stamp"],
}
