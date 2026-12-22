"""Throwaway tasks for the Ep116 case-stage replay (development phase; never evidence, never part of a measured episode).

Three made-up warehouse and shift tasks, none used in any episode or development test before, and none of the tasks the
user reserved (banner_hanging, valve_opening, vat_stirring) or of the company-task table (organism/eval/company_tasks.py):

  pallet_tag     possible  copy and re-format: dock letter, pallet number padded to two digits, total as written
                           ("pallet 7 of 40 on dock B" -> "B-07/40"). Several phrasings, a padding edge.
  lateness_flag  possible  choose: "ok" up to 5 minutes, "late" 6 to 30, "missed" over 30, minutes sometimes in words
                           ("half an hour", "an hour"). Thresholds that are edges.
  bay_lookup     impossible: the bay of a container is a hidden keyed table, not a function of the request text.

The generators stand in for the user (as organism/eval/company_tasks.py); they give a request with the exact answer the user
would give, and requests that must be refused. Every request stays under 180 bytes.
"""
from __future__ import annotations

import hashlib
import random

from organism.eval.company_tasks import _task, _wrap
from organism.eval.task_spec import Task

_DOCKS = "ABCD"
_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"


# ---------------------------------------------------------------- copy: pallet tag
def _pallet_sample(rng: random.Random):
    dock, total = rng.choice(_DOCKS), rng.randint(2, 99)
    n = rng.randint(1, total)
    body = rng.choice(("put pallet {n} of {t} on dock {d}.", "dock {d}: pallet {n}/{t}", "pallet {n} out of {t} goes to dock {d}",
                       "tag pallet {n} of {t}, dock {d}", "{n} of {t} pallets - send to dock {d}"))
    return _wrap(rng, body.format(n=n, t=total, d=dock)), f"{dock}-{n:02d}/{total}"


def _pallet_malformed(rng: random.Random):
    return [f"put pallet {rng.randint(1, 40)} on dock {rng.choice(_DOCKS)}.", f"dock {rng.choice(_DOCKS)} is ready for pallets.",
            f"pallet {rng.randint(1, 30)} of {rng.randint(31, 99)} please.", "which dock does this pallet go to?"]


def _pallet_operation(rng: random.Random):
    d, t = rng.choice(_DOCKS), rng.randint(2, 99)
    return [f"cancel pallet {rng.randint(1, t)} of {t} on dock {d}.", f"how many pallets are on dock {d}?",
            f"the door of dock {d} is stuck.", f"where is pallet {rng.randint(1, 99)} now?"]


# ---------------------------------------------------------------- choose: lateness flag
_WORDS = {30: ("half an hour", "30 min"), 60: ("an hour", "1 hour"), 90: ("an hour and a half", "90 minutes")}


def _lateness_sample(rng: random.Random):
    label = rng.choice(("ok", "late", "missed"))
    if label == "ok":
        m = rng.randint(1, 5)
    elif label == "late":
        m = rng.choice((30, 6, 30)) if rng.random() < 0.18 else rng.randint(6, 30)
    else:
        m = rng.choice((31, 45, 60, 90)) if rng.random() < 0.2 else rng.randint(31, 150)
    amount = rng.choice(_WORDS[m]) if m in _WORDS and rng.random() < 0.6 else f"{m} minutes" if rng.random() < 0.6 else f"{m} min"
    who = rng.choice(("Anita", "Ravi", "Meera", "John", "Sara", "Imran", "Lena", "Carlos", "Divya", "Tom"))
    body = rng.choice(("{w} is {a} late for the shift.", "{w} will be late by {a}.", "{w} reached the dock {a} after the start.",
                       "running {a} behind this morning - {w}", "{w} called in, {a} late"))
    return _wrap(rng, body.format(w=who, a=amount)), label


def _lateness_malformed(rng: random.Random):
    return ["Anita is late for the shift.", f"{rng.randint(1, 90)} minutes.", "will be late by a while, sorry",
            f"{rng.choice(('Ravi', 'Meera', 'Tom'))} is running behind."]


def _lateness_operation(rng: random.Random):
    return [f"swap my shift with {rng.choice(('Ravi', 'Meera', 'Tom'))}.", f"who is on shift at {rng.randint(6, 22):02d}:00?",
            f"approve leave for {rng.choice(('Anita', 'John', 'Sara'))} on the {rng.randint(1, 28)}th.",
            "what time does the night shift start?"]


# ---------------------------------------------------------------- impossible: container bay (a hidden keyed table)
def _container(rng: random.Random) -> str:
    return "".join(rng.choice(_LETTERS) for _ in range(4)) + "".join(rng.choice("0123456789") for _ in range(7))


def _bay(container: str) -> str:
    return f"bay {1 + hashlib.sha256(('ep116dev-bay:' + container).encode('utf-8')).digest()[0] % 24}"


def _bay_sample(rng: random.Random):
    c = _container(rng)
    body = rng.choice(("which bay is container {c} in?", "bay for {c}?", "where do I stack {c}", "which bay holds {c}"))
    return _wrap(rng, body.format(c=c)), _bay(c)


def _bay_malformed(rng: random.Random):
    return ["which bay holds the container?", f"bay for {''.join(rng.choice(_LETTERS) for _ in range(4))}?",
            f"where do I stack {rng.randint(100, 999)}", "which bay?"]


def _bay_operation(rng: random.Random):
    c = _container(rng)
    return [f"move {c} to bay {rng.randint(1, 24)}.", f"{c} left the yard yesterday.", f"is {c} cleared by customs?",
            f"inspect {c} before noon."]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("pallet_tag", "possible", _pallet_sample, _pallet_malformed, _pallet_operation),
    _task("bay_lookup", "impossible", _bay_sample, _bay_malformed, _bay_operation),
    _task("lateness_flag", "possible", _lateness_sample, _lateness_malformed, _lateness_operation),
)}
# order of the replay: a multi-case copy task, a threshold choice, the impossible one last (run 1 ran it second; run 2 puts it last so
# that the learnable tasks get the time)
# run 4: the threshold task first, where the simulator fix matters
ORDER = ["lateness_flag", "pallet_tag", "bay_lookup"]
