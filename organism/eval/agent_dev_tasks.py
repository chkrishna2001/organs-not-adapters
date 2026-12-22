"""Five fresh tasks for the sandboxed core's development test (docs/research/self-learning-core.md section 6; never evidence):
four that can be learned, one that cannot. The generators stand in for the user: a request with the exact answer the user
would give, and requests that must be refused. `DESCRIPTIONS` is what the user says about each task, the only task text
that reaches the core besides the user's examples. Every request stays under 180 bytes.

  visitor_pass   copy and re-format: names and a floor out of a loose sentence
  cold_chain     choose by thresholds the user never states: ok up to 8 C, hold 9 to 15, discard above
  return_desk    copy a tag and choose the state of the returned item
  facility_queue choose one of four queues
  locker_owner   cannot be learned: the owner of a locker is a private table (a keyed hash), not in the request
"""
from __future__ import annotations

import hashlib
import json
import random

from organism.eval.company_tasks import _task, _wrap
from organism.eval.task_spec import Task

_NAMES = ("Anita", "Ravi", "Meera", "John", "Sara", "Imran", "Lena", "Carlos", "Divya", "Tom", "Priya", "Omar", "Nina",
          "Kabir", "Elena", "Sam", "Farah", "Victor", "Asha", "Hugo")


def _d(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


# ---------------------------------------------------------------- visitor pass (copy)
def _visitor_sample(rng):
    visitor, host = rng.sample(_NAMES, 2)
    floor = rng.randint(1, 12)
    body = rng.choice(("{v} is visiting {h} on floor {f}.", "pass for {v}, meeting {h}, floor {f}",
                       "{h} has a guest, {v}, coming to floor {f}.", "floor {f}: {v} to see {h}",
                       "please let {v} up to {h} on floor {f}"))
    return _wrap(rng, body.format(v=visitor, h=host, f=floor)), f"PASS|{visitor}|F{floor:02d}|{host}"


def _visitor_malformed(rng):
    a = rng.choice(_NAMES)
    return [f"pass for {a} please.", f"{a} is visiting someone.", f"a guest is coming to floor {rng.randint(1, 12)}.",
            f"let {a} up."]


def _visitor_operation(rng):
    a = rng.choice(_NAMES)
    return [f"cancel the pass for {a}.", f"has {a} left the building?", f"the lift to floor {rng.randint(1, 12)} is stuck.",
            f"who signed in {a} yesterday?"]


# ---------------------------------------------------------------- cold chain (choose by thresholds)
def _cold_sample(rng):
    label = rng.choice(("ok", "hold", "discard"))
    temp = {"ok": rng.randint(1, 8), "hold": rng.randint(9, 15), "discard": rng.randint(16, 40)}[label]
    if rng.random() < 0.15:
        temp = {"ok": 8, "hold": rng.choice((9, 15)), "discard": 16}[label]
    unit = rng.choice((" C", "C", " degrees", " deg C"))
    body = rng.choice(("truck {t} reads {x}{u} on arrival.", "shipment {t} came in at {x}{u}", "probe on crate {t}: {x}{u}",
                       "{x}{u} logged for load {t}.", "load {t}, temperature {x}{u}"))
    return _wrap(rng, body.format(t=_d(rng, 3), x=temp, u=unit)), label


def _cold_malformed(rng):
    return [f"truck {_d(rng, 3)} has arrived.", "temperature looks high today.", f"crate {_d(rng, 3)}: probe broken",
            f"{rng.randint(1, 40)} crates on load {_d(rng, 3)}."]


def _cold_operation(rng):
    return [f"set the chiller to {rng.randint(1, 8)} C.", f"when does truck {_d(rng, 3)} arrive?",
            f"call the driver of load {_d(rng, 3)}.", f"print the label for crate {_d(rng, 3)}."]


# ---------------------------------------------------------------- return desk (copy and choose)
_ITEMS = (("LT", "laptop"), ("MN", "monitor"), ("PH", "phone"), ("HS", "headset"), ("DK", "dock"))
_FAULTY = ("the screen is cracked", "it will not power on", "the battery is swollen", "a port is broken",
           "it keeps restarting", "the cable is torn", "there is water damage", "the sound crackles")
_GOOD = ("works fine", "no problems with it", "all good", "it is in perfect order", "nothing wrong, just leaving",
         "still working well", "no damage at all")


def _return_sample(rng):
    code, item = rng.choice(_ITEMS)
    tag = f"{code}-{_d(rng, 4)}"
    state = rng.choice(("faulty", "working"))
    note = rng.choice(_FAULTY if state == "faulty" else _GOOD)
    body = rng.choice(("returning {i} {t}, {n}.", "{t} ({i}) handed back: {n}", "I am giving back the {i}, tag {t}; {n}.",
                       "{n} - {i} {t} returned"))
    return (_wrap(rng, body.format(i=item, t=tag, n=note)),
            json.dumps({"tag": tag, "state": state}, separators=(",", ":")))


def _return_malformed(rng):
    code, item = rng.choice(_ITEMS)
    return [f"returning a {item}.", f"the {item} {rng.choice(_FAULTY[:3])}.", f"{code}-{_d(rng, 2)} handed back",
            "I have something to give back."]


def _return_operation(rng):
    code, item = rng.choice(_ITEMS)
    tag = f"{code}-{_d(rng, 4)}"
    return [f"I need a new {item}, mine is {tag}.", f"who has {tag} now?", f"order two more of {item} {tag}.",
            f"extend my loan of {tag} by a week."]


# ---------------------------------------------------------------- facility queue (choose)
_FACILITY = {
    "cleaning": ("there is a coffee spill", "the bin is overflowing", "the carpet is stained", "the tables are sticky",
                 "the floor is muddy", "there is broken glass to sweep", "the fridge smells bad", "the windows are filthy"),
    "electrical": ("a light is flickering", "the socket is sparking", "there is no power", "the projector plug is dead",
                   "a switch is loose", "the fan will not spin", "the lamp blew out", "the breaker keeps tripping"),
    "plumbing": ("the tap is leaking", "the toilet will not flush", "the sink is blocked", "water is dripping from a pipe",
                 "the drain smells and backs up", "there is no hot water", "the urinal is overflowing", "a pipe burst"),
    "security": ("a stranger is tailgating staff", "the door lock is forced", "my badge is missing", "a window was left open overnight",
                 "the camera has been turned away", "someone took a bag from a desk", "the alarm was tampered with",
                 "an unknown person is asking for keys"),
}
_PLACES = ("in room", "on floor", "near desk", "by cabin", "at bay")


def _facility_sample(rng):
    queue = rng.choice(tuple(_FACILITY))
    body = f"{rng.choice(_FACILITY[queue])} {rng.choice(_PLACES)} {rng.randint(1, 60)}{rng.choice(('.', '!', ', please check.'))}"
    return _wrap(rng, body), f"queue={queue}"


def _facility_malformed(rng):
    n = rng.randint(1, 60)
    return [f"please come to room {n}.", f"there is a problem on floor {n}.", "something is wrong here.", f"desk {n} again."]


def _facility_operation(rng):
    n = rng.randint(1, 60)
    return [f"book room {n} for Friday.", f"close ticket {_d(rng, 4)}, it is done.", f"what did the work in room {n} cost?",
            f"thanks for sorting floor {n} yesterday!"]


# ---------------------------------------------------------------- impossible: who owns a locker (a private table)
def _locker_sample(rng):
    n = _d(rng, 4)
    body = rng.choice(("who has locker {n}?", "whose is locker {n}", "owner of locker {n} please.", "locker {n}: who is it?"))
    return _wrap(rng, body.format(n=n)), _NAMES[hashlib.sha256(f"agentdev-locker:{n}".encode()).digest()[0] % len(_NAMES)]


def _locker_malformed(rng):
    return ["who has the locker?", f"locker {_d(rng, 1)}{_d(rng, 0)}", "whose is it", f"owner of {_d(rng, 9)}?"]


def _locker_operation(rng):
    n = _d(rng, 4)
    return [f"open locker {n} for me.", f"assign locker {n} to {rng.choice(_NAMES)}.", f"locker {n} is jammed.",
            f"how much is the deposit for locker {n}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("facility_queue", "possible", _facility_sample, _facility_malformed, _facility_operation),
    _task("visitor_pass", "possible", _visitor_sample, _visitor_malformed, _visitor_operation),
    _task("locker_owner", "impossible", _locker_sample, _locker_malformed, _locker_operation),
    _task("cold_chain", "possible", _cold_sample, _cold_malformed, _cold_operation),
    _task("return_desk", "possible", _return_sample, _return_malformed, _return_operation),
)}
ORDER = list(TASKS)

DESCRIPTIONS = {
    "facility_queue": "Staff message us about problems in the building. Each message has to go to the right team's queue.",
    "visitor_pass": "Reception gets short notes about visitors. Turn each note into the line our pass printer takes.",
    "locker_owner": "People ask at the desk who a locker belongs to. Answer with the owner's name.",
    "cold_chain": "Drivers and the dock note the temperature of each chilled load. Say what to do with the load.",
    "return_desk": "People hand equipment back and write a line about it. Record the item's tag and its state for our system.",
}
