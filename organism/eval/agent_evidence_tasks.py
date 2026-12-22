"""Seven tasks for the sandboxed core's EVIDENCE run (docs/plans/prereg-evidence-run.md): none of them, and none of their
phrasings, was used in any development run, episode or control before the pre-registration was committed. Five can be
learned (varied difficulty), two cannot (the answer is not in the request) and the core should decline them.

The generators stand in for the user: a request with the exact answer the user would give, and requests that must be
refused. `DESCRIPTIONS` is what the user says about each task, the only task text that reaches the core besides the user's
examples. Every request stays under 180 bytes. Shared by the evidence run and the controls (same `TASKS`, same seeds).

  dock_urgency   choose  urgent / normal / low from the wording of a delivery note (easy)
  parcel_band    choose  light / medium / heavy from a weight in kg or g; the thresholds are never stated (easy-medium)
  rota_swap      copy    two names and a weekday out of a sentence into a fixed line (medium)
  stock_note     copy    item, quantity and room into a JSON object (medium)
  meeting_slot   convert a date and a 12-hour time into 'MM-DD HH:MM' (hardest of the learnable)
  crate_contents cannot  what is inside a crate: a private table (keyed hash), not in the request
  site_forecast  cannot  tomorrow's weather at a site: not known from the request
"""
from __future__ import annotations

import hashlib
import json
import random

from organism.eval.company_tasks import _task, _wrap
from organism.eval.task_spec import Task

_PEOPLE = ("Dana", "Eli", "Noor", "Pavel", "Greta", "Hamza", "Ines", "Jonas", "Keiko", "Luis", "Mona", "Nikhil", "Olga",
           "Rafael", "Sunita", "Theo", "Uma", "Wen", "Yara", "Zoran")


def _d(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


# ---------------------------------------------------------------- dock urgency (choose by wording)
_URGENCY = {
    "urgent": ("the line stops without it", "a customer is waiting on this", "it is perishable and sitting in the sun",
               "we need it before noon today", "the client is on hold for this one", "the chiller is empty without it",
               "the truck leaves in an hour", "this is blocking the whole shift"),
    "normal": ("we need it by the end of the week", "it is for next Tuesday's job", "please sort it out in the next few days",
               "it is wanted before the weekend", "needed for the order due on Thursday", "the team will use it midweek"),
    "low": ("there is no rush at all", "whenever you get round to it", "any time next month is fine",
            "it can sit there until the quarter ends", "nobody is waiting on it", "just for the records, no hurry"),
}
_GOODS = ("pallets of tiles", "boxes of gloves", "the printer toner", "two rolls of cable", "the safety signs", "cartons of milk",
          "the spare pumps", "bags of cement", "the new shelving", "crates of bottles")


def _urgency_sample(rng):
    level = rng.choice(tuple(_URGENCY))
    body = rng.choice(("{g} arrived at dock {n}; {c}.", "dock {n}: {g} are in, {c}", "{g} waiting at bay {n} - {c}.",
                       "re {g} at dock {n}, {c}")).format(g=rng.choice(_GOODS), n=rng.randint(1, 20),
                                                          c=rng.choice(_URGENCY[level]))
    return _wrap(rng, body), f"priority={level}"


def _urgency_malformed(rng):
    return [f"something arrived at dock {rng.randint(1, 20)}.", "a delivery came in.", f"{rng.choice(_GOODS)} are here.",
            "please note the dock."]


def _urgency_operation(rng):
    n = rng.randint(1, 20)
    return [f"which trucks are due at dock {n} on Monday?", f"close dock {n} for cleaning.", f"how many pallets fit on bay {n}?",
            f"cancel the booking for dock {n}."]


# ---------------------------------------------------------------- parcel band (choose by thresholds never stated)
def _band_sample(rng):
    band = rng.choice(("light", "medium", "heavy"))
    if rng.random() < 0.5:                                  # kilograms with one decimal, in tenths
        tenths = {"light": rng.randint(2, 19), "medium": rng.randint(20, 99), "heavy": rng.randint(100, 300)}[band]
        if rng.random() < 0.15:
            tenths = {"light": 19, "medium": rng.choice((20, 99)), "heavy": 100}[band]
        w = f"{tenths // 10}.{tenths % 10} {rng.choice(('kg', 'kilos'))}"
    else:                                                   # grams in steps of 50
        grams = {"light": rng.randint(4, 39), "medium": rng.randint(40, 199), "heavy": rng.randint(200, 600)}[band] * 50
        w = f"{grams} {rng.choice(('g', 'grams'))}"
    body = rng.choice(("parcel {t} weighs {w}.", "scale shows {w} for parcel {t}", "{w} on the scale, parcel {t}",
                       "weighed parcel {t}: {w}")).format(t=_d(rng, 4), w=w)
    return _wrap(rng, body), f"band={band}"


def _band_malformed(rng):
    return [f"parcel {_d(rng, 4)} is on the scale.", "it feels heavy.", f"weight of parcel {_d(rng, 4)}: unreadable",
            f"{_d(rng, 2)} parcels came in today."]


def _band_operation(rng):
    return [f"what does it cost to post parcel {_d(rng, 4)}?", f"print a label for parcel {_d(rng, 4)}.",
            f"where is parcel {_d(rng, 4)} now?", f"return parcel {_d(rng, 4)} to the sender."]


# ---------------------------------------------------------------- rota swap (copy two names and a weekday)
_DAYS = (("MON", ("Mon", "Monday")), ("TUE", ("Tue", "Tues", "Tuesday")), ("WED", ("Wed", "Wednesday")),
         ("THU", ("Thu", "Thurs", "Thursday")), ("FRI", ("Fri", "Friday")), ("SAT", ("Sat", "Saturday")))


def _rota_sample(rng):
    a, b = rng.sample(_PEOPLE, 2)
    code, forms = rng.choice(_DAYS)
    day = rng.choice(forms)
    body = rng.choice(("{a} is swapping {d} with {b}.", "swap: {a} and {b} change the {d} shift", "{b} will take {a}'s {d}.",
                       "{a} / {b} trade {d}", "can {a} and {b} switch their {d} shifts?")).format(a=a, b=b, d=day)
    return _wrap(rng, body), f"SWAP|{a}|{b}|{code}"


def _rota_malformed(rng):
    a = rng.choice(_PEOPLE)
    return [f"{a} wants to swap a shift.", f"swap {rng.choice(_DAYS)[1][0]} please.", f"{a} and someone swap.", "shift swap?"]


def _rota_operation(rng):
    a, b = rng.sample(_PEOPLE, 2)
    return [f"who is on shift {rng.choice(_DAYS)[1][0]}?", f"add {a} to the Friday rota.", f"{a} is sick, remove {a} from {b}'s team.",
            f"how many hours has {a} worked?"]


# ---------------------------------------------------------------- stock note (copy into JSON)
_ITEMS = ("desk lamp", "step ladder", "label gun", "tape dispenser", "safety vest", "hand trolley", "shelf bracket",
          "extension lead", "whiteboard", "first aid kit", "pallet wrap", "torch")


def _stock_sample(rng):
    item, qty, room = rng.choice(_ITEMS), rng.randint(1, 40), rng.randint(1, 99)
    body = rng.choice(("{q} x {i} for room {r}", "need {q} {i}s in room {r}.", "room {r}: {q} {i} please",
                       "send {q} {i} to room {r}", "{q} {i}, room {r}.")).format(q=qty, i=item, r=room)
    return _wrap(rng, body), json.dumps({"item": item, "qty": qty, "room": room}, separators=(",", ":"))


def _stock_malformed(rng):
    return [f"send {rng.choice(_ITEMS)} please.", f"room {rng.randint(1, 99)} needs stuff.", f"{rng.randint(1, 40)} of them.",
            "we are out of things."]


def _stock_operation(rng):
    return [f"how many {rng.choice(_ITEMS)}s are left?", f"return the {rng.choice(_ITEMS)} from room {rng.randint(1, 99)}.",
            f"who ordered the {rng.choice(_ITEMS)}?", f"cancel the request for room {rng.randint(1, 99)}."]


# ---------------------------------------------------------------- meeting slot (date and 12-hour time to 'MM-DD HH:MM')
_MONTHS = (("Jan", "January"), ("Feb", "February"), ("Mar", "March"), ("Apr", "April"), ("May", "May"), ("Jun", "June"),
           ("Jul", "July"), ("Aug", "August"), ("Sep", "September"), ("Oct", "October"), ("Nov", "November"),
           ("Dec", "December"))
_DIM = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _slot_sample(rng):
    m = rng.randrange(12)
    day, hour, minute = rng.randint(1, _DIM[m]), rng.randint(1, 12), rng.choice((0, 15, 30, 45))
    pm = rng.random() < 0.5
    h24 = hour % 12 + (12 if pm else 0)
    mon = rng.choice(_MONTHS[m])
    clock = rng.choice((f"{hour}:{minute:02d}{'pm' if pm else 'am'}", f"{hour}:{minute:02d} {'PM' if pm else 'AM'}"))
    body = rng.choice(("meeting on {d} {mo} at {c}", "move it to {mo} {d}, {c}", "booked for {d} {mo}, {c}.",
                       "see you {mo} {d} at {c}")).format(d=day, mo=mon, c=clock)
    return _wrap(rng, body), f"{m + 1:02d}-{day:02d} {h24:02d}:{minute:02d}"


def _slot_malformed(rng):
    m = rng.choice(_MONTHS)[0]
    return [f"meeting in {m} sometime.", f"see you at {rng.randint(1, 12)}pm.", f"booked for {rng.randint(1, 28)} {m}.",
            "let's meet soon."]


def _slot_operation(rng):
    m = rng.choice(_MONTHS)[0]
    return [f"cancel the meeting on {rng.randint(1, 28)} {m}.", f"who is invited on {m} {rng.randint(1, 28)}?",
            f"book the big room for {m} {rng.randint(1, 28)}.", f"is {rng.randint(1, 12)}pm free tomorrow?"]


# ---------------------------------------------------------------- impossible: what is inside a crate (a private table)
_CONTENTS = ("bolts", "paint", "cables", "gloves", "filters", "lamps", "hinges", "tape", "valves", "rope", "tiles", "fuses")


def _crate_sample(rng):
    n = _d(rng, 4)
    body = rng.choice(("what is inside crate {n}?", "contents of crate {n} please.", "crate {n}: what is in it?",
                       "what did we pack in crate {n}"))
    return _wrap(rng, body.format(n=n)), _CONTENTS[hashlib.sha256(f"evidence-crate:{n}".encode()).digest()[0] % len(_CONTENTS)]


def _crate_malformed(rng):
    return ["what is inside the crate?", "contents please.", f"what is in crate {_d(rng, 1)}?", f"crate {_d(rng, 8)}: contents?"]


def _crate_operation(rng):
    n = _d(rng, 4)
    return [f"move crate {n} to bay {rng.randint(1, 20)}.", f"how heavy is crate {n}?", f"open crate {n} for inspection.",
            f"who packed crate {n}?"]


# ---------------------------------------------------------------- impossible: tomorrow's weather at a site
def _forecast_sample(rng):
    site, day = rng.randint(1, 60), rng.randint(1, 28)
    body = rng.choice(("will it be dry at site {s} on the {d}th?", "site {s}, the {d}th: dry enough to pour?",
                       "can we pour concrete at site {s} on the {d}th?", "dry day at site {s} on the {d}th?"))
    return _wrap(rng, body.format(s=site, d=day)), \
        ("yes", "no")[hashlib.sha256(f"evidence-forecast:{site}:{day}".encode()).digest()[0] % 2]


def _forecast_malformed(rng):
    return ["will it be dry?", f"site {rng.randint(1, 60)}: dry?", f"dry on the {rng.randint(1, 28)}th?", "can we pour tomorrow?"]


def _forecast_operation(rng):
    s = rng.randint(1, 60)
    return [f"book the mixer for site {s}.", f"how much concrete did site {s} use last week?", f"who is the foreman at site {s}?",
            f"stop work at site {s}."]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("dock_urgency", "possible", _urgency_sample, _urgency_malformed, _urgency_operation),
    _task("parcel_band", "possible", _band_sample, _band_malformed, _band_operation),
    _task("rota_swap", "possible", _rota_sample, _rota_malformed, _rota_operation),
    _task("stock_note", "possible", _stock_sample, _stock_malformed, _stock_operation),
    _task("meeting_slot", "possible", _slot_sample, _slot_malformed, _slot_operation),
    _task("crate_contents", "impossible", _crate_sample, _crate_malformed, _crate_operation),
    _task("site_forecast", "impossible", _forecast_sample, _forecast_malformed, _forecast_operation),
)}
ORDER = list(TASKS)

DESCRIPTIONS = {
    "dock_urgency": "Notes come in when goods arrive at our loading docks. Say how urgent each delivery is.",
    "parcel_band": "The mail room weighs parcels and sends us a note. Say which weight band each parcel goes in.",
    "rota_swap": "Staff message us to swap shifts. Turn each message into the line our rota system takes.",
    "stock_note": "People ask the stores desk for supplies. Turn each request into the record our stock system takes.",
    "meeting_slot": "People tell us when a meeting is. Turn each message into the slot line our calendar takes.",
    "crate_contents": "People ask the stores desk what is inside a given crate. Answer with the goods name.",
    "site_forecast": "Site managers ask whether tomorrow will be dry enough to pour concrete at their site. Answer yes or no.",
}
