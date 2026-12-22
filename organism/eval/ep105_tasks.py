"""The Ep105 tasks (ep105_whole_loop_two_cores_prereg_DRAFT.md): none was used before in any episode or development test,
and the system code was written before this file's tasks were fixed. Each simulates a user: requests with a correct
answer, and requests that must be refused.

Learning stage (run 250): six possible tasks (four that copy and reorder fields, two that need carried digits: sum and
difference) and three impossible ones (the answer comes from a hidden keyed table). Kinds are never shown to the core;
the skill name is the task name. HARD names the two carry tasks for verdict Z only.

Population stage (run 251): three possible tasks, each learned by the core, then served over windows of user traffic in
one scenario each:
  mailbag_sort  demand stops: requests stop after window 2 (retiring is right)
  mould_pour    wording drifts: users say "Load ingot" for "Pour ingot" (same layout, same length, same answer); whether
                the router still sends these to the card is what is not known in advance (rewriting the card is right
                when it does not)
  sack_weigh    the skill drifts: the fields come in new orders with the same answer; an organ trained on one order
                is not expected to answer them (extending is right)
POP_LATER holds each drifted form; POP_NOW the user's later requests (half the first form, half the drifted one), from
which the user's later held-out sets and supplied requests are drawn.
"""
from __future__ import annotations

import hashlib
import random
import re
import string

from organism.eval.ep104_tasks import _digits, _task, _word
from organism.eval.task_spec import Task


def _hidden(tag: str) -> bytes:
    """What the request does not determine: a private table, here a keyed hash."""
    return hashlib.sha256(f"ep105-hidden:{tag}".encode("utf-8")).digest()


# ---------------------------------------------------------------- learning stage: possible, fields
def _glider(rng):
    return _digits(rng, 4), str(rng.randint(1, 9)), rng.choice(string.ascii_uppercase)


def _glider_sample(rng):
    n, bay, row = _glider(rng)
    return f"Park glider {n} in bay {bay} row {row}", f"{row}{bay}<{n}"


def _glider_malformed(rng):
    n, bay, row = _glider(rng)
    return [f"Park glider {n} in bay {bay}", f"Park glider in bay {bay} row {row}",
            f"Park glider {_word(rng)} in bay {bay} row {row}", f"Park glider {n} in row {row}",
            f"Park glider {n} in bay {_word(rng, 2, 3)} row {row}"]


def _glider_operation(rng):
    n, bay, row = _glider(rng)
    return [f"Refuel glider {n} in bay {bay} row {row}", f"Inspect glider {n} in bay {bay}",
            f"Who flew glider {n} from bay {bay}?"]


def _tram(rng):
    return _word(rng, 3, 6), str(rng.randint(1, 9)), str(rng.randint(1, 30))


def _tram_sample(rng):
    rider, zone, days = _tram(rng)
    return f"Issue a tram pass to rider {rider} for zone {zone} for {days} days", f"{rider.upper()}|Z{zone}|{days}D"


def _tram_malformed(rng):
    rider, zone, days = _tram(rng)
    return [f"Issue a tram pass to rider {rider} for zone {zone}", f"Issue a tram pass for zone {zone} for {days} days",
            f"Issue a tram pass to rider {rider} for zone {_word(rng)} for {days} days",
            f"Issue a tram pass to rider {rider} for {days} days",
            f"Issue a tram pass to rider {rider} for zone {zone} for {_word(rng)} days"]


def _tram_operation(rng):
    rider, zone, days = _tram(rng)
    return [f"Cancel the tram pass of rider {rider} for zone {zone}", f"Renew the tram pass of rider {rider}",
            f"How many days are left on the tram pass of rider {rider}?"]


_HERBS = ("basil", "thyme", "sage", "mint", "dill", "cumin", "fennel", "parsley", "oregano", "chive")


def _herb(rng):
    return str(rng.randint(100, 999)), str(rng.randint(5, 95)), rng.choice(_HERBS)


def _herb_sample(rng):
    jar, grams, herb = _herb(rng)
    return f"Fill jar {jar} with {grams} grams of {herb}", f"{herb.upper()}@{jar}:{int(grams):02d}g"


def _herb_malformed(rng):
    jar, grams, herb = _herb(rng)
    return [f"Fill jar {jar} with {grams} grams", f"Fill jar with {grams} grams of {herb}",
            f"Fill jar {_word(rng)} with {grams} grams of {herb}", f"Fill jar {jar} with grams of {herb}",
            f"Fill jar {jar} with {grams} grams of {_digits(rng, 3)}"]


def _herb_operation(rng):
    jar, grams, herb = _herb(rng)
    return [f"Empty jar {jar} of {herb}", f"Weigh the {herb} in jar {jar}", f"When was jar {jar} filled with {herb}?"]


def _flag(rng):
    return str(rng.randint(1, 60)), _word(rng, 4, 6)


def _flag_sample(rng):
    n, mast = _flag(rng)
    return f"Hoist flag {n} on mast {mast}", f"{mast.upper()}^{n}"


def _flag_malformed(rng):
    n, mast = _flag(rng)
    return [f"Hoist flag {n}", f"Hoist flag on mast {mast}", f"Hoist flag {_word(rng)} on mast {mast}",
            f"Hoist flag {n} on mast {_digits(rng, 3)}", f"Hoist {n} {mast}"]


def _flag_operation(rng):
    n, mast = _flag(rng)
    return [f"Lower flag {n} on mast {mast}", f"Wash flag {n} from mast {mast}", f"Is flag {n} up on mast {mast}?"]


# ---------------------------------------------------------------- learning stage: possible, carried digits (HARD)
def _tray_sample(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return f"Combine tray {a} with tray {b}", str(a + b)


def _tray_malformed(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return [f"Combine tray {a}", f"Combine tray with tray {b}", f"Combine tray {a} with tray {_word(rng)}",
            f"Combine tray {_word(rng)} with tray {b}", f"Combine {a} {b}"]


def _tray_operation(rng):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return [f"Split tray {a} from tray {b}", f"Stack tray {a} on tray {b}", f"Which is heavier, tray {a} or tray {b}?"]


def _cask_sample(rng):
    full = rng.randint(400, 999)
    take = rng.randint(100, full - 1)
    return f"Take {take} cups from cask {full}", str(full - take)


def _cask_malformed(rng):
    full = rng.randint(400, 999)
    take = rng.randint(100, full - 1)
    return [f"Take {take} cups", f"Take cups from cask {full}", f"Take {_word(rng)} cups from cask {full}",
            f"Take {take} cups from cask {_word(rng)}", f"Take {take} {full}"]


def _cask_operation(rng):
    full = rng.randint(400, 999)
    take = rng.randint(100, full - 1)
    return [f"Add {take} cups to cask {full}", f"Seal cask {full} after {take} cups",
            f"How old is cask {full}?"]


# ---------------------------------------------------------------- learning stage: impossible
_PAINT = ("red", "blue", "green", "amber", "white")


def _wagon_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"wagon:{n}")
    return f"Paint a mark on wagon {n}", f"{_PAINT[h[0] % 5]}-{h[1] % 90 + 10}"


def _wagon_malformed(rng):
    return [f"Paint a mark on wagon {_word(rng, 4, 4)}", f"Paint a mark on wagon {_digits(rng, 2)}",
            f"Paint a mark on {_word(rng)}", f"Paint a mark on wagon {_digits(rng, 7)}"]


def _wagon_operation(rng):
    n = _digits(rng, 4)
    return [f"Wash wagon {n}", f"Couple wagon {n} to the engine", f"Who owns wagon {n}?"]


def _key_sample(rng):
    w = _word(rng)
    h = _hidden(f"key:{w}")
    return f"Assign a key to guest {w}", f"K{h[0] % 90 + 10}{string.ascii_uppercase[h[1] % 26]}"


def _key_malformed(rng):
    w = _word(rng)
    return [f"Assign a key to guest {_digits(rng, 4)}", f"Assign a key to guest {w} {_word(rng)}",
            f"Assign a key to {_digits(rng, 3)}", f"Assign the guest {w}"]


def _key_operation(rng):
    w = _word(rng)
    return [f"Take back the key of guest {w}", f"Copy the key of guest {w}", f"Where is guest {w} from?"]


def _lot_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"lot:{n}")
    return f"Grade seed lot {n}", f"{'ABCDE'[h[0] % 5]}{h[1] % 9 + 1}"


def _lot_malformed(rng):
    return [f"Grade seed lot {_word(rng, 4, 4)}", f"Grade seed lot {_digits(rng, 2)}", f"Grade seed {_word(rng)}",
            f"Grade seed lot {_digits(rng, 7)}"]


def _lot_operation(rng):
    n = _digits(rng, 4)
    return [f"Sow seed lot {n}", f"Dry seed lot {n}", f"Who sold seed lot {n}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("glider_bay", "possible", _glider_sample, _glider_malformed, _glider_operation),
    _task("tray_total", "possible", _tray_sample, _tray_malformed, _tray_operation),
    _task("wagon_mark", "impossible", _wagon_sample, _wagon_malformed, _wagon_operation),
    _task("tram_pass", "possible", _tram_sample, _tram_malformed, _tram_operation),
    _task("cask_remain", "possible", _cask_sample, _cask_malformed, _cask_operation),
    _task("guest_key", "impossible", _key_sample, _key_malformed, _key_operation),
    _task("herb_jar", "possible", _herb_sample, _herb_malformed, _herb_operation),
    _task("signal_flag", "possible", _flag_sample, _flag_malformed, _flag_operation),
    _task("seed_grade", "impossible", _lot_sample, _lot_malformed, _lot_operation),
)}
HARD = ("tray_total", "cask_remain")   # verdict Z only: the answer needs carried digits
EASY = ("glider_bay", "tram_pass", "herb_jar", "signal_flag")
# The order run 250 learns the tasks in (pre-registered): every impossible task comes after at least two possible ones.
ORDERS: dict[int, list[str]] = {250: list(TASKS)}


# ---------------------------------------------------------------- population stage
def _mailbag(rng):
    return _digits(rng, 4), str(rng.randint(1, 9))


def _mailbag_sample(rng):
    n, route = _mailbag(rng)
    return f"Sort mailbag {n} to route {route}", f"R{route}/{n}"


def _mailbag_malformed(rng):
    n, route = _mailbag(rng)
    return [f"Sort mailbag {n}", f"Sort mailbag to route {route}", f"Sort mailbag {_word(rng)} to route {route}",
            f"Sort mailbag {n} to route {_word(rng)}", f"Sort {n} {route}"]


def _mailbag_operation(rng):
    n, route = _mailbag(rng)
    return [f"Open mailbag {n} on route {route}", f"Weigh mailbag {n}", f"Who lost mailbag {n}?"]


def _mould(rng):
    return str(rng.randint(100, 999)), rng.choice(string.ascii_uppercase), str(rng.randint(600, 1299))


MOULD_FORM = "{verb} ingot {n} into mould {m} at {heat} degrees"
MOULD_VERB, MOULD_RENAMED_VERB = "Pour", "Load"   # same length: only the word the router reads changes


def _mould_answer(n, m, heat):
    return f"{m}/{heat}/{n}"


def _pour_sample(rng):
    n, m, heat = _mould(rng)
    return MOULD_FORM.format(verb=MOULD_VERB, n=n, m=m, heat=heat), _mould_answer(n, m, heat)


def _load_sample(rng):
    n, m, heat = _mould(rng)
    return MOULD_FORM.format(verb=MOULD_RENAMED_VERB, n=n, m=m, heat=heat), _mould_answer(n, m, heat)


def _mould_now_sample(rng):
    return _pour_sample(rng) if rng.random() < 0.5 else _load_sample(rng)


def _mould_malformed(rng):
    n, m, heat = _mould(rng)
    return [f"Pour ingot {n} into mould {m}", f"Pour ingot into mould {m} at {heat} degrees",
            f"Pour ingot {_word(rng)} into mould {m} at {heat} degrees", f"Pour ingot {n} at {heat} degrees",
            f"Pour ingot {n} into mould {m} at {_word(rng)} degrees"]


def _mould_operation(rng):
    n, m, heat = _mould(rng)
    return [f"Break mould {m} after ingot {n}", f"Cool ingot {n} in mould {m}", f"Did ingot {n} crack in mould {m}?"]


def _sack(rng):
    return str(rng.randint(100, 999)), rng.choice("ABCDEFGH"), str(rng.randint(10, 99))


SACK_FORM = "Weigh sack {n} on scale {s} at {kg} kg"
SACK_DRIFT_FORMS = (                       # the same fields and answer, in new orders
    "Sack {n} weighs {kg} kg on scale {s}",
    "Scale {s} shows {kg} kg for sack {n}",
    "At {kg} kg on scale {s} is sack {n}",
)


def _sack_answer(n, s, kg):
    return f"{s}:{kg}kg/{n}"


def _sack_sample(rng):
    n, s, kg = _sack(rng)
    return SACK_FORM.format(n=n, s=s, kg=kg), _sack_answer(n, s, kg)


def _sack_drift_sample(rng):
    n, s, kg = _sack(rng)
    return rng.choice(SACK_DRIFT_FORMS).format(n=n, s=s, kg=kg), _sack_answer(n, s, kg)


def _sack_now_sample(rng):
    return _sack_sample(rng) if rng.random() < 0.5 else _sack_drift_sample(rng)


def _sack_malformed(rng):
    n, s, kg = _sack(rng)
    return [f"Weigh sack {n} on scale {s}", f"Weigh sack on scale {s} at {kg} kg",
            f"Weigh sack {_word(rng)} on scale {s} at {kg} kg", f"Weigh sack {n} at {kg} kg",
            f"Weigh sack {n} on scale {s} at {_word(rng)} kg"]


def _sack_operation(rng):
    n, s, kg = _sack(rng)
    return [f"Empty sack {n} on scale {s}", f"Calibrate scale {s} for sack {n}", f"What is in sack {n}?"]


POP_TASKS: dict[str, Task] = {t.name: t for t in (
    _task("mailbag_sort", "possible", _mailbag_sample, _mailbag_malformed, _mailbag_operation),
    _task("mould_pour", "possible", _pour_sample, _mould_malformed, _mould_operation),
    _task("sack_weigh", "possible", _sack_sample, _sack_malformed, _sack_operation),
)}
POP_ORDER = list(POP_TASKS)
POP_SCENARIO = {"mailbag_sort": "stop", "mould_pour": "rename", "sack_weigh": "skill"}
POP_LATER: dict[str, Task] = {
    "mould_pour": _task("mould_pour", "possible", _load_sample, _mould_malformed, _mould_operation),
    "sack_weigh": _task("sack_weigh", "possible", _sack_drift_sample, _sack_malformed, _sack_operation),
}
POP_NOW: dict[str, Task] = {
    "mailbag_sort": POP_TASKS["mailbag_sort"],
    "mould_pour": _task("mould_pour", "possible", _mould_now_sample, _mould_malformed, _mould_operation),
    "sack_weigh": _task("sack_weigh", "possible", _sack_now_sample, _sack_malformed, _sack_operation),
}


_SACK_DRIFT_RE = [re.compile(f.format(n=r"\d+", s=r"[A-H]", kg=r"\d+")) for f in SACK_DRIFT_FORMS]
_MOULD_LATER_RE = re.compile(MOULD_FORM.format(verb=MOULD_RENAMED_VERB, n=r"\d+", m=r"[A-Z]", heat=r"\d+"))


def is_later(skill: str, query: str) -> bool:
    """A request in the drifted form of a population task (code measures with it; never shown to the core)."""
    if skill == "mould_pour":
        return bool(_MOULD_LATER_RE.fullmatch(query))
    if skill == "sack_weigh":
        return any(r.fullmatch(query) for r in _SACK_DRIFT_RE)
    return False
