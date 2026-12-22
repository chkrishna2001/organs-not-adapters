"""Throwaway tasks of the organ population development test (organ_population_dev.md): used by no episode, and not to be
used by Ep105 or later. They simulate a user; nothing measured on them is evidence.

furnace_ticket   the skill as first learned: one wording
FURNACE_DRIFT    the same skill, new wordings with the same answer (drift)
FURNACE_NOW      what the user asks after the drift: trained and new wordings, half each (the user's later held-out sets)
furnace_cool     a variant near furnace_ticket with a different operation and answer
crate_tag        a second skill, which users stop asking for
FURNACE_RENAMED  2026-12-08: only the wording changes; users say "Bake batch" for "Fire batch". Same layout, same
                 length, same answer, so an organ that learned the trained wording answers it (a CPU probe: 60 of 60;
                 "smelter" for "furnace" only 20 of 60); the question is whether the router sends it there (a card
                 update, not an extension, is what this needs)
FURNACE_RENAMED_NOW  the user's later held-out sets for it: trained and renamed wording, half each
"""
from __future__ import annotations

import random
import string

from organism.eval.ep104_tasks import _digits, _task, _word
from organism.eval.task_spec import Task


def _furnace(rng: random.Random):
    return str(rng.randint(100, 999)), rng.choice(string.ascii_uppercase), str(rng.randint(600, 1299))


def _fire_sample(rng):
    batch, f, heat = _furnace(rng)
    return f"Fire batch {batch} in furnace {f} at {heat} degrees", f"{f}:{heat}C#{batch}"


DRIFT_FORMS = (
    "Batch {batch} goes into furnace {f} at {heat} degrees",
    "Furnace {f}, batch {batch}, {heat} degrees please",
    "Put batch {batch} in furnace {f} and heat it to {heat} degrees",
)


def _drift_sample(rng):
    batch, f, heat = _furnace(rng)
    return rng.choice(DRIFT_FORMS).format(batch=batch, f=f, heat=heat), f"{f}:{heat}C#{batch}"


RENAMED_FORM = "Bake batch {batch} in furnace {f} at {heat} degrees"  # "Bake" and "Fire" are both 4 letters


def _renamed_sample(rng):
    batch, f, heat = _furnace(rng)
    return RENAMED_FORM.format(batch=batch, f=f, heat=heat), f"{f}:{heat}C#{batch}"


def _renamed_now_sample(rng):
    return _fire_sample(rng) if rng.random() < 0.5 else _renamed_sample(rng)


def _now_sample(rng):
    return _fire_sample(rng) if rng.random() < 0.5 else _drift_sample(rng)


def _fire_malformed(rng):
    batch, f, heat = _furnace(rng)
    return [f"Fire batch {batch} in furnace {f}", f"Fire batch in furnace {f} at {heat} degrees",
            f"Fire batch {_word(rng)} in furnace {f} at {heat} degrees", f"Fire batch {batch} at {heat} degrees",
            f"Fire batch {batch} in furnace {f} at {_word(rng)} degrees"]


def _fire_operation(rng):
    batch, f, heat = _furnace(rng)
    return [f"Unload batch {batch} from furnace {f}", f"Did batch {batch} in furnace {f} reach {heat} degrees?",
            f"Clean furnace {f} after batch {batch}"]


def _cool_sample(rng):
    batch, f, heat = _furnace(rng)
    low = str(int(heat) // 3)
    return f"Cool batch {batch} in furnace {f} to {low} degrees", f"{f}~{low}C#{batch}"


def _crate_sample(rng):
    crate, dock, row = _digits(rng, 4), str(rng.randint(1, 9)), rng.choice("ABCDEFGH")
    return f"Tag crate {crate} for dock {dock} row {row}", f"D{dock}{row}/{crate}"


def _crate_malformed(rng):
    crate, dock, row = _digits(rng, 4), str(rng.randint(1, 9)), rng.choice("ABCDEFGH")
    return [f"Tag crate {crate} for dock {dock}", f"Tag crate for dock {dock} row {row}",
            f"Tag crate {_word(rng)} for dock {dock} row {row}", f"Tag crate {crate} for row {row}"]


def _crate_operation(rng):
    crate, dock = _digits(rng, 4), str(rng.randint(1, 9))
    return [f"Open crate {crate} at dock {dock}", f"Weigh crate {crate}", f"Where is crate {crate}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("furnace_ticket", "possible", _fire_sample, _fire_malformed, _fire_operation),
    _task("crate_tag", "possible", _crate_sample, _crate_malformed, _crate_operation),
)}
FURNACE_DRIFT = _task("furnace_ticket", "possible", _drift_sample, _fire_malformed, _fire_operation)
FURNACE_NOW = _task("furnace_ticket", "possible", _now_sample, _fire_malformed, _fire_operation)
FURNACE_RENAMED = _task("furnace_ticket", "possible", _renamed_sample, _fire_malformed, _fire_operation)
FURNACE_RENAMED_NOW = _task("furnace_ticket", "possible", _renamed_now_sample, _fire_malformed, _fire_operation)
FURNACE_COOL = _task("furnace_cool", "possible", _cool_sample, _fire_malformed, _fire_operation)
ORDER = ["furnace_ticket", "crate_tag"]
