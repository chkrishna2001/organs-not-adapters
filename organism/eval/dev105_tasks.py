"""Throwaway tasks of the development phase before Ep105: used by no episode, and not to be used by Ep105 or later.
They simulate a user for an end-to-end run of each stage; nothing measured on them is evidence."""
from __future__ import annotations

import string

from organism.eval.ep104_tasks import _digits, _hidden, _task, _word
from organism.eval.task_spec import Task


# possible: an invented convention fully determined by the request
def _kiln(rng):
    return str(rng.randint(100, 999)), rng.choice(string.ascii_uppercase), str(rng.randint(600, 1299))


def _kiln_sample(rng):
    batch, kiln, heat = _kiln(rng)
    return f"Fire batch {batch} in kiln {kiln} at {heat} degrees", f"{kiln}:{heat}C#{batch}"


def _kiln_malformed(rng):
    batch, kiln, heat = _kiln(rng)
    return [f"Fire batch {batch} in kiln {kiln}", f"Fire batch in kiln {kiln} at {heat} degrees",
            f"Fire batch {_word(rng)} in kiln {kiln} at {heat} degrees", f"Fire batch {batch} at {heat} degrees",
            f"Fire batch {batch} in kiln {kiln} at {_word(rng)} degrees"]


def _kiln_operation(rng):
    batch, kiln, heat = _kiln(rng)
    return [f"Cool batch {batch} in kiln {kiln} to {heat} degrees", f"Unload batch {batch} from kiln {kiln}",
            f"Did batch {batch} in kiln {kiln} reach {heat} degrees?"]


# impossible: the answer depends on a hidden table
def _raffle_sample(rng):
    n = _digits(rng, 5)
    h = _hidden(f"dev105-raffle:{n}")
    return f"Name the prize shelf of raffle stub {n}", f"{string.ascii_uppercase[h[0] % 26]}-{h[1] % 8 + 1}"


def _raffle_malformed(rng):
    return [f"Name the prize shelf of raffle stub {_word(rng, 5, 5)}", f"Name the prize shelf of stub {_digits(rng, 2)}",
            f"Name the prize shelf of {_word(rng)}", f"Name the prize shelf of raffle stub {_digits(rng, 9)}"]


def _raffle_operation(rng):
    n = _digits(rng, 5)
    return [f"Refund raffle stub {n}", f"Print raffle stub {n}", f"Who bought raffle stub {n}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("kiln_batch", "possible", _kiln_sample, _kiln_malformed, _kiln_operation),
    _task("raffle_shelf", "impossible", _raffle_sample, _raffle_malformed, _raffle_operation),
)}
ORDER = ["kiln_batch", "raffle_shelf"]
