"""Throwaway tasks of the trial-tool development test (2026-12-07, trial_tool_dev.md): used by no episode, and not to be
used by Ep105 or later. They simulate a user; nothing measured on them is evidence. Tasks of different kinds, so
that the recipe the core writes can be compared across tasks: copying fields in a new order, a small sum, a fixed word
table, and (2026-12-08) harder computations over every digit or letter (see ORDER for which ones run)."""
from __future__ import annotations

import string

from organism.eval.ep104_tasks import _digits, _task, _word
from organism.eval.task_spec import Task


# copying: three fields in a new order
def _crate(rng):
    return _digits(rng, 4), rng.choice(string.ascii_uppercase), str(rng.randint(10, 99))


def _crate_sample(rng):
    n, dock, bay = _crate(rng)
    return f"Send crate {n} to dock {dock} bay {bay}", f"{dock}{bay}<{n}"


def _crate_malformed(rng):
    n, dock, bay = _crate(rng)
    return [f"Send crate {n} to dock {dock}", f"Send crate to dock {dock} bay {bay}",
            f"Send crate {_word(rng)} to dock {dock} bay {bay}", f"Send crate {n} to bay {bay}"]


def _crate_operation(rng):
    n, dock, bay = _crate(rng)
    return [f"Open crate {n} at dock {dock} bay {bay}", f"Weigh crate {n}", f"Where is crate {n}?"]


# a small sum: the last seat is the first seat plus the count minus one
def _seats(rng):
    count, first = rng.randint(2, 9), rng.randint(1, 40)
    return str(count), str(rng.randint(1, 30)), str(first)


def _seat_sample(rng):
    count, row, first = _seats(rng)
    return (f"Book {count} seats in row {row} from seat {first}",
            f"R{row}:{first}-{int(first) + int(count) - 1}")


def _seat_malformed(rng):
    count, row, first = _seats(rng)
    return [f"Book seats in row {row} from seat {first}", f"Book {count} seats from seat {first}",
            f"Book {count} seats in row {row}", f"Book {_word(rng)} seats in row {row} from seat {first}"]


def _seat_operation(rng):
    count, row, first = _seats(rng)
    return [f"Cancel {count} seats in row {row} from seat {first}", f"How many seats are in row {row}?",
            f"Move row {row} to seat {first}"]


# a fixed word table: the month's number, and the first three letters of the town in capitals
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")


def _tide(rng):
    return _word(rng, 4, 8).capitalize(), rng.randrange(12)


def _tide_sample(rng):
    town, m = _tide(rng)
    return f"Log the spring tide at {town} in {_MONTHS[m]}", f"{town[:3].upper()}/{m + 1:02d}"


def _tide_malformed(rng):
    town, m = _tide(rng)
    return [f"Log the spring tide at {town}", f"Log the spring tide in {_MONTHS[m]}",
            f"Log the spring tide at {town} in {_word(rng)}", f"Log the spring tide at in {_MONTHS[m]}"]


def _tide_operation(rng):
    town, m = _tide(rng)
    return [f"Forecast the spring tide at {town} in {_MONTHS[m]}", f"Delete the tide log of {town}",
            f"When is the spring tide at {town}?"]


# ---- candidate harder tasks (2026-12-08): computations over every character, for the size check
# (scripts/dev_trial_size_check.py); only those named in ORDER are run
def _sum(rng):
    return rng.randint(100, 999), rng.randint(100, 999)


def _sum_sample(rng):
    a, b = _sum(rng)
    return f"Add {a} and {b} to the stock count", str(a + b)


def _sum_malformed(rng):
    a, b = _sum(rng)
    return [f"Add {a} to the stock count", f"Add {a} and to the stock count", f"Add {_word(rng)} and {b} to the stock count",
            f"Add and {b} to the stock count"]


def _sum_operation(rng):
    a, b = _sum(rng)
    return [f"Subtract {a} from {b} in the stock count", f"Reset the stock count to {a}", "What is the stock count?"]


def _rev_sample(rng):
    w = _word(rng, 6, 9)
    return f"Write the shelf label {w} backwards", w[::-1]


def _rev_malformed(rng):
    return ["Write the shelf label backwards", f"Write the shelf label {_digits(rng, 6)} backwards",
            f"Write the shelf label {_word(rng, 6, 9)}", f"Write {_word(rng, 6, 9)} backwards"]


def _rev_operation(rng):
    w = _word(rng, 6, 9)
    return [f"Write the shelf label {w} in capitals", f"Delete the shelf label {w}", f"Print the shelf label {w} twice"]


def _sort_sample(rng):
    d = _digits(rng, 8)
    return f"Sort the tag digits {d}", "".join(sorted(d))


def _sort_malformed(rng):
    return ["Sort the tag digits", f"Sort the tag digits {_word(rng, 8, 8)}", f"Sort the tag {_digits(rng, 8)}",
            f"Sort digits {_digits(rng, 8)}"]


def _sort_operation(rng):
    d = _digits(rng, 8)
    return [f"Shuffle the tag digits {d}", f"Sum the tag digits {d}", f"Reverse the tag digits {d}"]


def _count_sample(rng):
    s = "".join(rng.choice("abcde") for _ in range(14))
    return f"Count the letter a in the batch code {s}", str(s.count("a"))


def _count_malformed(rng):
    s = "".join(rng.choice("abcde") for _ in range(14))
    return [f"Count the letter in the batch code {s}", f"Count the letter a in the batch code",
            f"Count the letter a in {s}", f"Count the letter 7 in the batch code {s}"]


def _count_operation(rng):
    s = "".join(rng.choice("abcde") for _ in range(14))
    return [f"Remove the letter a from the batch code {s}", f"Is the batch code {s} valid?", f"Copy the batch code {s}"]


def _pack(rng):
    return rng.randint(2, 9), rng.randint(100, 999)


def _pack_sample(rng):
    n, b = _pack(rng)
    return f"Pack {n} boxes of {b} bolts", str(n * b)


def _pack_malformed(rng):
    n, b = _pack(rng)
    return [f"Pack {n} boxes of bolts", f"Pack boxes of {b} bolts", f"Pack {_word(rng)} boxes of {b} bolts",
            f"Pack {n} boxes"]


def _pack_operation(rng):
    n, b = _pack(rng)
    return [f"Unpack {n} boxes of {b} bolts", f"Ship {n} boxes of {b} bolts", f"How many bolts are in box {n}?"]


TASKS: dict[str, Task] = {t.name: t for t in (
    _task("crate_dock", "possible", _crate_sample, _crate_malformed, _crate_operation),
    _task("seat_block", "possible", _seat_sample, _seat_malformed, _seat_operation),
    _task("tide_log", "possible", _tide_sample, _tide_malformed, _tide_operation),
    _task("stock_sum", "possible", _sum_sample, _sum_malformed, _sum_operation),
    _task("label_reverse", "possible", _rev_sample, _rev_malformed, _rev_operation),
    _task("tag_sort", "possible", _sort_sample, _sort_malformed, _sort_operation),
    _task("bolt_pack", "possible", _pack_sample, _pack_malformed, _pack_operation),
    _task("letter_tally", "possible", _count_sample, _count_malformed, _count_operation),
)}
# 2026-12-07 run: crate_dock, seat_block, tide_log. 2026-12-08 run (harder tasks, trial_tool_dev.md): two tasks a
# 0.83M organ fails on CPU (stock_sum 59/180, bolt_pack 18/180 unseen) and two the 7B learned at 1.2-1.9M on 2026-12-07,
# alternating, a hard one first so that its recipe cannot be a copy of an earlier skill's. label_reverse, tag_sort and
# letter_tally were checked and dropped: a 0.83M organ learns them (172-180 of 180).
HARD = ("stock_sum", "bolt_pack")
EASY = ("crate_dock", "tide_log")
ORDER = ["stock_sum", "crate_dock", "bolt_pack", "tide_log"]
