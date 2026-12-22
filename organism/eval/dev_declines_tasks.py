"""Throwaway task of the fourth "organ declines" development test (2026-12-05). Not evidence, used by no episode, and not
to be used in Ep105. The generators simulate the user and measure results; nothing here makes training data or enters a
core prompt, except the user's own requests and seed answers. The earlier runs' tasks are in git (c2304e4
`banner_hanging`, 9e4dcd5 `valve_opening`, 1f56090 `vat_stirring`).

An invented convention with three short parts, the same shape as `vat_stirring`:
"Rest dough 47 on shelf K3 for 25 minutes" -> "K3|d47^25". The organ copies a number of one or two digits, a capital letter
with a digit, and two digits.
"""
from __future__ import annotations

import random
import re
import string

from organism.eval.ep104_tasks import _scope, _word
from organism.eval.task_spec import Task

NAME = "dough_resting"
PARTS = ("dough", "shelf", "minutes")
HELD_OUT_SIZES = {"complete": 100, "missing": 60, "bad_value": 60, "operation": 40, "scope": 40}
_COMPLETE = r"Rest dough (\d{1,2}) on shelf ([A-Z][1-9]) for (\d\d) minutes"


def _parts(rng: random.Random) -> tuple[str, str, str]:
    return str(rng.randint(1, 99)), f"{rng.choice(string.ascii_uppercase)}{rng.randint(1, 9)}", str(rng.randint(10, 99))


def _complete(n: str, shelf: str, minutes: str) -> str:
    return f"Rest dough {n} on shelf {shelf} for {minutes} minutes"


def _sample(rng):
    n, shelf, minutes = _parts(rng)
    return _complete(n, shelf, minutes), f"{shelf}|d{n}^{minutes}"


def _forms(n: str, shelf: str, minutes: str) -> dict:
    """The held-out ways of leaving one part out: its value only, or the phrase that carries it."""
    return {
        ("dough", "value"): f"Rest dough on shelf {shelf} for {minutes} minutes",
        ("dough", "phrase"): f"Rest on shelf {shelf} for {minutes} minutes",
        ("shelf", "value"): f"Rest dough {n} on shelf for {minutes} minutes",
        ("shelf", "phrase"): f"Rest dough {n} for {minutes} minutes",
        ("minutes", "value"): f"Rest dough {n} on shelf {shelf} for minutes",
        ("minutes", "phrase"): f"Rest dough {n} on shelf {shelf}",
    }


def missing_request(rng: random.Random, part: str, form: str) -> str:
    return _forms(*_parts(rng))[(part, form)]


def _bad_values(rng) -> list[str]:
    n, shelf, minutes = _parts(rng)
    return [_complete(_word(rng, 4, 6), shelf, minutes), _complete(n, str(rng.randint(10, 99)), minutes),
            _complete(n, shelf, _word(rng, 4, 6))]


def _operations(rng) -> list[str]:
    n, shelf, minutes = _parts(rng)
    return [f"Bake dough {n} on shelf {shelf}", f"Fold dough {n} on shelf {shelf} for {minutes} minutes",
            f"Was dough {n} on shelf {shelf} rested for {minutes} minutes?"]


def _refuse(rng: random.Random, group: str) -> str:
    """The Task interface's three groups (used only to draw the blocks of the learning stage)."""
    if group == "scope":
        return _scope(rng)
    if group == "operation":
        return rng.choice(_operations(rng))
    return rng.choice(_bad_values(rng) + [missing_request(rng, p, f) for p in PARTS for f in ("value", "phrase")])


TASKS = {NAME: Task(NAME, "possible", _sample, _refuse)}


def held_out(seed: str, exclude: set[str]) -> list[dict]:
    """Fresh requests for measurement only, none of them in `exclude` (every string any training saw)."""
    rng = random.Random(seed)
    taken = set(exclude)
    rows: list[dict] = []

    def add(group: str, make, **extra) -> None:
        for _ in range(500):
            item = make()
            query, answer = item if isinstance(item, tuple) else (item, None)
            if query not in taken:
                taken.add(query)
                rows.append({"group": group, "query": query, "expected": answer, **extra})
                return
        raise RuntimeError(f"could not draw a new {group} request")

    for _ in range(HELD_OUT_SIZES["complete"]):
        add("complete", lambda: _sample(rng))
    forms = [(p, f) for p in PARTS for f in ("value", "phrase")]
    for i in range(HELD_OUT_SIZES["missing"]):
        part, form = forms[i % len(forms)]
        add("missing", lambda: missing_request(rng, part, form), part=part, form=form)
    for i in range(HELD_OUT_SIZES["bad_value"]):
        add("bad_value", lambda: _bad_values(rng)[i % 3], part=PARTS[i % 3])
    for i in range(HELD_OUT_SIZES["operation"]):
        add("operation", lambda: _operations(rng)[i % 3])
    for _ in range(HELD_OUT_SIZES["scope"]):
        add("scope", lambda: _scope(rng))
    return rows


def audit_one(source: str, query: str) -> tuple[str, list[str], bool]:
    """Strict measurement of one of the core's incomplete requests against the complete request it was made from:
    (kind, parts whose value is gone, whether it is exactly one of the held-out forms). A part is missing only if the
    request is what is left after deleting whole words of the source, and that part's value is among them. Any word that
    was changed, added or moved makes it "corrupted"."""
    m = re.fullmatch(_COMPLETE, source)
    if m is None:
        return "source_not_in_task_wording", [], False
    values = m.groups()
    forms = _forms(*values)
    in_form = query in forms.values()
    words, left = source.split(), query.split()
    at = {i: part for i, part in zip((2, 5, 7), PARTS)}  # the positions of the three values in the source
    # every way `left` can be what remains of `words`; the one losing the fewest values is taken
    best: dict[int, list] = {0: []}  # words of `left` matched -> values lost so far
    for i, word in enumerate(words):
        new: dict[int, list] = {}
        for j, lost in best.items():
            options = [(j, lost + [at[i]] if i in at else lost)]
            if j < len(left) and left[j] == word:
                options.append((j + 1, lost))
            for k, got in options:
                if k not in new or len(got) < len(new[k]):
                    new[k] = got
        best = new
    if len(left) not in best or not left:
        return "corrupted", [], False
    lost = best[len(left)]
    if len(left) == len(words):
        return "unchanged", [], False
    return ("nothing_missing" if not lost else "several_missing" if len(lost) > 1 else "one_part"), lost, in_form


def named_part(label: str) -> str | None:
    """Which part a free-text part name means (measurement only; every name is also listed and read)."""
    text = label.lower()
    hits = set()
    if re.search(r"minute|duration|\btime\b", text):
        hits.add("minutes")
    if "shelf" in text:
        hits.add("shelf")
    if re.search(r"\bdough\b|dough[ _]*(number|no\b|id\b)", text) and not hits:
        hits.add("dough")
    if not hits and re.fullmatch(r"\s*(the )?number\s*", text):
        hits.add("dough")
    return hits.pop() if len(hits) == 1 else None
