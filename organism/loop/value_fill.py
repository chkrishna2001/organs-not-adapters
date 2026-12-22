"""Ep91 opt-in value-slot filling for FrozenCore.amplify() (ep91_value_fill_prereg_DRAFT.md). Default off.

Set `core.amplify_value_fill = ValueFill(seed=...)` to turn on. After `amplify()` has collected its survivors, every
survivor's `key=value` slots are refilled with fresh random strings whose length and character class are read off the
SEEDS only (the task generator is never used for the pool); the 7B's key order, wording and delimiters are kept.
Labels: code mode runs the validated program on the new query (exact); direct mode replaces the old value tokens in the
accepted answer with the new ones (valid because the transformation copies values). A skill whose seeds do not show
copied `key=value` slots (for example date_format) is left untouched.
Leave `core.amplify_value_fill = None` (the class default) and amplify() is exactly the pre-Ep91 behavior.
"""
from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass
from typing import Callable, Optional

KV = re.compile(r"(\w+)=(\w+)")
WORD = re.compile(r"\w+")
MAX_REDRAWS = 10
INVARIANCE_DRAWS = 3

_CLASSES = [
    ("a-z", string.ascii_lowercase),
    ("A-Z", string.ascii_uppercase),
    ("0-9", string.digits),
    ("a-z0-9", string.ascii_lowercase + string.digits),
    ("A-Za-z", string.ascii_letters),
    ("A-Za-z0-9", string.ascii_letters + string.digits),
]


@dataclass
class SlotSpec:
    keys: tuple
    min_len: int
    max_len: int
    char_class: str
    alphabet: str


def _pairs(query: str) -> Optional[list]:
    """The query's key=value pairs, or None if a key repeats."""
    pairs = KV.findall(query)
    keys = [k for k, _ in pairs]
    return pairs if len(set(keys)) == len(keys) else None


def _answer_has_each_once(answer: str, values: list) -> bool:
    words = WORD.findall(answer)
    return all(words.count(v) == 1 for v in values)


def detect_slots(seeds) -> tuple[Optional[SlotSpec], str]:
    """(SlotSpec, 'ok') or (None, reason). Seeds only."""
    key_sets, all_values = [], []
    for e in seeds:
        pairs = _pairs(e.query)
        if not pairs or len(pairs) < 2:
            return None, "no_slots: a seed query has fewer than 2 distinct key=value pairs"
        values = [v for _, v in pairs]
        if len(set(values)) != len(values):
            return None, "no_slots: values repeat inside a seed"
        if not _answer_has_each_once(e.answer, values):
            return None, "no_slots: a seed answer does not contain each value once as a whole token"
        key_sets.append(frozenset(k for k, _ in pairs))
        all_values.extend(values)
    if len(set(key_sets)) != 1:
        return None, "no_slots: seeds do not share the same key set"
    chars = set("".join(all_values))
    for name, alphabet in _CLASSES:
        if chars <= set(alphabet):
            char_class, alpha = name, alphabet
            break
    else:
        char_class, alpha = "observed", "".join(sorted(chars))
    first = _pairs(seeds[0].query)
    keys = tuple(k for k, _ in first)
    return SlotSpec(keys=keys, min_len=min(map(len, all_values)), max_len=max(map(len, all_values)),
                    char_class=char_class, alphabet=alpha), "ok"


def new_query(query: str, spec: SlotSpec, rng: random.Random) -> Optional[tuple[str, dict]]:
    """(query with fresh values, {old value: new value}) or None if the query does not have exactly the seed key set
    with pairwise distinct values."""
    pairs = _pairs(query)
    if not pairs or {k for k, _ in pairs} != set(spec.keys):
        return None
    olds = [v for _, v in pairs]
    if len(set(olds)) != len(olds):
        return None
    new: dict = {}
    for k, _ in pairs:
        for _ in range(100):
            v = "".join(rng.choice(spec.alphabet) for _ in range(rng.randint(spec.min_len, spec.max_len)))
            if v not in new.values() and v not in spec.keys:
                new[k] = v
                break
        else:
            return None
    mapping = {old: new[k] for k, old in pairs}
    return KV.sub(lambda m: f"{m.group(1)}={new[m.group(1)]}", query), mapping


def relabel_answer(answer: str, mapping: dict) -> Optional[str]:
    """`answer` with each old value (a whole \\w+ token occurring exactly once) replaced; None if one is not exactly once."""
    words = WORD.findall(answer)
    if not all(words.count(old) == 1 for old in mapping):
        return None
    return WORD.sub(lambda m: mapping.get(m.group(0), m.group(0)), answer)


class ValueFill:
    def __init__(self, seed: str):
        self.seed = str(seed)
        self.calls: list = []  # one record per amplify() call
        self._spec: Optional[SlotSpec] = None
        self._seeds: list = []
        self._cur: Optional[dict] = None

    def begin(self, seed_examples) -> None:
        self._seeds = list(seed_examples)
        self._spec, reason = detect_slots(self._seeds)
        s = self._spec
        self._cur = {"call": len(self.calls) + 1, "reason": reason, "slots": list(s.keys) if s else None,
                     "min_len": s.min_len if s else None, "max_len": s.max_len if s else None,
                     "char_class": s.char_class if s else None, "invariance": None, "disabled": None,
                     "n_in": 0, "n_out": 0, "n_dropped": 0, "redraws": 0, "mode": None}
        self.calls.append(self._cur)

    def _invariant(self, label_fn: Callable[[str], str]) -> bool:
        spec = self._spec
        for i, e in enumerate(self._seeds):
            rng = random.Random(f"{self.seed}:inv:{len(self.calls)}:{i}")
            for _ in range(INVARIANCE_DRAWS):
                nq = new_query(e.query, spec, rng)
                if nq is None:
                    return False
                q2, mapping = nq
                want = relabel_answer(e.answer, mapping)
                try:
                    got = label_fn(q2)
                except Exception:  # noqa: BLE001
                    return False
                if want is None or got != want:
                    return False
        return True

    def apply(self, survivors: list, label_fn: Optional[Callable[[str], str]], seen_queries: set) -> list:
        cur = self._cur
        if cur is None or self._spec is None:
            if cur is not None:
                cur.update(n_in=len(survivors), n_out=len(survivors), mode="code" if label_fn else "direct")
            return survivors
        cur["mode"] = "code" if label_fn is not None else "direct"
        cur["n_in"] = len(survivors)
        if label_fn is not None:
            ok = self._invariant(label_fn)
            cur["invariance"] = ok
            if not ok:
                cur["disabled"] = "invariance_failed"
                cur["n_out"] = len(survivors)
                return survivors
        out: list = []
        for idx, ex in enumerate(survivors):
            rng = random.Random(f"{self.seed}:{cur['call']}:{idx}")
            placed = None
            for attempt in range(MAX_REDRAWS + 1):
                nq = new_query(ex.query, self._spec, rng)
                if nq is None:
                    break
                q2, mapping = nq
                if q2 in seen_queries:
                    cur["redraws"] += 1
                    continue
                if label_fn is not None:
                    try:
                        a2 = label_fn(q2)
                    except Exception:  # noqa: BLE001
                        break
                else:
                    a2 = relabel_answer(ex.answer, mapping)
                if a2 is None:
                    break
                seen_queries.add(q2)
                placed = type(ex)(query=q2, answer=a2)
                break
            if placed is None:
                cur["n_dropped"] += 1
            else:
                out.append(placed)
        cur["n_out"] = len(out)
        return out
