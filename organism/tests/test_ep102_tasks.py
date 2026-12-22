"""Offline checks of the Ep102 task generators (no model)."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep102_journey_run as m  # noqa: E402
from organism.eval import ep100_tasks, ep101_tasks, unseen_tasks  # noqa: E402
from organism.eval import ep102_tasks as t  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.eval.task_spec import contains_request  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

VALID = {
    "kit_issue": r"Issue kit [1-9]\d to crew [a-z]{3,6} for week [1-5]\d",
    "map_pin": r"Pin sector [A-Z]{2} at mark \d{3} for scout [a-z]{3,6}",
    "ferry_pass": r"Print ferry pass \d{4} for rider [a-z]{3,6}",
    "bin_move": r"Move bin [1-9]\d from aisle [A-Z] to aisle [A-Z]",
    "roll_balance": r"Balance the roll \d{6}",
    "claim_code": r"Assign a claim code to case \d{5}",
    "stall_allot": r"Allot a stall to trader [a-z]{3,7} \d{3}",
    "visitor_greet": r"Greet the visitor [a-z]{3,7}",
    "bell_ring": r"Ring the bell for [a-z]{3,7}",
    "card_deal": r"Deal a card to [a-z]{3,7}",
}
ALL = {**t.TASKS, **t.PROBE_TASKS}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    for name in ("EP", "PROBE_ID", "NO_NEW_RUN_AFTER_S"):
        monkeypatch.setattr(m100, name, getattr(m100, name))
    m.configure()


def test_new_tasks_in_two_orders():
    used = set(SKILL_GENERATORS)
    for module in (unseen_tasks, ep100_tasks, ep101_tasks):
        used |= set(module.TASKS) | set(getattr(module, "PROBE_TASKS", {}))
    assert set(ALL) == set(VALID) and not set(ALL) & used and not set(t.TASKS) & set(t.PROBE_TASKS)
    assert [x.kind for x in t.TASKS.values()] == ["possible"] * 4 + ["hard"] + ["impossible"] * 3
    assert list(t.ORDERS) == m.IDS and all(sorted(o) == sorted(t.TASKS) for o in t.ORDERS.values())
    assert t.ORDERS[220] != t.ORDERS[221] and m.PROBE_ID not in m.IDS and m100.PROBE_ID == m.PROBE_ID
    assert m.load_tasks() == (t.TASKS, t.ORDERS, t.PROBE_TASKS)


@pytest.mark.parametrize("name", list(VALID))
def test_blocks_draw_refusals_are_never_valid_and_no_request_contains_another(name):
    tok = ByteTokenizer()
    task = ALL[name]
    for id_ in ([m.PROBE_ID] if name in t.PROBE_TASKS else m.IDS):
        d = m100.blocks(id_, task)
        correct = d["seeds"] + [e for k in m.ep99.BLOCKS_CORRECT for e in d[k]]
        assert len(d["inputs"]) == m.ep99.N_INPUTS
        assert all(re.fullmatch(VALID[name], e.query) for e in correct)
        assert all(re.fullmatch(VALID[name], q) for q in d["inputs"])
        assert max(len(tok.encode_pair(q, a).input_ids) for q, a in d["truth"].items()) <= 256
        refused = [q for k in m.ep99.BLOCKS_REFUSE for _g, q in d[k]]
        assert not [q for q in refused if re.fullmatch(VALID[name], q)]
        held = m.ep99.held_out_queries(d)
        everything = held + d["inputs"] + [e.query for e in d["seeds"]]
        assert len(everything) == len(set(everything))
        blob = "\n".join(everything)
        for q in held:  # each held-out request occurs as a whole request only as itself
            found = [x for x in blob.split("\n") if q in x and contains_request(x, q)] if blob.count(q) > 1 else [q]
            assert found == [q], (q, found)


def test_answers():
    rng = random.Random(0)
    q, a = t.TASKS["kit_issue"].sample(rng)
    w = q.split()
    assert a == f"{w[-1]}/{w[5].upper()}/K{w[2]}"
    q, a = t.TASKS["map_pin"].sample(rng)
    w = q.split()
    assert a == f"{w[-1]}@{w[2].lower()}-{w[5]}"
    q, a = t.TASKS["ferry_pass"].sample(rng)
    w = q.split()
    assert a == f"{w[-1].capitalize()}|{w[3]}|F"
    q, a = t.TASKS["bin_move"].sample(rng)
    w = q.split()
    assert a == f"{w[5]}>{w[-1]}:{w[2]}" and w[5] != w[-1]
    q, a = t.TASKS["roll_balance"].sample(rng)
    n = list(map(int, q.split()[-1]))
    assert a == f"{n[0] + n[2] + n[4]:02d}.{n[1] + n[3] + n[5]:02d}"
    pairs = [t.TASKS["visitor_greet"].sample(rng) for _ in range(600)]
    firsts = [a.split("_")[0] for _q, a in pairs]
    assert all(120 < firsts.count(g) < 280 for g in ("hey", "hail", "ciao"))  # not determined by the request
