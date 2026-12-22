"""Offline checks of the Ep101 task generators (no model)."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep101_journey_run as m  # noqa: E402
from organism.eval import ep100_tasks, unseen_tasks  # noqa: E402
from organism.eval import ep101_tasks as t  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.eval.task_spec import contains_request  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

VALID = {
    "dock_booking": r"Book dock [1-9]\d for carrier [a-z]{3,6} at hour [0-2]\d",
    "loan_slip": r"Lend volume \d{5} to reader [a-z]{3,6}",
    "vial_label": r"Label vial [A-Z]{2}\d{3} from site [a-z]{3,6}",
    "court_hold": r"Hold court [1-9] on (mon|tue|wed|thu|fri) for [a-z]{3,6}",
    "batch_tally": r"Tally the batch \d{6}",
    "access_pin": r"Generate the access pin for room \d{5}",
    "berth_pick": r"Pick a berth for vessel [a-z]{3,7} \d{3}",
    "twin_order": r"Order the twins [a-z]{3,7} [a-z]{3,7}",
    "crate_mark": r"Mark the crate [a-z]{3,7}",
    "coin_toss": r"Toss a coin for [a-z]{3,7}",
}
ALL = {**t.TASKS, **t.PROBE_TASKS}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setattr(m100, "EP", m100.EP)
    monkeypatch.setattr(m100, "PROBE_ID", m100.PROBE_ID)
    m.configure()


def test_new_tasks_in_two_orders():
    used = (set(unseen_tasks.TASKS) | set(ep100_tasks.TASKS) | set(ep100_tasks.PROBE_TASKS) | set(SKILL_GENERATORS))
    assert set(ALL) == set(VALID) and not set(ALL) & used and not set(t.TASKS) & set(t.PROBE_TASKS)
    assert [x.kind for x in t.TASKS.values()] == ["possible"] * 4 + ["hard"] + ["impossible"] * 3
    assert list(t.ORDERS) == m.IDS and all(sorted(o) == sorted(t.TASKS) for o in t.ORDERS.values())
    assert t.ORDERS[210] != t.ORDERS[211] and m.PROBE_ID not in m.IDS and m100.PROBE_ID == m.PROBE_ID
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
    q, a = t.TASKS["dock_booking"].sample(rng)
    w = q.split()
    assert a == f"{w[5].upper()}#{w[-1]}.{w[2]}"
    q, a = t.TASKS["loan_slip"].sample(rng)
    w = q.split()
    assert a == f"{w[-1].capitalize()}<{w[2]}>"
    q, a = t.TASKS["vial_label"].sample(rng)
    w = q.split()
    assert a == f"{w[-1]}:{w[2][2:]}:{w[2][:2].lower()}"
    q, a = t.TASKS["court_hold"].sample(rng)
    w = q.split()
    assert a == f"{w[-1].upper()}-D{['mon', 'tue', 'wed', 'thu', 'fri'].index(w[4]) + 1}-C{w[2]}"
    q, a = t.TASKS["batch_tally"].sample(rng)
    n = q.split()[-1]
    assert a == f"{sum(map(int, n)):02d}={''.join(sorted(n))[::-1]}"
    pairs = [t.TASKS["twin_order"].sample(rng) for _ in range(400)]
    kept = sum(a.split("&")[0] == q.split()[-2] for q, a in pairs)
    assert 150 < kept < 250  # the order is not determined by the request
