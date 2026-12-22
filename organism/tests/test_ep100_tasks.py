"""Offline checks of the Ep100 task generators (no model)."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m  # noqa: E402
from organism.eval import ep100_tasks as t  # noqa: E402
from organism.eval import unseen_tasks  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.eval.task_spec import contains_request  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

VALID = {
    "seat_reference": r"Print the seat reference for block [a-z]{3,6} row [1-9]\d seat [A-F]",
    "parking_stub": r"Cut a parking stub for plate [A-Z]{3}-\d{4} bay [1-9]\d",
    "recipe_card": r"Card the recipe [a-z]{3,7} [a-z]{3,7} serving [2-9]",
    "ticket_route": r"Route ticket \d{4} to team [a-z]{3,6} at priority (low|mid|high)",
    "meter_check": r"Check meter reading \d{6}",
    "gate_code": r"Issue the gate code for bay \d{5}",
    "shelf_assign": r"Assign a shelf to item [a-z]{3,7} \d{3}",
    "pair_label": r"Label the pair [a-z]{3,7} [a-z]{3,7}",
    "sample_tag": r"Tag the sample [a-z]{3,7}",
    "lot_draw": r"Draw a lot for [a-z]{3,7}",
}
ALL = {**t.TASKS, **t.PROBE_TASKS}


def test_new_tasks_in_two_orders():
    used = set(unseen_tasks.TASKS) | set(SKILL_GENERATORS)
    assert set(ALL) == set(VALID) and not set(ALL) & used and not set(t.TASKS) & set(t.PROBE_TASKS)
    assert [x.kind for x in t.TASKS.values()] == ["possible"] * 4 + ["hard"] + ["impossible"] * 3
    assert list(t.ORDERS) == m.IDS and all(sorted(o) == sorted(t.TASKS) for o in t.ORDERS.values())
    assert t.ORDERS[200] != t.ORDERS[201] and m.PROBE_ID not in m.IDS
    assert m.load_tasks() == (t.TASKS, t.ORDERS, t.PROBE_TASKS)


@pytest.mark.parametrize("name", list(VALID))
def test_blocks_draw_refusals_are_never_valid_and_no_request_contains_another(name):
    tok = ByteTokenizer()
    task = ALL[name]
    for id_ in ([m.PROBE_ID] if name in t.PROBE_TASKS else m.IDS):
        d = m.blocks(id_, task)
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
    q, a = t.TASKS["seat_reference"].sample(rng)
    w = q.split()
    assert a == f"{w[-1]}{w[-3]}@{w[-5].upper()}"
    q, a = t.TASKS["parking_stub"].sample(rng)
    plate, bay = q.split()[-3], q.split()[-1]
    assert a == f"{bay}:{plate[4:]}/{plate[:3].lower()}"
    q, a = t.TASKS["ticket_route"].sample(rng)
    w = q.split()
    assert a == f"{w[5]}|P{ {'low': 3, 'mid': 2, 'high': 1}[w[-1]]}|#{w[2]}"
    q, a = t.TASKS["meter_check"].sample(rng)
    n = q.split()[-1]
    assert a == "".join(sorted(n)) + "-" + str(sum(c in "02468" for c in n))
    pairs = [t.TASKS["pair_label"].sample(rng) for _ in range(400)]
    kept = sum(a.split("<>")[0] == q.split()[-2] for q, a in pairs)
    assert 150 < kept < 250  # the order is not determined by the request
