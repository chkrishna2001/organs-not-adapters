"""Offline checks of the Ep103 task generators (no model)."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep103_journey_run as m  # noqa: E402
from organism.eval import ep100_tasks, ep101_tasks, ep102_tasks, unseen_tasks  # noqa: E402
from organism.eval import ep103_tasks as t  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.eval.task_spec import contains_request  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

VALID = {
    "tool_checkout": r"Check out tool \d{4} to fitter [a-z]{3,6}",
    "hive_record": r"Record [1-9]\d frames in hive [A-Z]{2} for week [1-5]\d",
    "shift_roster": r"Roster (welder|painter|glazier|mason|roofer) [a-z]{3,6} for shift [1-9]",
    "kennel_feed": r"Feed dog [a-z]{3,6} [1-9]\d\d grams at pen [1-9]\d",
    "drawer_cipher": r"Set a cipher for drawer \d{5}",
    "squad_mascot": r"Draw a mascot for squad [a-z]{3,7}",
    "seed_packet": r"Pack seed lot [1-9]\d\d for grower [a-z]{3,6}",
}
ALL = {**t.TASKS, **t.PROBE_TASKS}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    for name in ("EP", "PROBE_ID", "NO_NEW_RUN_AFTER_S"):
        monkeypatch.setattr(m100, name, getattr(m100, name))
    m.configure()


def test_new_tasks_in_two_orders():
    used = set(SKILL_GENERATORS)
    for module in (unseen_tasks, ep100_tasks, ep101_tasks, ep102_tasks):
        used |= set(module.TASKS) | set(getattr(module, "PROBE_TASKS", {}))
    assert set(ALL) == set(VALID) and not set(ALL) & used and not set(t.TASKS) & set(t.PROBE_TASKS)
    assert [x.kind for x in t.TASKS.values()] == ["possible"] * 4 + ["impossible"] * 2
    assert list(t.ORDERS) == m.IDS and all(sorted(o) == sorted(t.TASKS) for o in t.ORDERS.values())
    assert t.ORDERS[230] != t.ORDERS[231] and m.PROBE_ID not in m.IDS and m100.PROBE_ID == m.PROBE_ID
    assert all(t.TASKS[o[0]].kind == "possible" for o in t.ORDERS.values())
    assert m.load_tasks() == (t.TASKS, t.ORDERS, t.PROBE_TASKS) and len(t.PROBE_TASKS) == 1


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
    q, a = t.TASKS["tool_checkout"].sample(rng)
    w = q.split()
    assert a == f"{w[-1]}-T{w[3]}-OUT"
    q, a = t.TASKS["hive_record"].sample(rng)
    w = q.split()
    assert a == f"{w[5]}/W{w[-1]}/F{w[1]}"
    q, a = t.TASKS["shift_roster"].sample(rng)
    w = q.split()
    assert a == f"{w[-1]}{w[1][0].upper()}:{w[2]}"
    q, a = t.TASKS["kennel_feed"].sample(rng)
    w = q.split()
    assert a == f"P{w[-1]}={w[2]}({w[3]}g)"
    q, a = t.PROBE_TASKS["seed_packet"].sample(rng)
    w = q.split()
    assert a == f"{w[-1]}/{w[3]}/P"
    assert t.TASKS["drawer_cipher"].sample(random.Random(1)) == t.TASKS["drawer_cipher"].sample(random.Random(1))
    pairs = [t.TASKS["squad_mascot"].sample(rng) for _ in range(600)]
    firsts = [a.split("#")[0] for _q, a in pairs]
    assert all(120 < firsts.count(g) < 280 for g in ("otter", "lynx", "heron"))  # not determined by the request
