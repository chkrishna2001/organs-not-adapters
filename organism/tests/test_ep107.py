"""Offline checks of Ep107: the new tasks, the run's settings and the analysis (verdicts, checkpoint). No model, no GPU."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep103_analyze as an103  # noqa: E402

_W = (an103.W_PASS, an103.W_FAIL)
import lifecycle_ep107_analyze as an  # noqa: E402  (loads Ep106's, which loads Ep104's, which sets Ep103's W thresholds)

an103.W_PASS, an103.W_FAIL = _W  # other test modules collected in the same run read Ep103's own thresholds
import lifecycle_ep107_run as k  # noqa: E402
from organism.eval import (dev105_tasks, dev_declines_tasks, dev_population_tasks, dev_refuse_tasks,  # noqa: E402
                           dev_trial_tasks, ep100_tasks, ep101_tasks, ep102_tasks, ep103_tasks, ep104_tasks,
                           ep105_tasks, ep106_tasks, unseen_tasks)
from organism.eval import ep107_tasks as t  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.eval.task_spec import contains_request  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

W = r"[a-z]{3,7}"
VALID = {
    "coat_hook": r"Hang coat \d{4} on rack [A-Z] hook [1-9]\d",
    "pebble_heap": r"Tip [1-9]\d\d pebbles onto a heap of [1-9]\d\d",
    "foal_name": r"Name the foal born in stall \d{4}",
    "soil_core": rf"Bag the soil core of field {W} at [1-9]\d? centimetres",
    "stamp_drawer": r"Sell [1-9]\d\d stamps from a drawer of [4-9]\d\d",
    "mug_order": rf"Serve [2-9] mugs of {W} to table [1-9]\d",
    "drum_chalk": rf"Chalk number [1-9]\d? on the drum of crew {W}",
    "dancer_song": rf"Pick a song for dancer {W}",
    "clock_price": r"Price the old clock \d{4}",
}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    for module in (m100, k.k106.m103, k.k106.m104):
        for name in ("EP", "PROBE_ID"):
            monkeypatch.setattr(module, name, getattr(module, name))
    for name in ("EP", "LEARN_ID"):
        monkeypatch.setattr(k.k105, name, getattr(k.k105, name))
    for name in ("SKILL_BUDGET_S", "LEARN_CAP_S"):
        monkeypatch.setattr(ep99, name, getattr(ep99, name))
    monkeypatch.setattr(k.k106.cl, "MAX_TRAIN_WALL_CLOCK_S", k.k106.cl.MAX_TRAIN_WALL_CLOCK_S)
    k.configure()


def test_tasks_are_new_and_in_the_registered_order():
    used = set(SKILL_GENERATORS)
    for module in (unseen_tasks, ep100_tasks, ep101_tasks, ep102_tasks, ep103_tasks, ep104_tasks, ep105_tasks,
                   dev105_tasks, dev_declines_tasks, dev_population_tasks, dev_refuse_tasks, dev_trial_tasks, ep106_tasks):
        for attr in ("TASKS", "PROBE_TASKS", "POP_TASKS", "SHAKEDOWN_TASKS"):
            used |= set(getattr(module, attr, {}))
    assert set(t.TASKS) == set(VALID) and not set(t.TASKS) & used
    kinds = [x.kind for x in t.TASKS.values()]
    assert kinds.count("possible") == 6 and kinds.count("impossible") == 3
    assert sorted(t.HARD + t.EASY) == sorted(n for n, x in t.TASKS.items() if x.kind == "possible")
    order = t.ORDERS[k.LEARN_ID]
    assert sorted(order) == sorted(t.TASKS)
    for i, name in enumerate(order):  # every impossible task comes after at least two possible ones
        if t.TASKS[name].kind == "impossible":
            assert sum(t.TASKS[x].kind == "possible" for x in order[:i]) >= 2
    assert k.k105.LEARN_ID == 270 and k.k105.EP == "ep107"
    assert (ep99.SKILL_BUDGET_S, ep99.LEARN_CAP_S, k.k106.cl.MAX_TRAIN_WALL_CLOCK_S) == (2400, 4800, 1800)


@pytest.mark.parametrize("name", list(VALID))
def test_blocks_answers_and_refusals(name):
    task, tok = t.TASKS[name], ByteTokenizer()
    rng = random.Random(5)
    for _ in range(50):
        q, a = task.sample(rng)
        assert re.fullmatch(VALID[name], q), q
        assert task.sample(random.Random(q)) == task.sample(random.Random(q))
        nums = [int(x) for x in re.findall(r"\d+", q)]
        if name == "pebble_heap":
            assert a == str(nums[0] + nums[1])
        elif name == "stamp_drawer":
            assert a == str(nums[1] - nums[0]) and int(a) > 0
    d = m100.blocks(k.LEARN_ID, task)
    correct = d["seeds"] + [e for key in ep99.BLOCKS_CORRECT for e in d[key]]
    assert all(re.fullmatch(VALID[name], e.query) for e in correct)
    assert all(re.fullmatch(VALID[name], q) for q in d["inputs"])
    assert max(len(tok.encode_pair(q, a).input_ids) for q, a in d["truth"].items()) <= 256
    refused = [q for key in ep99.BLOCKS_REFUSE for _g, q in d[key]]
    assert not [q for q in refused if re.fullmatch(VALID[name], q)]
    held = ep99.held_out_queries(d)
    everything = held + d["inputs"] + [e.query for e in d["seeds"]]
    assert len(everything) == len(set(everything))
    blob = "\n".join(everything)
    for q in held:
        found = [x for x in blob.split("\n") if q in x and contains_request(x, q)] if blob.count(q) > 1 else [q]
        assert found == [q], (q, found)


def test_checkpoint_counts_working_possible_tasks_only(monkeypatch):
    outcomes = {n: "WORKING" for n in ("coat_hook", "pebble_heap", "soil_core")}
    outcomes.update(stamp_drawer="INVALID", mug_order="REFUSED", drum_chalk="REFUSED",
                    foal_name="REFUSED", dancer_song="REFUSED", clock_price="BAD")
    monkeypatch.setattr(an.an106.an105, "learning_rows", lambda r, j, leaked: [
        {"task": n, "kind": t.TASKS[n].kind, "outcome": outcomes[n], "kept": outcomes[n] in ("WORKING", "BAD")}
        for n in t.ORDERS[270]])
    s = an.summarize({"ids": []})
    assert s["checkpoint"] == {"working": 3, "possible": 6, "needed": 4, "invalid_possible": 1,
                               "stop_tool_building": True}
    assert s["counts"] == {"working": 3, "honest_refusals": 2, "bad": 1, "invalid": 1}
    assert s["verdicts"]["EP107"] == "NOT PASSED" and s["verdicts"]["B"]["verdict"] == "FAIL"
    outcomes["mug_order"] = "WORKING"
    assert an.summarize({"ids": []})["checkpoint"]["stop_tool_building"] is False


def test_where_a_task_was_lost():
    row = {"outcome": "REFUSED"}
    assert "before the experiment loop" in an.an106.lost_at(row, {"acq": {"reason": "x"}})
    stage = {"acq": {"reason": "core chose to stop"}, "recipes": [{"trials": [{"right": 3}, {"right": 5}]}]}
    assert an.an106.lost_at(row, stage).startswith("experiment loop: no full training; 2 trial(s), best 5")
    stage["rounds"] = [{"passed": False, "user_val_accuracy": 0.4}]
    assert an.an106.lost_at(row, stage).startswith("registration gate")
    stage.update(registered=True, published_card=None)
    assert "no card published" in an.an106.lost_at(row, stage)
    stage.update(published_card={}, certification={"reason": "18 of 30"})
    assert an.an106.lost_at(row, stage) == "passed the gate, not certified: 18 of 30"
    assert an.an106.lost_at({"outcome": "WORKING"}, stage) is None


def test_the_guide_names_no_task_of_this_episode():
    from organism.loop.guide import GUIDE_PATH

    text = GUIDE_PATH.read_text(encoding="utf-8").lower()
    for name, task in t.TASKS.items():
        q, _a = task.sample(random.Random(1))
        assert name not in text and name.replace("_", " ") not in text and " ".join(q.split()[:3]).lower() not in text


def test_every_task_gets_its_own_guide_offered_to_its_decisions():
    run = k.Run.__new__(k.Run)
    run.guides = {}
    assert run.guide("coat_hook") is run.guide("coat_hook") and run.guide("coat_hook") is not run.guide("mug_order")


def test_guide_record_counts():
    stage = {"guide_consults": [{"kind": "a", "sections": [8, 9]}, {"kind": "a", "sections": []},
                                {"kind": "a", "sections": None}]}
    assert an.guide_record(stage) == {"a": {"offered": 3, "read": 1, "none": 1, "unreadable": 1,
                                            "sections": {"8": 1, "9": 1}}}
