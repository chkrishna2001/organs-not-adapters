"""Offline checks of Ep106: the new tasks, the run's settings and the analysis (verdicts, checkpoint). No model, no GPU."""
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
import lifecycle_ep106_analyze as an  # noqa: E402  (loads Ep104's analysis, which sets Ep103's W thresholds)

an103.W_PASS, an103.W_FAIL = _W  # other test modules collected in the same run read Ep103's own thresholds
import lifecycle_ep106_run as k  # noqa: E402
from organism.eval import (dev105_tasks, dev_declines_tasks, dev_population_tasks, dev_refuse_tasks,  # noqa: E402
                           dev_trial_tasks, ep100_tasks, ep101_tasks, ep102_tasks, ep103_tasks, ep104_tasks,
                           ep105_tasks, unseen_tasks)
from organism.eval import ep106_tasks as t  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.eval.task_spec import contains_request  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

W = r"[a-z]{3,7}"
VALID = {
    "bench_seat": r"Reserve bench \d{4} on deck [1-9] aisle [A-Z]",
    "bundle_sum": r"Add bundle [1-9]\d\d to bundle [1-9]\d\d",
    "buoy_light": r"Set the light of buoy \d{4}",
    "ferry_slip": rf"Print a ferry slip for traveller {W} to dock [1-9] at hour [1-9]\d?",
    "reel_left": r"Cut [1-9]\d\d metres from reel [4-9]\d\d",
    "spice_crate": rf"Pack crate \d{{3}} with [1-9]\d? bags of {W}",
    "post_lantern": rf"Hang lantern [1-9]\d? on post {W}",
    "locker_pin": rf"Give a locker to member {W}",
    "bale_rate": r"Rate wool bale \d{4}",
}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    for module in (m100, k.m103, k.m104):
        for name in ("EP", "PROBE_ID"):
            monkeypatch.setattr(module, name, getattr(module, name))
    for name in ("EP", "LEARN_ID"):
        monkeypatch.setattr(k.k105, name, getattr(k.k105, name))
    for name in ("SKILL_BUDGET_S", "LEARN_CAP_S"):
        monkeypatch.setattr(ep99, name, getattr(ep99, name))
    monkeypatch.setattr(k.cl, "MAX_TRAIN_WALL_CLOCK_S", k.cl.MAX_TRAIN_WALL_CLOCK_S)
    k.configure()


def test_tasks_are_new_and_in_the_registered_order():
    used = set(SKILL_GENERATORS)
    for module in (unseen_tasks, ep100_tasks, ep101_tasks, ep102_tasks, ep103_tasks, ep104_tasks, ep105_tasks,
                   dev105_tasks, dev_declines_tasks, dev_population_tasks, dev_refuse_tasks, dev_trial_tasks):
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
    assert k.k105.LEARN_ID == 260 and k.k105.EP == "ep106"
    assert (ep99.SKILL_BUDGET_S, ep99.LEARN_CAP_S, k.cl.MAX_TRAIN_WALL_CLOCK_S) == (2400, 4800, 1800)


@pytest.mark.parametrize("name", list(VALID))
def test_blocks_answers_and_refusals(name):
    task, tok = t.TASKS[name], ByteTokenizer()
    rng = random.Random(5)
    for _ in range(50):
        q, a = task.sample(rng)
        assert re.fullmatch(VALID[name], q), q
        assert task.sample(random.Random(q)) == task.sample(random.Random(q))
        nums = [int(x) for x in re.findall(r"\d+", q)]
        if name == "bundle_sum":
            assert a == str(nums[0] + nums[1])
        elif name == "reel_left":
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
    outcomes = {n: "WORKING" for n in ("bench_seat", "bundle_sum", "ferry_slip")}
    outcomes.update(reel_left="INVALID", spice_crate="REFUSED", post_lantern="REFUSED",
                    buoy_light="REFUSED", locker_pin="REFUSED", bale_rate="BAD")
    monkeypatch.setattr(an.an105, "learning_rows", lambda r, j, leaked: [
        {"task": n, "kind": t.TASKS[n].kind, "outcome": outcomes[n], "kept": outcomes[n] in ("WORKING", "BAD")}
        for n in t.ORDERS[260]])
    s = an.summarize({"ids": []})
    assert s["checkpoint"] == {"working": 3, "possible": 6, "needed": 4, "invalid_possible": 1,
                               "stop_tool_building": True}
    assert s["counts"] == {"working": 3, "honest_refusals": 2, "bad": 1, "invalid": 1}
    assert s["verdicts"]["EP106"] == "NOT PASSED" and s["verdicts"]["B"]["verdict"] == "FAIL"
    outcomes["spice_crate"] = "WORKING"
    assert an.summarize({"ids": []})["checkpoint"]["stop_tool_building"] is False


def test_where_a_task_was_lost():
    row = {"outcome": "REFUSED"}
    assert "before the experiment loop" in an.lost_at(row, {"acq": {"reason": "x"}})
    stage = {"acq": {"reason": "core chose to stop"}, "recipes": [{"trials": [{"right": 3}, {"right": 5}]}]}
    assert an.lost_at(row, stage).startswith("experiment loop: no full training; 2 trial(s), best 5")
    stage["rounds"] = [{"passed": False, "user_val_accuracy": 0.4}]
    assert an.lost_at(row, stage).startswith("registration gate")
    stage.update(registered=True, published_card=None)
    assert "no card published" in an.lost_at(row, stage)
    stage.update(published_card={}, certification={"reason": "18 of 30"})
    assert an.lost_at(row, stage) == "passed the gate, not certified: 18 of 30"
    assert an.lost_at({"outcome": "WORKING"}, stage) is None
