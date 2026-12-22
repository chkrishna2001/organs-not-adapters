"""Offline tests for the Ep93 opt-in input supply (organism/loop/input_supply.py and its amplify() hook). No model."""
from __future__ import annotations

import random
import re

import pytest

from organism.core.frozen_core import Example, FrozenCore
from organism.eval.skills import SKILL_GENERATORS, config_format as true_cfg
from organism.loop.amplify_diversity import AmplifyDiversity
from organism.loop.input_supply import InputSupply
from organism.loop.value_fill import ValueFill

PHRASE = re.compile(r"Build a config block from: ([^\"\n]+)")


def pairs(n, seed):
    return [Example(q, a) for q, a in SKILL_GENERATORS["config_format"](n, random.Random(seed))]


SEEDS = pairs(5, 1)
POOL = pairs(60, 2)
INPUTS = [e.query for e in POOL]
TRUTH = {e.query: e.answer for e in POOL}


class FakeCore:
    """generate_many answers the check prompt: the true label at temperature 0, optionally a corrupted one when sampled."""
    def __init__(self, wrong=(), sampled_wrong=()):
        self.wrong, self.sampled_wrong, self.calls = set(wrong), set(sampled_wrong), []

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=256):
        self.calls.append(temperature)
        outs = []
        for p in prompts:
            q = "Build a config block from: " + PHRASE.findall(p)[-1].strip()
            a = true_cfg(PHRASE.findall(p)[-1].strip())
            if (q in self.wrong and temperature == 0.0) or (q in self.sampled_wrong and temperature > 0.0):
                a = "<bad>"
            outs.append(" " + a + " ")
        return outs


def prog(q):
    return true_cfg(q.split(": ", 1)[1])


def amp(sup, core, fn=None, sv=None, n=10, seen=None, fresh=True):
    sup.begin(fresh)
    return sup.amplify(core, "r", "seeds", fn, sv, "code" if fn else None, 1, n, set(seen or ()))


def test_dedup_order_and_take_skips_seen_and_consumed():
    sup = InputSupply(["a", "b", "a", "c", "d"])
    assert sup.inputs == ["a", "b", "c", "d"]
    sup.begin(True)
    assert sup._take(2, {"a"}) == ["b", "c"]
    assert sup._take(5, set()) == ["a", "d"]  # b, c consumed; a was only seen-skipped earlier
    sup.begin(False)
    assert sup._take(5, set()) == []  # a top-up never re-offers
    sup.begin(True)
    assert sup._take(2, set()) == ["a", "b"]  # a full regeneration starts over


def test_code_mode_labels_with_the_program_and_drops_unparseable_inputs():
    bad = "not a config query"
    sup = InputSupply([bad] + INPUTS[:12])
    res = amp(sup, FakeCore(), fn=lambda q: prog(q), n=10)
    assert res.mode == "code" and len(res.examples) == 10 and res.n_generated == 11  # bad dropped, 10 kept from 11 offered
    assert all(e.answer == TRUTH[e.query] for e in res.examples)
    assert [e.query for e in res.examples] == INPUTS[:10]
    log = sup.calls[0]
    assert log["filter"] == "program" and log["kept"] == 10 and log["exhausted"] is False
    assert log["labeled"][0] == [bad, None, False]


def test_direct_mode_structural_validator_filters_wrong_labels():
    sv = lambda ex: ex.answer == TRUTH[ex.query]
    core = FakeCore(wrong={INPUTS[1], INPUTS[3]})
    sup = InputSupply(INPUTS[:12])
    res = amp(sup, core, sv=sv, n=10)
    assert res.mode == "direct" and len(res.examples) == 10 and res.n_generated == 12
    assert INPUTS[1] not in {e.query for e in res.examples} and INPUTS[3] not in {e.query for e in res.examples}
    assert all(e.answer == TRUTH[e.query] for e in res.examples)  # labels are stripped
    assert sup.calls[0]["filter"] == "structural" and core.calls == [0.0, 0.0]  # a second chunk refills the 2 dropped


def test_direct_mode_without_validator_needs_sampled_agreement():
    core = FakeCore(sampled_wrong={INPUTS[0], INPUTS[2]})
    sup = InputSupply(INPUTS[:8])
    res = amp(sup, core, sv=None, n=6)
    assert core.calls == [0.0, 0.8, 0.0, 0.8] and sup.calls[0]["filter"] == "sampled_agreement"  # chunk of 6, then 2 more
    assert INPUTS[0] not in {e.query for e in res.examples} and len(res.examples) == 6


def test_exhaustion_and_no_invented_queries():
    sup = InputSupply(INPUTS[:7])
    res = amp(sup, FakeCore(), fn=prog, n=20)
    assert len(res.examples) == 7 and sup.calls[0]["exhausted"] is True
    assert {e.query for e in res.examples} <= set(INPUTS[:7])
    assert res.survival_rate == 1.0
    again = amp(sup, FakeCore(), fn=prog, n=20, fresh=False)
    assert again.examples == [] and again.survival_rate == 0.0


def test_seen_queries_are_not_offered():
    sup = InputSupply(INPUTS[:10])
    res = amp(sup, FakeCore(), fn=prog, n=10, seen={INPUTS[0], INPUTS[1]})
    assert {INPUTS[0], INPUTS[1]}.isdisjoint({e.query for e in res.examples}) and len(res.examples) == 8


# ---- the amplify() hook -------------------------------------------------------------------------------------------

def _core(monkeypatch, program=prog):
    core = FrozenCore.__new__(FrozenCore)
    core.parallel_batches = 4
    core.generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("amplify must not invent queries"))
    monkeypatch.setattr(core, "_infer_rule", lambda block: "r")
    monkeypatch.setattr(core, "_synthesize_program", lambda block, s, n: (program, 1, "code") if program else (None, 3, None))
    return core


def test_default_off_and_guards(monkeypatch):
    core = _core(monkeypatch)
    assert FrozenCore.amplify_input_supply is None and core._input_supply() is None
    core.amplify_input_supply = InputSupply(INPUTS)
    core.amplify_value_fill = ValueFill("p")
    with pytest.raises(ValueError):
        core._input_supply()
    core.amplify_value_fill = None
    core.amplify_diversity = AmplifyDiversity("p")
    with pytest.raises(ValueError):
        core._input_supply()


def test_hook_code_mode_end_to_end_with_topup_and_regeneration(monkeypatch):
    core = _core(monkeypatch)
    core.amplify_input_supply = sup = InputSupply(INPUTS[:30])
    first = core.amplify(SEEDS, n_target=10)
    assert first.mode == "code" and [e.query for e in first.examples] == INPUTS[:10]
    more = core.amplify(SEEDS, n_target=10, rule_override="r", extra_seen_queries={e.query for e in first.examples})
    assert [e.query for e in more.examples] == INPUTS[10:20] and sup.calls[1]["fresh"] is False
    fresh = core.amplify(SEEDS, n_target=10)
    assert [e.query for e in fresh.examples] == INPUTS[:10] and sup.calls[2]["fresh"] is True


def test_hook_direct_mode_uses_the_structural_validator(monkeypatch):
    core = _core(monkeypatch, program=None)
    core.generate_many = FakeCore().generate_many
    core.amplify_input_supply = InputSupply(INPUTS[:30])
    res = core.amplify(SEEDS, n_target=10)
    assert res.mode == "direct" and len(res.examples) == 10
    assert core.amplify_input_supply.calls[0]["filter"] == "structural"
    assert all(e.answer == TRUTH[e.query] for e in res.examples)
