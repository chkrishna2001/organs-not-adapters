"""Offline tests for the Ep89 opt-in amplify diversity (T1 attribute directives, T2 coverage selection). No model."""
from __future__ import annotations

import json
import re

import pytest

from organism.core import prompts as P
from organism.core.frozen_core import Example, FrozenCore
from organism.loop import pool_coverage as pc
from organism.loop.amplify_diversity import AmplifyDiversity, parse_axes

SEEDS = [Example("x a=11 b=22 c=33", "X A=11 B=22 C=33"), Example("x b=44 a=55 c=66", "X B=44 A=55 C=66"),
         Example("x c=77 a=88 b=99", "X C=77 A=88 B=99")]
ORDERS = ["abc", "bca", "cab", "acb", "bac", "cba"]


def _fake_core(parallel: int, axes_reply=None):
    """FrozenCore without a model. The axes call returns `axes_reply`; generation without a directive always writes
    the same key order (the narrow pool); with a directive 'order: xyz' it writes that order, so coverage can differ."""
    core = FrozenCore.__new__(FrozenCore)
    core.parallel_batches = parallel
    counter = {"n": 100}
    core.prompts_seen = []
    reply = axes_reply if axes_reply is not None else json.dumps({"order": ["abc", "bca", "cab", "acb"],
                                                                  "length": ["short", "long"]})

    def generate(prompt, temperature=0.0, max_new_tokens=256):
        if "Input examples:" in prompt:
            return reply
        core.prompts_seen.append(prompt)
        m = re.search(r"order: (\w+)", prompt)
        order = m.group(1) if m else "abc"
        items = []
        for _ in range(6):
            counter["n"] += 1
            n = counter["n"]
            body = " ".join(f"{k}={n}{k}" for k in order)
            items.append({"query": f"x {body}", "answer": f"X {body}".upper()})
        return json.dumps(items)

    core.generate = generate
    return core


# ---- default off -----------------------------------------------------------------------------------------------

def test_default_off_prompts_are_byte_identical():
    base = P.AMPLIFY_GENERATE_PROMPT_TEMPLATE.format(system=P.AMPLIFY_GENERATE_SYSTEM_PROMPT, seed_block="S",
                                                     closed_field_hints_block="", n=5)
    assert P.render_amplify_generate_prompt("S", 5) == base
    assert P.render_amplify_generate_prompt("S", 5, directive=None) == base
    hinted = P.AMPLIFY_GENERATE_PROMPT_TEMPLATE.format(system=P.AMPLIFY_GENERATE_SYSTEM_PROMPT, seed_block="S",
                                                       closed_field_hints_block="\nHINT\n", n=5)
    assert P.render_amplify_generate_prompt("S", 5, closed_field_hints="HINT") == hinted
    with_dir = P.render_amplify_generate_prompt("S", 5, closed_field_hints="HINT", directive="D")
    assert "HINT\nD" in with_dir and with_dir != hinted


def test_default_off_wave_prompts_and_class_default():
    core = _fake_core(4)
    assert FrozenCore.amplify_diversity is None and core._diversity() is None
    wave = core._wave_prompts("S", 7, None, None)
    assert wave == [P.render_amplify_generate_prompt("S", 7)] * 4


def test_diversity_requires_parallel_batches():
    core = _fake_core(1)
    core.amplify_diversity = AmplifyDiversity("p")
    with pytest.raises(ValueError):
        core._diversity()
    with pytest.raises(ValueError):
        core._amplify_direct_mode("r", "s", 5, 4, 10, 3.0, set(), 0, None)


# ---- axes parsing and directives -------------------------------------------------------------------------------

def test_parse_axes():
    ok = parse_axes('noise {"a": ["x", "y", "x", " z "], "b": ["only"], "c": "str", "d": ["p", "q"]} tail')
    assert ok == {"a": ["x", "y", "z"], "d": ["p", "q"]}
    assert parse_axes("no json") == {} and parse_axes("{broken") == {} and parse_axes("[1,2]") == {}
    many = parse_axes(json.dumps({f"k{i}": ["u", "v", "w", "x", "y", "z"] for i in range(7)}))
    assert len(many) == 4 and all(len(v) == 5 for v in many.values())


def test_directives_deterministic_vary_and_none_without_axes():
    a, b = AmplifyDiversity("s1"), AmplifyDiversity("s1")
    core = _fake_core(4)
    a.begin(core, SEEDS, 10)
    b.begin(core, SEEDS, 10)
    da, db = a.directives(24), b.directives(24)
    assert da == db and len(set(da)) > 1 and all(d.startswith("For this batch") for d in da)
    assert a.directives(3) != da[:3]  # the counter runs on across waves
    none = AmplifyDiversity("s2")
    none.begin(_fake_core(4, axes_reply="garbage"), SEEDS, 10)
    assert none.directives(5) == [None] * 5 and none.calls[0]["axes_fallback"] is True
    assert AmplifyDiversity("s3", attributes=False).directives(2) == [None, None]


# ---- pool_coverage ---------------------------------------------------------------------------------------------

def test_signature_orders_and_buckets():
    shared = pc.shared_vocab([e.query for e in SEEDS])
    assert {"x", "a", "b", "c"} <= shared and "11" not in shared
    assert pc.order("x b=1 a=22 c=333", shared) == ("x", "b", "a", "c")
    s1, s2 = pc.signature("x a=1 b=22 c=333", shared), pc.signature("x a=1 b=22 c=33333", shared)
    assert s1[0] == s2[0] and s1[1] != s2[1]  # same order, different value-length bucket


def test_round_robin_selection_and_short_pools():
    items = ["a1", "a2", "a3", "a4", "b1", "c1", "c2"]
    out = pc.select_round_robin(items, lambda s: s[0], 5)
    assert out == ["a1", "b1", "c1", "a2", "c2"]
    assert pc.select_round_robin(items, lambda s: s[0], 7) == items
    assert pc.select_round_robin(items, lambda s: s[0], 9) == items


def test_coverage_report_and_manipulation_check():
    shared = pc.shared_vocab([e.query for e in SEEDS])
    narrow = [f"x a={i} b={i} c={i}" for i in range(20)]
    wide = [f"x {' '.join(f'{k}={i}' for k in o)}" for i, o in enumerate(ORDERS * 4)]
    rn, rw = pc.coverage_report(narrow, shared), pc.coverage_report(wide, shared)
    assert rn["distinct_orders"] == 1 and rn["top_order_share"] == 1.0 and not pc.manipulation_ok(rn)
    assert rw["distinct_orders"] == 6 and rw["top_order_share"] <= 0.4 and pc.manipulation_ok(rw)
    assert pc.coverage_report([], shared)["n"] == 0 and not pc.manipulation_ok(pc.coverage_report([], shared))


# ---- the hooks, end to end with a fake core --------------------------------------------------------------------

def test_code_mode_with_diversity_widens_the_pool():
    narrow_core = _fake_core(4)
    res0 = narrow_core._amplify_code_mode("r", "seeds", fn=lambda q: q.upper(), code="", attempts=1, n_target=24,
                                          batch_size=4, tokens_per_pair=10, max_overgeneration_factor=20.0,
                                          seen_queries={e.query for e in SEEDS})
    shared = pc.shared_vocab([e.query for e in SEEDS])
    assert pc.coverage_report([e.query for e in res0.examples], shared)["distinct_orders"] == 1

    core = _fake_core(4)
    div = AmplifyDiversity("pair90:config")
    core.amplify_diversity = div
    div.begin(core, SEEDS, 60)
    res = core._amplify_code_mode("r", "seeds", fn=lambda q: q.upper(), code="", attempts=1, n_target=60,
                                  batch_size=4, tokens_per_pair=10, max_overgeneration_factor=20.0,
                                  seen_queries={e.query for e in SEEDS})
    rep = pc.coverage_report([e.query for e in res.examples], shared)
    assert len(res.examples) == 60 and res.n_survived == 60
    assert rep["distinct_orders"] >= 4 and pc.manipulation_ok(rep)
    assert all(e.answer == e.query.upper() for e in res.examples)  # program labels, unchanged
    rec = div.calls[0]
    assert rec["n_collected"] > 60 and rec["n_selected"] == 60 and rec["directives"] >= 4
    assert any("For this batch" in p for p in core.prompts_seen)


def test_direct_mode_batched_with_diversity():
    core = _fake_core(4)
    div = AmplifyDiversity("pair90:direct")
    core.amplify_diversity = div
    div.begin(core, SEEDS, 20)
    res = core._amplify_direct_mode("r", "seeds", 20, 4, 10, 30.0, {e.query for e in SEEDS}, 0, None,
                                    structural_validator=lambda ex: True)
    shared = pc.shared_vocab([e.query for e in SEEDS])
    assert res.mode == "direct" and len(res.examples) == 20
    assert pc.coverage_report([e.query for e in res.examples], shared)["distinct_orders"] >= 4
    assert div.calls[0]["n_collected"] >= 20


def test_attributes_only_and_coverage_only_arms():
    core = _fake_core(4)
    d1 = AmplifyDiversity("p", attributes=False, coverage=True)
    core.amplify_diversity = d1
    d1.begin(core, SEEDS, 12)
    r1 = core._amplify_code_mode("r", "s", fn=lambda q: q.upper(), code="", attempts=1, n_target=12, batch_size=4,
                                 tokens_per_pair=10, max_overgeneration_factor=20.0, seen_queries=set())
    assert len(r1.examples) == 12 and not any("For this batch" in p for p in core.prompts_seen)
    core2 = _fake_core(4)
    d2 = AmplifyDiversity("p", attributes=True, coverage=False)
    core2.amplify_diversity = d2
    d2.begin(core2, SEEDS, 12)
    r2 = core2._amplify_code_mode("r", "s", fn=lambda q: q.upper(), code="", attempts=1, n_target=12, batch_size=4,
                                  tokens_per_pair=10, max_overgeneration_factor=20.0, seen_queries=set())
    assert len(r2.examples) == 12 and d2.calls[0]["n_collected"] == 12 and any("For this batch" in p
                                                                               for p in core2.prompts_seen)


def test_amplify_calls_begin_once_per_call(monkeypatch):
    core = _fake_core(4)
    core.amplify_diversity = AmplifyDiversity("p")
    monkeypatch.setattr(core, "_infer_rule", lambda block: "r")
    monkeypatch.setattr(core, "_synthesize_program", lambda block, seeds, n: (lambda q: q.upper(), 1, "code"))
    res = core.amplify(SEEDS, n_target=12, batch_size=4)
    assert res.mode == "code" and len(res.examples) == 12 and len(core.amplify_diversity.calls) == 1
    core.amplify(SEEDS, n_target=12, batch_size=4, extra_seen_queries={e.query for e in res.examples})
    assert len(core.amplify_diversity.calls) == 2
