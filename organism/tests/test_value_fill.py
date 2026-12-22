"""Offline tests for the Ep91 opt-in value-slot filling (organism/loop/value_fill.py and its amplify() hook). No model."""
from __future__ import annotations

import json
import random

import pytest

from organism.core.frozen_core import Example, FrozenCore
from organism.eval.skills import SKILL_GENERATORS, config_format as true_cfg
from organism.loop import value_fill as vfm
from organism.loop.amplify_diversity import AmplifyDiversity
from organism.loop.value_fill import ValueFill, detect_slots, new_query, relabel_answer

TEMPLATE = "Build a config block from: "


def cfg_seeds(n=5, seed=1):
    return [Example(q, a) for q, a in SKILL_GENERATORS["config_format"](n, random.Random(seed))]


def short_pool(n, seed=7):
    """What the 7B writes: mostly 2-letter values (answers via the true function)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        order = ["zog", "flim", "quib"]
        rng.shuffle(order)
        vals = rng.sample(["ab", "cd", "ef", "gh", "ij", "kl", "mn", "op", "qr", "st"], 3)
        phrase = " ".join(f"{k}={v}" for k, v in zip(order, vals))
        out.append(Example(TEMPLATE + phrase, true_cfg(phrase)))
    return out


def lens(examples):
    return [len(v) for e in examples for _, v in vfm.KV.findall(e.query)]


# ---- slot detection (seeds only) ----------------------------------------------------------------------------------

def test_detect_slots_config_seeds():
    spec, why = detect_slots(cfg_seeds())
    assert why == "ok" and set(spec.keys) == {"zog", "flim", "quib"} and spec.char_class == "a-z"
    assert 2 <= spec.min_len <= spec.max_len <= 5


def test_detect_slots_declines_other_skills_and_bad_seeds():
    date = [Example(q, a) for q, a in SKILL_GENERATORS["date_format"](5, random.Random(1))]
    assert detect_slots(date)[0] is None and detect_slots(date)[1].startswith("no_slots")
    seeds = cfg_seeds()
    dup = [Example(TEMPLATE + "zog=ab flim=ab quib=cd", "<zog=ab;flim=ab;quib=cd>")] + seeds[1:]
    assert detect_slots(dup)[0] is None
    missing = [Example(seeds[0].query, "<zog=?;flim=?;quib=?>")] + seeds[1:]
    assert detect_slots(missing)[0] is None
    other_keys = [Example(TEMPLATE + "a=xy b=zw", "<a=xy;b=zw>")] + seeds[1:]
    assert detect_slots(other_keys)[0] is None
    assert detect_slots([Example(TEMPLATE + "zog=ab", "<zog=ab>")])[0] is None  # needs >= 2 pairs


def test_char_class_inference():
    digits = [Example("set a=12 b=345", "a:12|b:345"), Example("set b=67 a=89", "a:89|b:67")]
    spec, _ = detect_slots(digits)
    assert spec.char_class == "0-9" and (spec.min_len, spec.max_len) == (2, 3)
    mixed = [Example("set a=Ab1 b=cd", "A=Ab1 B=cd"), Example("set b=Ef2 a=gh", "A=gh B=Ef2")]
    assert detect_slots(mixed)[0].char_class == "A-Za-z0-9"
    odd = [Example("set a=é1 b=zz", "A=é1 B=zz"), Example("set b=qq a=ñ2", "A=ñ2 B=qq")]
    spec, _ = detect_slots(odd)
    assert spec.char_class == "observed" and set(spec.alphabet) == set("é1zqñ2")


# ---- re-valuing ---------------------------------------------------------------------------------------------------

def test_new_query_keeps_structure_and_draws_in_profile():
    spec, _ = detect_slots(cfg_seeds())
    rng = random.Random(0)
    q = TEMPLATE + "flim=ab quib=cd zog=ef"
    for _ in range(50):
        q2, mapping = new_query(q, spec, rng)
        pairs = vfm.KV.findall(q2)
        assert [k for k, _ in pairs] == ["flim", "quib", "zog"] and q2.startswith(TEMPLATE)
        assert all(spec.min_len <= len(v) <= spec.max_len and set(v) <= set(spec.alphabet) for _, v in pairs)
        assert len({v for _, v in pairs}) == 3 and set(mapping) == {"ab", "cd", "ef"}


def test_new_query_rejects_malformed_queries():
    spec, _ = detect_slots(cfg_seeds())
    rng = random.Random(0)
    for bad in (TEMPLATE + "flim=poiuy zog=asdfg quib= hjk", TEMPLATE + "zog=ab flim=cd", TEMPLATE + "zog=ab flim=cd quib=ab",
                TEMPLATE + "zog=ab zog=cd quib=ef", "no pairs here"):
        assert new_query(bad, spec, rng) is None, bad


def test_relabel_matches_the_true_function():
    spec, _ = detect_slots(cfg_seeds())
    rng = random.Random(3)
    for ex in short_pool(60):
        q2, mapping = new_query(ex.query, spec, rng)
        assert relabel_answer(ex.answer, mapping) == true_cfg(q2.split(": ", 1)[1])
    assert relabel_answer("<zog=ab;flim=ab;quib=cd>", {"ab": "xy", "cd": "zz"}) is None  # 'ab' twice
    assert relabel_answer("<zog=ab;flim=cd;quib=ef>", {"qq": "xy"}) is None  # value absent


# ---- ValueFill.apply ----------------------------------------------------------------------------------------------

def test_apply_direct_mode_relabels_drops_malformed_and_widens_values():
    seeds = cfg_seeds()
    pool = short_pool(400) + [Example(TEMPLATE + "flim=poiuy zog=asdfg quib= hjk", "<?>"),
                              Example(TEMPLATE + "zog=ab flim=cd", "<zog=ab;flim=cd>")]
    assert max(lens(pool[:400])) == 2
    seen = {e.query for e in pool}
    vf = ValueFill("p110")
    vf.begin(seeds)
    out = vf.apply(pool, None, seen)
    rec = vf.calls[0]
    assert rec["mode"] == "direct" and rec["n_in"] == 402 and rec["n_dropped"] == 2 and rec["n_out"] == len(out) == 400
    assert all(e.answer == true_cfg(e.query.split(": ", 1)[1]) for e in out)
    assert len({e.query for e in out}) == 400 and all(e.query in seen for e in out)
    ls = lens(out)
    assert min(ls) >= 2 and max(ls) <= 5
    assert 0.35 <= sum(1 for x in ls if x >= 4) / len(ls) <= 0.65  # about half of the values are 4-5 letters
    again = ValueFill("p110")
    again.begin(seeds)
    out2 = again.apply(short_pool(400) + pool[400:], None, {e.query for e in pool})
    assert [e.query for e in out2] == [e.query for e in out]


def test_apply_code_mode_labels_with_the_program_and_checks_invariance():
    seeds = cfg_seeds()
    program = lambda q: true_cfg(q.split(": ", 1)[1])
    vf = ValueFill("p")
    vf.begin(seeds)
    out = vf.apply(short_pool(50), program, set())
    assert vf.calls[0]["invariance"] is True and vf.calls[0]["mode"] == "code" and len(out) == 50
    assert all(e.answer == program(e.query) for e in out)

    bad = ValueFill("p")
    bad.begin(seeds)
    pool = short_pool(20)
    same = bad.apply(pool, lambda q: q.upper(), set())  # a program that does not copy values through
    assert bad.calls[0]["invariance"] is False and bad.calls[0]["disabled"] == "invariance_failed" and same == pool

    raising = ValueFill("p")
    raising.begin(seeds)

    def boom(q):
        raise RuntimeError("x")
    assert raising.apply(pool, boom, set()) == pool and raising.calls[0]["disabled"] == "invariance_failed"


def test_apply_is_a_noop_without_slots_and_without_begin():
    date = [Example(q, a) for q, a in SKILL_GENERATORS["date_format"](5, random.Random(1))]
    vf = ValueFill("p")
    vf.begin(date)
    pool = [Example(q, a) for q, a in SKILL_GENERATORS["date_format"](30, random.Random(2))]
    assert vf.apply(pool, None, set()) is pool and vf.calls[0]["slots"] is None and vf.calls[0]["reason"].startswith("no_slots")
    assert ValueFill("p").apply(pool, None, set()) is pool  # begin never called


def test_duplicate_new_queries_are_redrawn_or_dropped():
    seeds = cfg_seeds()
    pool = short_pool(5)
    vf = ValueFill("p")
    vf.begin(seeds)
    spec = vf._spec
    rng = random.Random(f"{vf.seed}:{vf.calls[0]['call']}:0")
    first, _ = new_query(pool[0].query, spec, rng)  # what draw 0 for survivor 0 would be
    out = vf.apply(pool, None, {first})
    assert vf.calls[0]["redraws"] >= 1 and first not in [e.query for e in out] and len(out) == 5


# ---- the amplify() hook -------------------------------------------------------------------------------------------

def _fake_core(parallel=4):
    core = FrozenCore.__new__(FrozenCore)
    core.parallel_batches = parallel
    rng = random.Random(11)

    def generate(prompt, temperature=0.0, max_new_tokens=256):
        items = []
        for e in short_pool(6, seed=rng.randint(0, 10**6)):
            items.append({"query": e.query, "answer": e.answer})
        return json.dumps(items)

    core.generate = generate
    return core


def test_default_off_and_guards():
    core = _fake_core()
    assert FrozenCore.amplify_value_fill is None and core._value_fill() is None
    core.amplify_value_fill = ValueFill("p")
    core.amplify_diversity = AmplifyDiversity("p")
    with pytest.raises(ValueError):
        core._value_fill()
    core.amplify_diversity = None
    core.parallel_batches = 1
    with pytest.raises(ValueError):
        core._value_fill()
    with pytest.raises(ValueError):
        core._amplify_direct_mode("r", "s", 5, 4, 10, 3.0, set(), 0, None)


def test_amplify_code_mode_with_value_fill_end_to_end(monkeypatch):
    seeds = cfg_seeds()
    program = lambda q: true_cfg(q.split(": ", 1)[1])
    core = _fake_core()
    monkeypatch.setattr(core, "_infer_rule", lambda block: "r")
    monkeypatch.setattr(core, "_synthesize_program", lambda block, s, n: (program, 1, "code"))
    base = core.amplify(seeds, n_target=60, batch_size=4)
    assert base.mode == "code" and max(lens(base.examples)) == 2  # the narrow pool

    core.amplify_value_fill = ValueFill("p110")
    res = core.amplify(seeds, n_target=60, batch_size=4)
    rec = core.amplify_value_fill.calls[0]
    assert res.mode == "code" and rec["invariance"] is True and rec["n_out"] == len(res.examples) == res.n_survived
    assert max(lens(res.examples)) >= 4 and min(lens(res.examples)) >= 2
    assert all(e.answer == program(e.query) for e in res.examples)
    assert len({e.query for e in res.examples}) == len(res.examples) and not {e.query for e in seeds} & {e.query for e in res.examples}


def test_amplify_direct_mode_with_value_fill():
    seeds = cfg_seeds()
    core = _fake_core()
    vf = ValueFill("p")
    core.amplify_value_fill = vf
    vf.begin(seeds)
    res = core._amplify_direct_mode("r", "seeds", 40, 4, 10, 30.0, {e.query for e in seeds}, 0, None,
                                    structural_validator=lambda ex: True)
    assert res.mode == "direct" and len(res.examples) == 40 and vf.calls[0]["mode"] == "direct"
    assert max(lens(res.examples)) >= 4
    assert all(e.answer == true_cfg(e.query.split(": ", 1)[1]) for e in res.examples)


def test_date_format_amplify_is_untouched_by_value_fill(monkeypatch):
    date = [Example(q, a) for q, a in SKILL_GENERATORS["date_format"](5, random.Random(1))]
    pool_items = [{"query": q, "answer": a} for q, a in SKILL_GENERATORS["date_format"](24, random.Random(9))]
    core = FrozenCore.__new__(FrozenCore)
    core.parallel_batches = 4
    core.generate = lambda prompt, temperature=0.0, max_new_tokens=256: json.dumps(pool_items)
    monkeypatch.setattr(core, "_infer_rule", lambda block: "r")
    monkeypatch.setattr(core, "_synthesize_program", lambda block, s, n: (lambda q: "x", 1, "code"))
    core.amplify_value_fill = ValueFill("p")
    res = core.amplify(date, n_target=10, batch_size=4)
    rec = core.amplify_value_fill.calls[0]
    assert rec["slots"] is None and rec["n_in"] == rec["n_out"] == len(res.examples)
    assert {e.query for e in res.examples} <= {i["query"] for i in pool_items}
