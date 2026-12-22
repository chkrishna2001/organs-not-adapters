"""Offline tests for scripts/lifecycle_ep90_valuediag_run.py (no model, no GPU)."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep90_valuediag_run as m  # noqa: E402
import lifecycle_ep90_analyze as an  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS, config_format as true_cfg  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402


def test_replicates_fresh():
    used = (set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54))
            | set(range(60, 64)) | set(range(70, 74)) | set(range(80, 84)) | set(range(90, 94)) | {900})
    assert not used & set(m.REPLICATES) and m.REPLICATES == [100, 101, 102, 103]


def test_diag_items_deterministic_and_exclusive():
    seeds = m.ep86.seeds_for("config_format", 100)
    excl = {e.query for e in seeds}
    o20 = m.ep88.oracle_items("config_format", 100, excl)
    a = m.diag_items("config_format", 100, excl | {e.query for e in o20})
    b = m.diag_items("config_format", 100, excl | {e.query for e in o20})
    assert [e.query for e in a] == [e.query for e in b] and len(a) == m.N_DIAG and len({e.query for e in a}) == m.N_DIAG
    assert not {e.query for e in a} & (excl | {e.query for e in o20})


def _pool(n=40, seed="p"):
    return [(q, a) for q, a in SKILL_GENERATORS["config_format"](n, random.Random(seed))]


def test_recomb_items_use_pool_values_per_key_and_true_gold():
    pool = _pool()
    items, why = m.recomb_items(pool, 100, set())
    assert why is None and len(items) == m.N_RECOMB and len({e.query for e in items}) == m.N_RECOMB
    slot = {k: set() for k in an.CONFIG_KEYS}
    for q, _ in pool:
        for k, v in an.parse_config_query(q).items():
            slot[k].add(v)
    pool_q = {q for q, _ in pool}
    for e in items:
        d = an.parse_config_query(e.query)
        assert all(d[k] in slot[k] for k in an.CONFIG_KEYS) and e.query not in pool_q
        assert e.answer == true_cfg(e.query.split(": ", 1)[1])
    again, _ = m.recomb_items(pool, 100, set())
    assert [e.query for e in again] == [e.query for e in items]


def test_recomb_items_short_and_empty_pools():
    tiny = [("Build a config block from: zog=a flim=b quib=c", "<zog=a;flim=b;quib=c>")]
    items, why = m.recomb_items(tiny, 100, set())
    assert items == [] or len(items) < m.N_RECOMB
    assert why is not None
    none, why2 = m.recomb_items([("not a config query", "x")], 100, set())
    assert none == [] and "no values" in why2


def _base_gate(passed=True, val=1.0):
    def f(model, tokenizer, seeds, val_examples, device):
        return GateResult(passed=passed, seed_accuracy=1.0, val_accuracy=val, seed_accuracy_threshold=1.0,
                          val_accuracy_threshold=0.8, failed_val_examples=[("q", "a", "b")])
    return f


def test_diag_gate_decision_equals_the_oracle_gate_and_logs_everything():
    seeds = m.ep86.seeds_for("config_format", 100)
    excl = {e.query for e in seeds}
    o20 = m.ep88.oracle_items("config_format", 100, excl)
    truth = {e.query: e.answer for e in o20}
    answer_fn = lambda model, tok, q, dev: truth.get(q, "x")
    pool_call = {"call": 1, "examples": [list(p) for p in _pool()]}
    val = [Example(q, a) for q, a in _pool(5, "v")]

    rounds: list = []
    gate = m.make_diag_gate("config_format", 100, excl, rounds, lambda: [pool_call], base_gate=_base_gate(True, 1.0),
                            answer_fn=answer_fn)
    g = gate(None, None, seeds, val, "cpu")
    ref_sink: list = []
    ref = m.ep88.make_oracle_gate("config_format", 100, excl, ref_sink, base_gate=_base_gate(True, 1.0), answer_fn=answer_fn)
    gr = ref(None, None, seeds, val, "cpu")
    assert (g.passed, g.val_accuracy, g.failed_val_examples) == (gr.passed, gr.val_accuracy, gr.failed_val_examples)
    assert g.passed is True  # O20 all right
    rec = rounds[0]
    assert rec["base_passed"] is True and rec["oracle_accuracy"] == 1.0 and rec["o20_matches_gate"] is True
    assert len(rec["V"]) == 5 and len(rec["O20"]) == 20 and len(rec["O100"]) == 100 and len(rec["R100"]) == 100
    assert all(len(x) == 3 for x in rec["V"] + rec["O20"] + rec["O100"] + rec["R100"]) and rec["R100_note"] is None
    # O100 is fixed across rounds
    g2 = gate(None, None, seeds, val, "cpu")
    assert [x[0] for x in rounds[1]["O100"]] == [x[0] for x in rec["O100"]] and g2.passed is True


def test_diag_gate_date_has_no_r100_and_failed_oracle_still_blocks():
    seeds = m.ep86.seeds_for("date_format", 100)
    excl = {e.query for e in seeds}
    rounds: list = []
    gate = m.make_diag_gate("date_format", 100, excl, rounds, lambda: [], base_gate=_base_gate(True, 1.0),
                            answer_fn=lambda model, tok, q, dev: "wrong")
    g = gate(None, None, seeds, [], "cpu")
    assert g.passed is False and g.val_accuracy == 0.0 and "R100" not in rounds[0] and len(rounds[0]["O100"]) == 100


class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


class FakeRegistry:
    def __init__(self, cards_dir=None):
        pass


class FakeCore:
    amplify_diversity = "unset"

    def amplify(self, seeds, n_target, **kw):
        skill_pairs = SKILL_GENERATORS["config_format" if "config" in seeds[0].query else "date_format"](6, random.Random("amp"))
        return SimpleNamespace(examples=[Example(q, a) for q, a in skill_pairs], mode="code", n_generated=9, n_survived=6,
                               survival_rate=0.67)


def _replicate(raise_in=None):
    attempted = []
    core = FakeCore()

    def acquire(core_, registry, seeds, skill, *a, **kw):
        attempted.append(skill)
        assert core_.amplify_diversity is None and callable(kw["gate_fn"]) and callable(kw["describe_fn"])
        core_.amplify(seeds, 10)
        val = [Example(q, a_) for q, a_ in SKILL_GENERATORS[skill](4, random.Random("val"))]
        for _ in range(2):
            kw["gate_fn"](None, None, seeds, val, "cpu")
        if skill == raise_in:
            raise RuntimeError("boom")
        return SimpleNamespace(registered=False, reason="refused", amplify_mode="code",
                               gate=SimpleNamespace(seed_accuracy=1.0, val_accuracy=0.0))

    route = lambda q, registry, core_: SimpleNamespace(organ=None, stage="retrieval_floor")
    r = m.run_replicate(100, core, Path("unused"), FakeProgress(), lambda n: None, "cpu", acquire_fn=acquire, route_fn=route,
                        registry_cls=FakeRegistry, gate_answer_fn=lambda mo, t, q, d: "x", base_gate=_base_gate(True, 1.0))
    return r, attempted, core


def test_replicate_attempts_both_skills_logs_pools_and_rounds_and_restores_amplify():
    r, attempted, core = _replicate()
    assert attempted == ["date_format", "config_format"] and r["gap_check"]["empty_registry_unknown"] is True
    for skill in m.SKILLS:
        st = r["stages"][skill]
        assert st["acq"]["status"] == "done" and len(st["rounds"]) == 2 and len(st["pool"]) == 1
        assert st["pool"][0]["mode"] == "code" and len(st["pool"][0]["examples"]) == 6
    assert "R100" in r["stages"]["config_format"]["rounds"][0] and "R100" not in r["stages"]["date_format"]["rounds"][0]
    assert r["stages"]["config_format"]["seed_values"] and r["stages"]["date_format"]["seed_values"] == []
    assert "amplify" not in vars(core)  # instrumentation undone
    assert not any(k in r for k in ("probes", "out_of_scope_unknown", "persistence_identical"))


def test_an_error_in_date_stage_does_not_stop_the_config_stage():
    r, attempted, _ = _replicate(raise_in="date_format")
    assert attempted == ["date_format", "config_format"]
    assert r["stages"]["date_format"]["acq"]["status"] == "error" and r["stages"]["config_format"]["acq"]["status"] == "done"
    # evidence logged before the error is kept
    assert len(r["stages"]["date_format"]["rounds"]) == 2
