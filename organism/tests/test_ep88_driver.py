"""Offline tests for scripts/lifecycle_ep88_fix_run.py (no model, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep88_fix_run as m  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402


def test_ids_fresh():
    used = (set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54))
            | set(range(60, 64)) | set(range(70, 74)) | {900})
    assert not used & set(m.REPLICATES) and len(m.REPLICATES) == 4


def test_oracle_items_exclude_known_and_are_deterministic():
    seeds = m.ep86.seeds_for("config_format", 80)
    excl = {e.query for e in seeds}
    a, b = m.oracle_items("config_format", 80, excl), m.oracle_items("config_format", 80, excl)
    assert [e.query for e in a] == [e.query for e in b] and len(a) == m.ORACLE_N
    assert not {e.query for e in a} & excl and len({e.query for e in a}) == m.ORACLE_N


def _base_gate(passed=True, val=1.0):
    def f(model, tokenizer, seeds, val_examples, device):
        return GateResult(passed=passed, seed_accuracy=1.0, val_accuracy=val, seed_accuracy_threshold=1.0,
                          val_accuracy_threshold=0.8, failed_val_examples=[("q", "a", "b")])
    return f


def test_oracle_gate_blocks_low_oracle_accuracy_and_hides_oracle_failures():
    sink: list = []
    truth = {}

    def answer_fn(model, tok, query, device):  # right on 15 of 20 oracle items
        return truth[query]

    seeds = m.ep86.seeds_for("config_format", 81)
    gate = m.make_oracle_gate("config_format", 81, {e.query for e in seeds}, sink,
                              base_gate=_base_gate(True, 1.0), answer_fn=answer_fn)
    items = m.oracle_items("config_format", 81, {e.query for e in seeds})
    truth.update({e.query: (e.answer if i < 15 else "wrong") for i, e in enumerate(items)})
    g = gate(None, None, seeds, [], "cpu")
    assert g.passed is False and abs(g.val_accuracy - 0.75) < 1e-9
    assert g.failed_val_examples == [("q", "a", "b")]  # base failures only; no oracle item exposed
    assert sink[0]["oracle_accuracy"] == 0.75 and sink[0]["base_passed"] is True
    truth.update({e.query: e.answer for e in items})  # now perfect
    g2 = gate(None, None, seeds, [], "cpu")
    assert g2.passed is True and g2.val_accuracy == 1.0 and len(sink) == 2


def test_oracle_gate_does_not_rescue_a_failed_base_gate():
    seeds = m.ep86.seeds_for("config_format", 82)
    items = m.oracle_items("config_format", 82, {e.query for e in seeds})
    truth = {e.query: e.answer for e in items}
    gate = m.make_oracle_gate("config_format", 82, {e.query for e in seeds}, [], base_gate=_base_gate(False, 0.5),
                              answer_fn=lambda mo, t, q, d: truth[q])
    g = gate(None, None, seeds, [], "cpu")
    assert g.passed is False and g.val_accuracy == 0.5


class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


class FakeRegistry:
    cards: dict = {}

    def __init__(self, cards_dir=None):
        pass

    def get(self, name):
        return SimpleNamespace(name=name, to_dict=lambda: {"name": name})


def _journey(config_exact=True, date_routed=True, register=("date_format", "config_format")):
    FakeRegistry.cards = {}
    kw_seen = {}
    ep = m.ep86
    probes = {s: ep.probes_for(s, 80, ep.seeds_for(s, 80)) for s in m.SKILLS}
    answers = {p.query: p.answer for s in m.SKILLS for p in probes[s]}
    learned = []

    def acquire(core, registry, seeds, skill, *a, **kw):
        kw_seen[skill] = kw
        kw["describe_fn"](SimpleNamespace(describe_skill=lambda s: "d", _card_matches=lambda q, c: True,
                                          _render_seed_block=lambda s: "", generate=lambda *x, **y: "d"), seeds, skill)
        ok = skill in register
        if ok:
            learned.append(skill)
        return SimpleNamespace(registered=ok, reason=None, amplify_mode="code", train_examples=[],
                               gate=SimpleNamespace(seed_accuracy=1.0, val_accuracy=1.0))

    def route(q, registry, core):
        sk = next((s for s in m.SKILLS for p in probes[s] if p.query == q), None)
        if sk is None or sk not in learned or (sk == "date_format" and not date_routed):
            return SimpleNamespace(organ=None, stage="core_decision")
        return SimpleNamespace(organ=sk, stage="core_decision")

    def answer(q, card, cache, core, device="cpu"):
        good = answers[q] if (config_exact or card.name != "config_format") else "wrong"
        return SimpleNamespace(answer=good, confidence=0.9, verified=True)

    raw = lambda core, q, card: {"raw": "YES", "yes": True}
    j = m.run_journey(80, None, Path("unused"), FakeProgress(), lambda n: None, "cpu", acquire_fn=acquire,
                      route_fn=route, answer_fn=answer, registry_cls=FakeRegistry, raw_fn=raw)
    return j, kw_seen


def test_journey_passes_and_wires_both_interventions():
    j, kw = _journey()
    ok, why = m.ep86.journey_verdict(j)
    assert ok, why
    for sk in m.SKILLS:
        assert callable(kw[sk]["gate_fn"]) and callable(kw[sk]["describe_fn"])
    assert len(j["descriptions"]) == 2 and j["date_routed_correct"] == 5 and j["silent_failures"] == []
    assert j["persistence_measurable"] and j["persistence_identical"]
    assert all(set(x["raw_match"]) == set(m.SKILLS) for x in j["probes"])


def test_silent_failure_and_unrouted_date_are_recorded():
    j, _ = _journey(config_exact=False)
    assert j["silent_failures"] == ["config_format"]
    j2, _ = _journey(date_routed=False)
    ok, why = m.ep86.journey_verdict(j2)
    assert not ok and j2["date_routed_correct"] == 0 and j2["persistence_measurable"] is False


def test_refusal_aborts_journey_with_reason():
    j, _ = _journey(register=("date_format",))
    assert j["registered"]["config_format"] is False and "config_format not registered" in j["aborted"]
    ok, why = m.ep86.journey_verdict(j)
    assert not ok and "config_format not registered" in why
