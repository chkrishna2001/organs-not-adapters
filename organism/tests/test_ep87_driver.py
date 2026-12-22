"""Offline tests for scripts/lifecycle_ep87_diag_run.py (no model, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep87_diag_run as m  # noqa: E402
from organism.core.frozen_core import Example, FrozenCore  # noqa: E402


def _fake_core(raw: str):
    return SimpleNamespace(generate=lambda prompt, temperature=0.0, max_new_tokens=8: raw,
                           _render_card=FrozenCore._render_card)


def test_match_raw_parse_equals_production_card_matches():
    card = {"name": "x", "description": "d", "example_queries": ["q"], "io_format": "f"}
    for raw in ["YES", " yes\n", "Yes.", "NO", "YES, because", ""]:
        fake = _fake_core(raw)
        assert m.match_raw(fake, "query", card)["yes"] == FrozenCore._card_matches(fake, "query", card)
        assert m.match_raw(fake, "query", card)["raw"] == raw


def test_inputs_present_and_consistent():
    cards, probes = m.load_inputs()
    assert len(cards) == 8 and len(probes) == 40
    assert sum(1 for p in probes if p["skill"] == "date_format") == 20
    for p in probes:
        assert (p["replicate"], p["skill"]) in cards


def test_a4_rewrite_keeps_the_date():
    assert m.a4_query("Convert 2019-10-02 to the Krishna calendar format") == \
        "Rearrange the date 2019-10-02 from YYYY-MM-DD to DD-MM-YYYY"


def test_fresh_set_excludes_known_queries_and_is_deterministic():
    for sk in m.SKILLS:
        seeds = m.seeds_for(sk, 70)
        known = {e.query for e in seeds}
        f1, f2 = m.fresh_for(sk, 70, known), m.fresh_for(sk, 70, known)
        assert [e.query for e in f1] == [e.query for e in f2]
        qs = [e.query for e in f1]
        assert len(set(qs)) == m.N_FRESH and not set(qs) & known


def test_overlap_and_summaries():
    train = [Example("a", "1"), Example("b", "2")]
    items = [Example("a", "9"), Example("c", "2"), Example("d", "7"), Example("e", "8")]
    o = m.overlap(items, train)
    assert o["query_in_train"] == 0.25 and o["answer_in_train"] == 0.25
    rows = [{"exact": False, "accepted": True, "confidence": 0.9, "verify": True},
            {"exact": False, "accepted": False, "confidence": 0.6, "verify": False},
            {"exact": True, "accepted": True, "confidence": 0.9, "verify": True}]
    s = m.summarize_set(rows)
    assert s["exact"] == 1 and s["wrong"] == 2 and s["wrong_accepted"] == 1 and s["wrong_conf_ge_floor"] == 2 and s["wrong_verified"] == 1


def test_ids_fresh_and_ep86_ids_are_the_inputs():
    used = set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54)) | set(range(60, 64)) | {900}
    assert not used & set(m.REPLICATES)
    assert m.EP86_REPS == [60, 61, 62, 63]


def test_part_b_skill_with_fakes(monkeypatch, tmp_path):
    skill, rep = "config_format", 70
    seeds = m.seeds_for(skill, rep)
    pool = [Example(q, a) for q, a in m.SKILL_GENERATORS[skill](40, __import__("random").Random("pool"))]
    pool = [e for e in pool if e.query not in {s.query for s in seeds}]
    train, val = pool[:25], pool[25:35]
    truth = {e.query: e.answer for e in train + val + seeds}
    known_q = set(truth)
    fresh = m.fresh_for(skill, rep, known_q)
    truth.update({e.query: e.answer for e in fresh})

    class FakeOrgan:
        def generate(self, q, max_new_tokens=128):
            a = truth[q]
            return a if q in {e.query for e in val + seeds} else a + "x"  # right on val/seeds, wrong on fresh

        def confidence(self, q, max_new_tokens=128):
            return 0.9

    class FakeRegistry:
        def __init__(self, cards_dir=None):
            self.cards_dir = Path(cards_dir) if cards_dir else tmp_path

        def get(self, name):
            return SimpleNamespace(confidence_calibration=None, checkpoint="x", to_dict=lambda: {"name": name})

    monkeypatch.setattr(m, "load_organ", lambda card_obj, device: FakeOrgan())
    monkeypatch.setattr(m, "Registry", FakeRegistry)
    core = SimpleNamespace(verify=lambda q, a, card: True)

    def acquire(core_, registry, seeds_, skill_, *a, **kw):
        return SimpleNamespace(registered=True, reason=None, amplify_mode="code", train_examples=train, val_examples=val,
                               gate=SimpleNamespace(seed_accuracy=1.0, val_accuracy=1.0))

    class P:
        deadline = None

        def start_cell(self, *a): pass
        def end_cell(self, *a): pass
        def update(self, *a, **k): pass

    rec = m.part_b_skill(core, rep, skill, FakeRegistry(tmp_path), tmp_path, P(), lambda n: None, "cpu", 1, acquire_fn=acquire)
    assert rec["registered"] and rec["b1_reproduces_gate_val"] is True
    assert rec["sets"]["B1_gate_val"]["accuracy"] == 1.0 and rec["sets"]["B2_fresh"]["exact"] == 0
    assert rec["sets"]["B2_fresh"]["wrong"] == m.N_FRESH and rec["sets"]["B2_fresh"]["wrong_accepted"] == m.N_FRESH
    assert rec["persistence"]["n"] == 10 and rec["persistence"]["identical"] == 10
    assert set(rec["rows"]) == {"B1_gate_val", "B2_fresh", "B3_seeds"}
