"""Offline tests for scripts/lifecycle_ep86_e2e_run.py: probe generation, the pre-registered pass bar,
and the journey orchestration with fakes (no model, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep86_e2e_run as m  # noqa: E402


class FakeProgress:
    deadline = None

    def start_cell(self, *a):
        pass

    def end_cell(self, *a):
        pass


class FakeRegistry:
    def __init__(self, cards_dir=None):
        self.names = {"date_format", "config_format"}

    def get(self, name):
        return SimpleNamespace(name=name)


def _run(registered=("date_format", "config_format"), route_wrong=False):
    learned = []

    def acquire(core, registry, seeds, skill, *a, **kw):
        learned.append(skill)
        ok = skill in registered
        return SimpleNamespace(registered=ok, reason="r", amplify_mode="direct",
                               gate=SimpleNamespace(seed_accuracy=1.0, val_accuracy=0.9))

    answers = {}

    def route(q, registry, core):
        known = {p.query: s for s in m.SKILLS for p in m.probes_for(s, 60, m.seeds_for(s, 60))}
        organ = known.get(q)
        if organ is None or organ not in learned:  # an organ is only routable once learned
            organ = None
        if route_wrong and organ == "date_format":
            organ = "config_format"
        return SimpleNamespace(organ=organ, stage="core_decision")

    def answer(q, card, cache, core, device="cpu"):
        exp = next(p.answer for s in m.SKILLS for p in m.probes_for(s, 60, m.seeds_for(s, 60)) if p.query == q)
        return SimpleNamespace(answer=exp, confidence=0.9, verified=True)

    def route_oos(q, registry, core):
        return route(q, registry, core)

    return m.run_journey(60, None, Path("unused_out"), FakeProgress(), lambda n: None, "cpu",
                         acquire_fn=acquire, route_fn=route_oos, answer_fn=answer, registry_cls=FakeRegistry)


def test_probes_fresh_distinct_and_deterministic():
    for s in m.SKILLS:
        seeds = m.seeds_for(s, 60)
        p1, p2 = m.probes_for(s, 60, seeds), m.probes_for(s, 60, seeds)
        assert [x.query for x in p1] == [x.query for x in p2]
        qs = [x.query for x in p1]
        assert len(set(qs)) == m.N_PROBES and not set(qs) & {e.query for e in seeds}


def test_journey_passes_with_perfect_fakes():
    j = _run()
    ok, why = m.journey_verdict(j)
    assert ok, why
    assert j["persistence_identical"] and j["out_of_scope_unknown"] == len(m.OUT_OF_SCOPE)


def test_journey_fails_when_second_skill_unregistered():
    j = _run(registered=("date_format",))
    ok, why = m.journey_verdict(j)
    assert not ok and "config_format not registered" in why and j.get("aborted")


def test_journey_fails_on_wrong_organ():
    ok, why = m.journey_verdict(_run(route_wrong=True))
    assert not ok and any("wrong-organ" in w or "routing correct" in w for w in why)


def test_ids_are_fresh():
    used = set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54)) | {900}
    assert not used & set(m.REPLICATES)
