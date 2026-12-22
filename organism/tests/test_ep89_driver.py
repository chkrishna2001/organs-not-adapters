"""Offline tests for scripts/lifecycle_ep89_diverse_run.py (no model, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep89_diverse_run as m  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402


def test_ids_fresh_and_schedule_alternates():
    used = (set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54))
            | set(range(60, 64)) | set(range(70, 74)) | set(range(80, 84)) | {900})
    assert not used & set(m.PAIRS) and m.PAIRS == [90, 91, 92, 93]
    assert len(m.SCHEDULE) == 8 and m.SCHEDULE[:4] == [(90, "T"), (90, "C"), (91, "C"), (91, "T")]
    assert all({a for p, a in m.SCHEDULE if p == pair} == {"T", "C"} for pair in m.PAIRS)


class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


class FakeRegistry:
    def __init__(self, cards_dir=None):
        pass

    def get(self, name):
        return SimpleNamespace(name=name, to_dict=lambda: {"name": name})


class FakeCore:
    """Settable attributes + an amplify() that returns a pool, so the driver's instrumentation has something to wrap."""
    amplify_diversity = "unset"

    def __init__(self, orders_per_pool=1):
        self.orders = orders_per_pool

    def amplify(self, seeds, n_target, **kw):
        qs = [f"x {' '.join(f'{k}={i}' for k in 'abc'[:3])}" for i in range(4)]
        return SimpleNamespace(examples=[Example(q, q.upper()) for q in qs], mode="code", n_generated=8,
                               n_survived=4, survival_rate=0.5)


def _journey(pair=90, arm="T", register=("date_format", "config_format"), config_exact=True, date_routed=True):
    ep = m.ep86
    probes = {s: ep.probes_for(s, pair, ep.seeds_for(s, pair)) for s in m.SKILLS}
    answers = {p.query: p.answer for s in m.SKILLS for p in probes[s]}
    learned: list = []
    seen = {}
    core = FakeCore()

    def acquire(core_, registry, seeds, skill, *a, **kw):
        seen[skill] = {"div": core_.amplify_diversity, **kw}
        core_.amplify(seeds, 10)  # one pool through the (instrumented) amplify
        ok = skill in register
        if ok:
            learned.append(skill)
        return SimpleNamespace(registered=ok, reason=None if ok else "refused", amplify_mode="code",
                               gate=SimpleNamespace(seed_accuracy=1.0, val_accuracy=1.0))

    def route(q, registry, core_):
        sk = next((s for s in m.SKILLS for p in probes[s] if p.query == q), None)
        if sk is None or sk not in learned or (sk == "date_format" and not date_routed):
            return SimpleNamespace(organ=None, stage="core_decision")
        return SimpleNamespace(organ=sk, stage="core_decision")

    def answer(q, card, cache, core_, device="cpu"):
        good = answers[q] if (config_exact or card.name != "config_format") else "wrong"
        return SimpleNamespace(answer=good, confidence=0.9, verified=True)

    raw = lambda core_, q, card: {"raw": "YES", "yes": True}
    j = m.run_journey(pair, arm, core, Path("unused"), FakeProgress(), lambda n: None, "cpu", acquire_fn=acquire,
                      route_fn=route, answer_fn=answer, registry_cls=FakeRegistry, raw_fn=raw)
    return j, seen, core


def test_arm_t_sets_diversity_only_during_learning_and_arm_c_does_not():
    jt, seen_t, core_t = _journey(arm="T")
    assert all(seen_t[s]["div"] is not None for s in m.SKILLS) and core_t.amplify_diversity is None
    assert jt["diversity"] == {"date_format": [], "config_format": []}  # fake core never called begin()
    jc, seen_c, core_c = _journey(arm="C")
    assert all(seen_c[s]["div"] is None for s in m.SKILLS) and jc["diversity"] == {}
    assert "amplify" not in vars(core_t) and "amplify" not in vars(core_c)  # instrumentation undone


def test_pool_coverage_recorded_for_both_arms_and_gate_and_describe_wired():
    for arm in ("T", "C"):
        j, seen, _ = _journey(arm=arm)
        pool = j["pools"]["config_format"]
        assert pool["first_pool_coverage"]["n"] == 4 and pool["manipulation_ok"] is False  # one order
        assert callable(seen["config_format"]["gate_fn"]) and callable(seen["config_format"]["describe_fn"])


def test_journey_pass_and_per_skill_success():
    j, _, _ = _journey()
    ok, why = m.ep86.journey_verdict(j)
    assert ok, why
    assert j["skill"]["config_format"]["success"] and j["skill"]["date_format"]["exact"] == 5
    assert j["persistence_measurable"] and j["persistence_identical"]


def test_config_refusal_does_not_hide_date_results():
    """The Ep88 flaw: a refused config_format aborted the journey before date probes/persistence."""
    j, _, _ = _journey(register=("date_format",))
    assert "aborted" not in j and j["registered"] == {"date_format": True, "config_format": False}
    assert j["skill"]["date_format"]["success"] and j["skill"]["date_format"]["routed_correct"] == 5
    assert j["skill"]["config_format"] == {"registered": False, "routed_correct": 0, "exact": 0, "success": False,
                                           "silent_failure": False}
    assert len(j["probes"]) == 5 and j["persistence_measurable"] and j["persistence_identical"]
    ok, why = m.ep86.journey_verdict(j)
    assert not ok and "config_format not registered" in why


def test_config_learned_even_when_date_refused():
    j, seen, _ = _journey(register=("config_format",))
    assert set(seen) == {"date_format", "config_format"}  # config_format was attempted regardless
    assert j["skill"]["config_format"]["success"] and not j["skill"]["date_format"]["registered"]


def test_silent_failure_recorded():
    j, _, _ = _journey(config_exact=False)
    assert j["skill"]["config_format"]["silent_failure"] and not j["skill"]["config_format"]["success"]


def _j(pair, arm, config_ok, manip=True, date=True):
    return {"status": "done", "pair": pair, "arm": arm, "pass": False,
            "skill": {"config_format": {"registered": config_ok, "success": config_ok, "routed_correct": 5 * config_ok,
                                        "exact": 5 * config_ok, "silent_failure": False},
                      "date_format": {"registered": date, "success": date, "routed_correct": 5 * date, "exact": 5 * date,
                                      "silent_failure": False}},
            "pools": {"config_format": {"manipulation_ok": manip}}}


def _run(t_flags, c_flags, manip=(True,) * 4, date_t=(True,) * 4):
    js = []
    for i, p in enumerate(m.PAIRS):
        js.append(_j(p, "T", t_flags[i], manip[i], date_t[i]))
        js.append(_j(p, "C", c_flags[i]))
    return m.summarize(js)


def test_decision_rules():
    v = lambda t, c, **k: _run(t, c, **k)["decision"]["verdict"]
    assert v([1, 1, 1, 0], [0, 0, 0, 0]) == "ADVANCE"
    assert v([1, 1, 1, 0], [1, 0, 0, 0]) == "ADVANCE"  # T=3, C=1: T - C = 2
    assert v([1, 1, 1, 1], [1, 1, 0, 0]) == "ADVANCE"
    assert v([1, 1, 1, 0], [1, 1, 0, 0]) == "INCONCLUSIVE"  # T - C = 1
    assert v([1, 1, 0, 0], [0, 0, 0, 0]) == "INCONCLUSIVE"  # T = 2 < 3
    assert v([1, 0, 0, 0], [1, 1, 0, 0]) == "NO EVIDENCE OF EFFECT"
    assert v([0, 0, 0, 0], [0, 0, 0, 0]) == "NO EVIDENCE OF EFFECT"
    assert v([1, 1, 0, 0], [1, 1, 0, 0]) == "NO EVIDENCE OF EFFECT"


def test_manipulation_check_gates_the_decision():
    t = [1, 1, 1, 1]
    c = [0, 0, 0, 0]
    assert _run(t, c, manip=(True, True, False, False))["decision"]["verdict"] == "INTERVENTION NOT REALIZED"
    assert _run([0] * 4, c, manip=(False, False, True, True))["decision"]["verdict"] == "INTERVENTION NOT REALIZED"
    assert _run([1, 1, 1, 0], c, manip=(True, True, True, False))["decision"]["verdict"] == "ADVANCE"


def test_incomplete_pairs_are_excluded_and_noted():
    js = []
    for p in m.PAIRS:
        js.append(_j(p, "T", True))
        if p != 93:
            js.append(_j(p, "C", False))
    js.append({"status": "not_run", "pair": 93, "arm": "C", "reason": "session deadline"})
    s = m.summarize(js)
    assert s["pairs_completed"] == 3 and s["pairs_not_complete"] == [93]
    assert s["T"]["journeys"] == 3 and s["decision"]["note"] == "only 3 of 4 pairs completed"


def test_date_harm_flag():
    assert _run([1] * 4, [0] * 4, date_t=(True, False, False, True))["date_harm_flag"] is True  # 2 registered vs 4
    assert _run([1] * 4, [0] * 4, date_t=(True, True, False, True))["date_harm_flag"] is False  # 3 vs 4
