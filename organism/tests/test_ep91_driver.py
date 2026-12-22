"""Offline tests for scripts/lifecycle_ep91_valuefill_run.py and scripts/lifecycle_ep91_analyze.py (no model, no GPU)."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep91_analyze as an  # noqa: E402
import lifecycle_ep91_valuefill_run as m  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS, generate_config_format_pairs  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402


def test_ids_fresh_and_schedule_alternates():
    used = (set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54))
            | set(range(60, 64)) | set(range(70, 74)) | set(range(80, 84)) | set(range(90, 94)) | set(range(100, 104))
            | {900})
    assert not used & set(m.PAIRS) and m.PAIRS == [110, 111, 112, 113]
    assert len(m.SCHEDULE) == 8 and m.SCHEDULE[:4] == [(110, "T"), (110, "C"), (111, "C"), (111, "T")]


# ---- journey with fakes --------------------------------------------------------------------------------------------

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
    """amplify() consults amplify_value_fill the way the real hook does (begin once, apply to the survivors)."""
    amplify_value_fill = "unset"
    amplify_diversity = "unset"

    def amplify(self, seeds, n_target, **kw):
        skill = "config_format" if "config" in seeds[0].query else "date_format"
        pool = [Example(q, a) for q, a in SKILL_GENERATORS[skill](8, random.Random("amp"))]
        vf = self.amplify_value_fill
        if vf is not None:
            vf.begin(seeds)
            pool = vf.apply(pool, None, set())
        return SimpleNamespace(examples=pool, mode="direct", n_generated=9, n_survived=len(pool), survival_rate=0.5)


def _base_gate(passed=True, val=1.0):
    def f(model, tokenizer, seeds, val_examples, device):
        return GateResult(passed=passed, seed_accuracy=1.0, val_accuracy=val, seed_accuracy_threshold=1.0,
                          val_accuracy_threshold=0.8, failed_val_examples=[("q", "a", "b")])
    return f


def _journey(arm="T", pair=110, register=("date_format", "config_format"), config_exact=True, date_routed=True):
    ep = m.ep86
    probes = {s: ep.probes_for(s, pair, ep.seeds_for(s, pair)) for s in m.SKILLS}
    answers = {p.query: p.answer for s in m.SKILLS for p in probes[s]}
    learned: list = []
    seen: dict = {}
    core = FakeCore()

    def acquire(core_, registry, seeds, skill, *a, **kw):
        seen[skill] = {"vf": core_.amplify_value_fill, "div": core_.amplify_diversity, **kw}
        core_.amplify(seeds, 10)
        val = [Example(q, a_) for q, a_ in SKILL_GENERATORS[skill](4, random.Random("val"))]
        kw["gate_fn"](None, None, seeds, val, "cpu")
        ok = skill in register
        if ok:
            learned.append(skill)
        return SimpleNamespace(registered=ok, reason=None if ok else "refused", amplify_mode="direct",
                               gate=SimpleNamespace(seed_accuracy=1.0, val_accuracy=1.0))

    def route(q, registry, core_):
        sk = next((s for s in m.SKILLS for p in probes[s] if p.query == q), None)
        if sk is None or sk not in learned or (sk == "date_format" and not date_routed):
            return SimpleNamespace(organ=None, stage="core_decision")
        return SimpleNamespace(organ=sk, stage="core_decision")

    def answer(q, card, cache, core_, device="cpu"):
        return SimpleNamespace(answer=answers[q] if (config_exact or card.name != "config_format") else "wrong",
                               confidence=0.9, verified=True)

    j = m.run_journey(pair, arm, core, Path("unused"), FakeProgress(), lambda n: None, "cpu", acquire_fn=acquire,
                      route_fn=route, answer_fn=answer, registry_cls=FakeRegistry,
                      raw_fn=lambda c, q, card: {"raw": "YES"}, gate_answer_fn=lambda mo, t, q, d: "x",
                      base_gate=_base_gate())
    return j, seen, core


def test_arm_t_sets_value_fill_only_during_learning_and_arm_c_does_not():
    jt, seen_t, core_t = _journey(arm="T")
    assert all(seen_t[s]["vf"] is not None and seen_t[s]["div"] is None for s in m.SKILLS) and core_t.amplify_value_fill is None
    assert "amplify" not in vars(core_t)  # instrumentation undone
    cfg = jt["stages"]["config_format"]
    assert cfg["value_fill"][0]["slots"] and cfg["value_fill"][0]["n_out"] > 0
    assert jt["stages"]["date_format"]["value_fill"][0]["slots"] is None  # no slots: untouched
    jc, seen_c, core_c = _journey(arm="C")
    assert all(seen_c[s]["vf"] is None for s in m.SKILLS) and jc["stages"]["config_format"]["value_fill"] == []


def test_stage_logging_matches_the_ep90_instruments():
    j, seen, _ = _journey()
    st = j["stages"]["config_format"]
    assert len(st["pool"]) == 1 and len(st["rounds"]) == 1
    r = st["rounds"][0]
    assert len(r["V"]) == 4 and len(r["O20"]) == 20 and len(r["O100"]) == 100 and "R100" not in r
    assert callable(seen["config_format"]["gate_fn"]) and callable(seen["config_format"]["describe_fn"])


def test_journey_passes_and_per_skill_success():
    j, _, _ = _journey()
    ok, why = m.ep86.journey_verdict(j)
    assert ok, why
    assert j["skill"]["config_format"]["success"] and j["skill"]["date_format"]["exact"] == 5
    assert j["persistence_measurable"] and j["persistence_identical"]


def test_config_refusal_does_not_hide_date_results_and_vice_versa():
    j, _, _ = _journey(register=("date_format",))
    assert "aborted" not in j and j["skill"]["date_format"]["success"] and len(j["probes"]) == 5
    assert j["skill"]["config_format"]["registered"] is False and j["persistence_identical"]
    j2, seen, _ = _journey(register=("config_format",))
    assert set(seen) == {"date_format", "config_format"} and j2["skill"]["config_format"]["success"]


def test_silent_failure_recorded():
    j, _, _ = _journey(config_exact=False)
    assert j["skill"]["config_format"]["silent_failure"] and not j["skill"]["config_format"]["success"]


# ---- analysis ------------------------------------------------------------------------------------------------------

def _items(n_right, n_total, q="Build a config block from: zog=ab flim=cd quib=ef"):
    return [[q, "g", "g" if i < n_right else "w"] for i in range(n_total)]


def _pool_of(values_per_query, n=100, seed=1):
    rng = random.Random(seed)
    return [["Build a config block from: " + " ".join(f"{k}={''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(rng.choice(values_per_query)))}"
                                                       for k in ("zog", "flim", "quib")), "x"] for _ in range(n)]


def _vf(n_in=100, n_out=100, lo=2, hi=5, **kw):
    return {"call": 1, "slots": ["zog", "flim", "quib"], "min_len": lo, "max_len": hi, "n_in": n_in, "n_out": n_out,
            "disabled": None, **kw}


def test_manipulation_check_components():
    wide = {"value_fill": [_vf()], "pool": [{"examples": _pool_of([2, 3, 4, 5], n=400)}]}
    assert an.manipulation(wide)["ok"] is True
    narrow = {"value_fill": [_vf()], "pool": [{"examples": _pool_of([2], n=100)}]}
    assert an.manipulation(narrow)["ok"] is False and an.manipulation(narrow)["length_tvd"] > 0.10
    dropped = {"value_fill": [_vf(n_in=100, n_out=70)], "pool": [{"examples": _pool_of([2, 3, 4, 5], n=400)}]}
    assert an.manipulation(dropped)["ok"] is False and an.manipulation(dropped)["revalued_share"] == 0.7
    repeated = {"value_fill": [_vf()], "pool": [{"examples": [["Build a config block from: zog=ab flim=cd quib=ef", "x"]] * 100}]}
    assert an.manipulation(repeated)["ok"] is False and an.manipulation(repeated)["ttr"] < 0.70
    assert an.manipulation({"value_fill": [_vf(disabled="invariance_failed")], "pool": [{"examples": []}]})["ok"] is False
    assert an.manipulation({"value_fill": [{"slots": None, "reason": "no_slots: x", "disabled": None}],
                            "pool": [{"examples": []}]})["ok"] is False
    assert an.manipulation({"value_fill": [], "pool": []})["ok"] is False


def test_best_round_o120_and_longest_value_split():
    r1 = {"round": 1, "base_val_accuracy": 0.2, "V": _items(1, 4), "O20": _items(0, 20), "O100": _items(0, 100)}
    long_q = "Build a config block from: zog=abcd flim=cd quib=ef"
    r2 = {"round": 2, "base_val_accuracy": 0.9, "V": _items(4, 4), "O20": _items(10, 20) + [], "O100": _items(30, 100, long_q)}
    st = {"rounds": [r1, r2]}
    assert an.best_round_o120(st) == (10 + 30) / 120
    split = an.split_by_longest([st])
    assert split["V <=3"] == {"n": 4, "acc": 1.0}
    assert split["O120 <=3"]["n"] == 20 and split["O120 >=4"] == {"n": 100, "acc": 0.3}


def test_decide_rules_and_not_realized_precedence():
    d = lambda t, c, ok, n=4: an.decide(t, c, n, 4, ok)["verdict"]
    assert d(3, 0, 4) == "ADVANCE" and d(3, 1, 3) == "ADVANCE" and d(4, 2, 4) == "ADVANCE"
    assert d(3, 2, 4) == "INCONCLUSIVE" and d(2, 0, 4) == "INCONCLUSIVE" and d(3, 0, 3) == "ADVANCE"
    assert d(1, 1, 4) == "NO EVIDENCE OF EFFECT" and d(0, 0, 4) == "NO EVIDENCE OF EFFECT" and d(0, 2, 4) == "NO EVIDENCE OF EFFECT"
    assert d(4, 0, 2) == "INTERVENTION NOT REALIZED" and d(0, 0, 1) == "INTERVENTION NOT REALIZED"
    assert an.decide(3, 0, 3, 3, 3)["note"] == "only 3 of 4 pairs completed"


def test_s1_reading():
    assert an.s1_reading([0.5, 0.6, 0.4], [0.03, 0.05, 0.02])["reading"] == "large partial effect"
    assert an.s1_reading([0.05, 0.04], [0.03, 0.03])["reading"] == "no partial effect"
    assert an.s1_reading([0.15, 0.2], [0.03, 0.05])["reading"] == "small partial effect"
    assert an.s1_reading([], [0.1])["reading"] == "not computable"


def _stage(o120_right, wide=True):
    pool = _pool_of([2, 3, 4, 5] if wide else [2], n=400)
    return {"value_fill": [_vf()] if wide else [], "pool": [{"examples": pool}],
            "rounds": [{"round": 1, "base_val_accuracy": 0.9, "V": _items(9, 10), "O20": _items(0, 20),
                        "O100": _items(o120_right, 100)}]}


def _jn(pair, arm, config_ok, date_ok=True, stage=None):
    sk = lambda ok: {"registered": ok, "routed_correct": 5 * ok, "exact": 5 * ok, "success": ok, "silent_failure": False}
    return {"status": "done", "pair": pair, "arm": arm, "pass": False,
            "skill": {"config_format": sk(config_ok), "date_format": sk(date_ok)},
            "stages": {"config_format": stage or _stage(0, wide=(arm == "T")), "date_format": _stage(0, wide=False)}}


def test_summarize_end_to_end_and_incomplete_pairs_and_harm_flag():
    js = []
    for i, p in enumerate(m.PAIRS):
        js.append(_jn(p, "T", config_ok=(i < 3), stage=_stage(40)))
        js.append(_jn(p, "C", config_ok=False, stage=_stage(3, wide=False)))
    s = an.summarize(js)
    assert s["decision"]["verdict"] == "ADVANCE" and s["T"]["config_success"] == 3 and s["T"]["manipulation_ok"] == 4
    assert s["s1_partial_effect"]["reading"] == "large partial effect" and s["date_harm_flag"] is False
    assert s["C"]["manipulation_ok"] is None and len(s["manipulation_T"]) == 4

    js2 = [j for j in js if not (j["pair"] == 113 and j["arm"] == "C")] + [{"status": "not_run", "pair": 113, "arm": "C"}]
    s2 = an.summarize(js2)
    assert s2["pairs_completed"] == 3 and s2["pairs_not_complete"] == [113] and s2["decision"]["note"]

    harm = [_jn(p, "T", True, date_ok=(p in (110, 111))) if a == "T" else _jn(p, "C", False) for p in m.PAIRS for a in ("T", "C")]
    assert an.summarize(harm)["date_harm_flag"] is True  # 2 vs 4 registered
