"""Offline tests for scripts/lifecycle_ep90_analyze.py (hand-made fixtures; no model)."""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep90_analyze as an  # noqa: E402
from organism.eval.skills import config_format, generate_config_format_pairs  # noqa: E402

Q = "Build a config block from: flim=abc zog=de quib=fghi"
GOLD = "<zog=de;flim=abc;quib=fghi>"


def test_parse_config_query():
    assert an.parse_config_query(Q) == {"flim": "abc", "zog": "de", "quib": "fghi"}
    assert an.parse_config_query("Build a config block from: zog=a flim=b") == {}


def test_classify_correct_and_format():
    assert an.classify_answer(Q, GOLD, GOLD)["class"] == "correct"
    for bad in ("", "zog=de;flim=abc;quib=fghi", "<flim=abc;zog=de;quib=fghi>", "<zog=de;flim=abc>", "<zog=;flim=abc;quib=fghi>",
                "<zog=de, flim=abc, quib=fghi>"):
        assert an.classify_answer(Q, GOLD, bad)["class"] == "format", bad


def test_classify_assignment():
    swapped = "<zog=abc;flim=de;quib=fghi>"  # all three values are input values, wrong keys
    repeated = "<zog=de;flim=de;quib=fghi>"
    assert an.classify_answer(Q, GOLD, swapped)["class"] == "assignment"
    assert an.classify_answer(Q, GOLD, repeated)["class"] == "assignment"


def test_classify_value_copy_sublabels_and_edit_distance():
    c = lambda got: an.classify_answer(Q, GOLD, got)
    assert c("<zog=de;flim=abc;quib=fgh>")["corrupted"] == [{"key": "quib", "got": "fgh", "gold": "fghi", "kind": "truncated", "edit": 1}]
    assert c("<zog=de;flim=abc;quib=fghix>")["corrupted"][0]["kind"] == "extended"
    sub = c("<zog=de;flim=abx;quib=fghi>")
    assert sub["class"] == "value_copy" and sub["corrupted"][0]["kind"] == "substituted" and sub["corrupted"][0]["edit"] == 1
    multi = c("<zog=dx;flim=axc;quib=fghi>")
    assert [x["key"] for x in multi["corrupted"]] == ["zog", "flim"] and all(x["kind"] == "substituted" for x in multi["corrupted"])
    assert c("<zog=de;flim=axy;quib=fghi>")["corrupted"][0]["edit"] == 2
    assert c("<zog=de;flim=abcdefg;quib=fghi>")["corrupted"][0]["kind"] == "extended"
    assert c("<zog=de;flim=xyz;quib=fghi>")["corrupted"][0]["kind"] == "substituted"
    assert c("<zog=de;flim=xy;quib=fghi>")["corrupted"][0]["kind"] == "length_change"


def test_q1_reading_thresholds():
    r = lambda **k: an.q1_reading(Counter(k))
    assert r(value_copy=6, assignment=2, format=2) == "value-copy dominant"
    assert r(value_copy=5, assignment=3, format=2) == "mixed"
    assert r(assignment=6, value_copy=2, format=2) == "assignment dominant"
    assert r(format=5, assignment=3, value_copy=2) == "format dominant"
    assert r(format=4, assignment=3, value_copy=3) == "mixed"
    assert r() == "no wrong answers"


def _values(pairs):
    return [v for q, _ in pairs for v in an.parse_config_query(q).values()]


def test_variety_report_wide_vs_narrow():
    ref = _values(generate_config_format_pairs(1500, random.Random("test:ref")))
    wide = _values(generate_config_format_pairs(300, random.Random("test:wide")))
    rep = an.variety_report(wide, ref)
    assert rep["narrower"] is False and rep["distinct_letters"] >= 20 and rep["n_values"] == 900
    words = ["ab", "cd", "efg", "hij", "klm", "nop", "qrs", "tuv", "wxy", "zab"]
    rng = random.Random(1)
    narrow = [rng.choice(words) for _ in range(900)]
    nrep = an.variety_report(narrow, ref)
    assert nrep["narrower"] is True and nrep["ttr"] < 0.5 * nrep["ref_ttr_matched"]
    assert an.variety_report([], ref)["narrower"] is False


def test_variety_thresholds_each_trigger_alone():
    ref = _values(generate_config_format_pairs(1500, random.Random("test:ref")))
    rng = random.Random(3)
    long_only = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) for _ in range(900)]
    rep = an.variety_report(long_only, ref)
    assert rep["length_tvd"] > an.Q2_LEN_TVD and rep["narrower"] is True and rep["ttr"] > 0.5 * rep["ref_ttr_matched"]


def test_best_round_ties_go_to_earliest():
    rounds = [{"round": 1, "base_val_accuracy": 0.5}, {"round": 2, "base_val_accuracy": 0.9},
              {"round": 3, "base_val_accuracy": 0.9}]
    assert an.best_round(rounds)["round"] == 2 and an.best_round([]) is None


def _items(n_right, n_total):
    return [["q%d" % i, "g", "g" if i < n_right else "w"] for i in range(n_total)]


def _stage(R, O, V=0.9, rounds_extra=()):
    r = {"round": 1, "base_val_accuracy": V, "oracle_accuracy": 0.0, "V": _items(9, 10), "O20": _items(0, 20),
         "O100": _items(int(O * 100) if O else 0, 100), "R100": _items(int(R * 100), 100)}
    return {"rounds": [r, *rounds_extra]}


def test_q3_stage_readings():
    assert an.q3_stage(_stage(0.9, 0.0))["reading"] == "supported"
    assert an.q3_stage(_stage(0.2, 0.0))["reading"] == "not vocabulary-bound"
    assert an.q3_stage(_stage(0.5, 0.0))["reading"] == "neither"
    assert an.q3_stage(_stage(0.7, 0.4))["reading"] == "neither"  # gap 0.3 + a bit < 0.40 once O120 is used
    assert an.q3_stage({"rounds": []})["valid"] is False
    no_r = _stage(0.9, 0.0)
    no_r["rounds"][0]["R100"] = []
    assert an.q3_stage(no_r)["valid"] is False


def test_q3_overall_rule_counts_only_valid_stages():
    s, n, x = {"valid": True, "reading": "supported"}, {"valid": True, "reading": "neither"}, {"valid": False}
    assert an.q3_overall([s, s, s, n])["verdict"] == "supported"
    assert an.q3_overall([s, s, n, n])["verdict"] == "inconclusive"
    assert an.q3_overall([s, n, n, n])["verdict"] == "not supported"
    assert an.q3_overall([n, n, n, n])["verdict"] == "not supported"
    assert an.q3_overall([s, s, x, x])["verdict"] == "inconclusive" and an.q3_overall([s, s, x, x])["stages_valid"] == 2


def _cfg_stage(wrong_gots, pool_pairs, seeds_values=(), recomb_right=90):
    o20 = [[Q, GOLD, got] for got in wrong_gots[:20]] + [[Q, GOLD, GOLD]] * max(0, 20 - len(wrong_gots))
    r = {"round": 1, "base_val_accuracy": 0.95, "oracle_accuracy": 0.0, "V": _items(19, 20), "O20": o20,
         "O100": [[Q, GOLD, "<zog=de;flim=abc;quib=fgh>"]] * 100, "R100": _items(recomb_right, 100)}
    return {"acq": {"status": "done"}, "registered": False, "rounds": [r], "seed_values": list(seeds_values),
            "pool": [{"call": 1, "examples": pool_pairs}]}


def test_analyze_end_to_end_on_a_synthetic_run():
    pool = generate_config_format_pairs(60, random.Random("test:pool"))
    stage = _cfg_stage(["<zog=abc;flim=de;quib=fghi>"] * 20, [list(p) for p in pool])
    date_stage = {"acq": {"status": "done"}, "registered": True,
                  "rounds": [{"round": 1, "V": _items(10, 10), "O20": _items(15, 20), "O100": _items(80, 100)}],
                  "pool": [{"call": 1, "examples": [["Convert 2001-02-03 to the Krishna calendar format", "03-02-2001"],
                                                      ["Convert 1999-12-31 to the Krishna calendar format", "31-12-1999"]]}]}
    results = {"replicates": [{"rep": 100, "status": "done", "stages": {"date_format": date_stage, "config_format": stage}},
                              {"rep": 101, "status": "not_run"}]}
    out = an.analyze(results)
    a = out["config"]["100"]
    assert a["q1_counts"] == {"assignment": 20, "value_copy": 100} and a["q1_reading"] == "value-copy dominant"
    assert out["q1_pooled"]["reading"] == "value-copy dominant" and a["q3"]["reading"] == "supported"
    assert a["q2"]["n_values"] == 180 and a["q2"]["oracle_value_coverage"] is not None
    assert out["date"]["100"]["pool"] == {"n_queries": 2, "distinct_years": 2, "distinct_months": 2, "distinct_days": 2}
    assert out["q3"]["stages_total"] == 1 and out["q3"]["verdict"] == "not supported"  # 1 stage cannot reach 3


def test_timeout_stage_is_dropped_from_q3_count():
    ok = _cfg_stage(["<zog=abc;flim=de;quib=fghi>"] * 20, [["Build a config block from: zog=a flim=b quib=c", "<zog=a;flim=b;quib=c>"]])
    results = {"replicates": [{"rep": 100, "status": "done", "stages": {"config_format": ok}},
                              {"rep": 101, "status": "done", "stages": {"config_format": {"acq": {"status": "timeout"}}}}]}
    out = an.analyze(results)
    assert out["q3"]["stages_total"] == 2 and out["q3"]["stages_valid"] == 1
