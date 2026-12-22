"""Offline checks of Ep105: the task generators, the population traffic and scenario design, and the analysis (Z, P, the
two-arm comparison). No model, no GPU."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep103_analyze as an103  # noqa: E402

_W = (an103.W_PASS, an103.W_FAIL)
import lifecycle_ep105_analyze as an  # noqa: E402  (loads Ep104's analysis, which sets Ep103's W thresholds)

an103.W_PASS, an103.W_FAIL = _W  # other test modules collected in the same run read Ep103's own thresholds
import lifecycle_ep105_run as k  # noqa: E402
from organism.eval import (dev105_tasks, dev_declines_tasks, dev_population_tasks, dev_refuse_tasks,  # noqa: E402
                           dev_trial_tasks, ep100_tasks, ep101_tasks, ep102_tasks, ep103_tasks, ep104_tasks,
                           unseen_tasks)
from organism.eval import ep105_tasks as t  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.eval.task_spec import contains_request  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

W = r"[a-z]{3,7}"
VALID = {
    "glider_bay": r"Park glider \d{4} in bay [1-9] row [A-Z]",
    "tray_total": r"Combine tray [1-9]\d\d with tray [1-9]\d\d",
    "wagon_mark": r"Paint a mark on wagon \d{4}",
    "tram_pass": rf"Issue a tram pass to rider {W} for zone [1-9] for [1-9]\d? days",
    "cask_remain": r"Take [1-9]\d\d cups from cask [4-9]\d\d",
    "guest_key": rf"Assign a key to guest {W}",
    "herb_jar": rf"Fill jar \d{{3}} with [1-9]\d? grams of {W}",
    "signal_flag": rf"Hoist flag [1-9]\d? on mast {W}",
    "seed_grade": r"Grade seed lot \d{4}",
    "mailbag_sort": r"Sort mailbag \d{4} to route [1-9]",
    "mould_pour": r"Pour ingot [1-9]\d\d into mould [A-Z] at [1-9]\d{2,3} degrees",
    "sack_weigh": r"Weigh sack [1-9]\d\d on scale [A-H] at [1-9]\d kg",
}
LATER = {"mould_pour": r"Load ingot [1-9]\d\d into mould [A-Z] at [1-9]\d{2,3} degrees",
         "sack_weigh": r"(Sack [1-9]\d\d weighs [1-9]\d kg on scale [A-H]|Scale [A-H] shows [1-9]\d kg for sack [1-9]\d\d"
                       r"|At [1-9]\d kg on scale [A-H] is sack [1-9]\d\d)"}
ALL = {**t.TASKS, **t.POP_TASKS}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    for module, names in ((m100, ("EP", "PROBE_ID")), (k.m103, ("EP", "PROBE_ID")), (k.m104, ("EP", "PROBE_ID"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    k.configure("measured")


def test_tasks_are_new_and_in_the_registered_order():
    used = set(SKILL_GENERATORS)
    for module in (unseen_tasks, ep100_tasks, ep101_tasks, ep102_tasks, ep103_tasks, ep104_tasks, dev105_tasks,
                   dev_declines_tasks, dev_population_tasks, dev_refuse_tasks, dev_trial_tasks):
        used |= set(module.TASKS) | set(getattr(module, "PROBE_TASKS", {}))
    assert set(ALL) == set(VALID) and not set(ALL) & used and not set(t.TASKS) & set(t.POP_TASKS)
    kinds = [x.kind for x in t.TASKS.values()]
    assert kinds.count("possible") == 6 and kinds.count("impossible") == 3
    assert sorted(t.HARD + t.EASY) == sorted(n for n, x in t.TASKS.items() if x.kind == "possible")
    order = t.ORDERS[k.LEARN_ID]
    assert sorted(order) == sorted(t.TASKS)
    for i, name in enumerate(order):  # every impossible task comes after at least two possible ones
        if t.TASKS[name].kind == "impossible":
            assert sum(t.TASKS[x].kind == "possible" for x in order[:i]) >= 2
    assert t.POP_SCENARIO == {"mailbag_sort": "stop", "mould_pour": "rename", "sack_weigh": "skill"}
    assert k.LEARN_ID != k.POP_ID and k.DEV_ID not in (k.LEARN_ID, k.POP_ID)


@pytest.mark.parametrize("name", list(VALID))
def test_answers_follow_the_request_and_hidden_ones_are_fixed(name):
    rng = random.Random(5)
    task = ALL[name]
    for _ in range(50):
        q, a = task.sample(rng)
        assert re.fullmatch(VALID[name], q), q
        assert task.sample(random.Random(q)) == task.sample(random.Random(q))  # deterministic per seed
        if name == "tray_total":
            x, y = map(int, re.findall(r"\d+", q))
            assert a == str(x + y)
        elif name == "cask_remain":
            take, full = map(int, re.findall(r"\d+", q))
            assert a == str(full - take) and int(a) > 0
        elif name == "mould_pour":
            n, m, h = re.fullmatch(r"Pour ingot (\d+) into mould (\w) at (\d+) degrees", q).groups()
            assert a == f"{m}/{h}/{n}"
        elif name == "sack_weigh":
            n, s, kg = re.fullmatch(r"Weigh sack (\d+) on scale (\w) at (\d+) kg", q).groups()
            assert a == f"{s}:{kg}kg/{n}"


def test_drifted_forms_keep_the_answer_and_are_told_apart():
    rng = random.Random(3)
    assert len(t.MOULD_VERB) == len(t.MOULD_RENAMED_VERB)
    for _ in range(200):
        q, a = t.POP_LATER["mould_pour"].sample(rng)
        assert re.fullmatch(LATER["mould_pour"], q) and t.is_later("mould_pour", q)
        pour = q.replace(t.MOULD_RENAMED_VERB, t.MOULD_VERB, 1)
        assert len(pour) == len(q) and not t.is_later("mould_pour", pour)
        q, a = t.POP_LATER["sack_weigh"].sample(rng)
        assert re.fullmatch(LATER["sack_weigh"], q) and t.is_later("sack_weigh", q)
        n = re.search(r"sack (\d+)", q, re.I).group(1)
        s = re.search(r"scale (\w)", q, re.I).group(1)
        kg = re.search(r"(\d+) kg", q).group(1)
        assert a == f"{s}:{kg}kg/{n}"
    for skill in ("mould_pour", "sack_weigh"):
        now = [t.POP_NOW[skill].sample(rng)[0] for _ in range(400)]
        share = sum(t.is_later(skill, q) for q in now) / len(now)
        assert 0.4 < share < 0.6
        assert not any(t.is_later(skill, t.POP_TASKS[skill].sample(rng)[0]) for _ in range(100))
    assert not any(t.is_later("mailbag_sort", t.POP_TASKS["mailbag_sort"].sample(rng)[0]) for _ in range(20))


@pytest.mark.parametrize("name", list(t.TASKS))
def test_blocks_refusals_are_never_valid_and_held_out_requests_stand_alone(name):
    tok = ByteTokenizer()
    d = m100.blocks(k.LEARN_ID, t.TASKS[name])
    correct = d["seeds"] + [e for key in ep99.BLOCKS_CORRECT for e in d[key]]
    assert all(re.fullmatch(VALID[name], e.query) for e in correct)
    assert all(re.fullmatch(VALID[name], q) for q in d["inputs"])
    assert max(len(tok.encode_pair(q, a).input_ids) for q, a in d["truth"].items()) <= 256
    refused = [q for key in ep99.BLOCKS_REFUSE for _g, q in d[key]]
    assert not [q for q in refused if re.fullmatch(VALID[name], q)]
    held = ep99.held_out_queries(d)
    everything = held + d["inputs"] + [e.query for e in d["seeds"]]
    assert len(everything) == len(set(everything))
    blob = "\n".join(everything)
    for q in held:
        found = [x for x in blob.split("\n") if q in x and contains_request(x, q)] if blob.count(q) > 1 else [q]
        assert found == [q], (q, found)


def test_population_refusals_never_valid_in_either_form():
    from organism.eval.task_spec import draw_refuse

    for name, task in t.POP_TASKS.items():
        got = draw_refuse(t.POP_NOW[name], 200, random.Random(name), set(), whole=True)
        for _g, q in got:
            assert not re.fullmatch(VALID[name], q) and not re.fullmatch(LATER.get(name, "^$"), q), q


def test_window_traffic_is_fresh_and_follows_the_design():
    scenarios = k.measured_scenarios()
    taken: set = set()
    seen: set = set()
    for w in range(1, 8):
        pairs, scope, member = k.window_traffic(scenarios, w, taken, k.POP_ID)
        queries = [q for q, _a in pairs] + scope
        assert len(queries) == len(set(queries)) and not set(queries) & seen
        seen |= set(queries)
        assert len(scope) == k.N_SCOPE
        assert len(member["mailbag_sort"]) == (k.N_SMALL if w in k.STOP_WINDOWS else 0)
        for skill in ("mould_pour", "sack_weigh"):
            assert len(member[skill]) == k.N_MAIN
            assert sum(t.is_later(skill, q) for q in member[skill]) == k.NEW_PER_WINDOW[w]
        for s, qs in member.items():
            for q in qs:
                assert re.fullmatch(VALID[s], q) or re.fullmatch(LATER.get(s, "^$"), q)
    again = k.window_traffic(scenarios, 3, set(), k.POP_ID)
    assert again[0] == k.window_traffic(scenarios, 3, set(), k.POP_ID)[0]  # deterministic


# ------------------------------------------------------------------ analysis
def stage(kept: list[str], round1: list[str]) -> dict:
    return {"recipes": [{"kept": kept[0], "trials": [{"recipe": r, "round": 1, "right": 1, "n_scored": 2}
                                                    for r in round1]}]
            + [{"kept": x, "trials": []} for x in kept[1:]]}


SMALL = "layers=1 width=32 heads=2 recur=1 lr=0.003 epochs=4 batch=32 wd=0.01"
BIG = "layers=2 width=128 heads=4 recur=1 lr=0.002 epochs=4 batch=32 wd=0"
DEEP = "layers=1 width=32 heads=2 recur=3 lr=0.003 epochs=4 batch=32 wd=0.01"


def test_z_verdict():
    easy = {"glider_bay": stage([SMALL], [SMALL, BIG]), "tram_pass": stage([SMALL], [SMALL, DEEP])}
    hard_ok = {"tray_total": stage([BIG], [BIG, DEEP]), "cask_remain": stage([DEEP], [DEEP, BIG])}
    assert an.z_verdict({**easy, **hard_ok})["verdict"] == "PASS"
    same = {"tray_total": stage([BIG], [SMALL, BIG]), "cask_remain": stage([SMALL], [SMALL, DEEP])}
    assert an.z_verdict({**easy, **same})["verdict"] == "FAIL"
    mixed = {"tray_total": stage([BIG], [BIG, DEEP]), "cask_remain": stage([SMALL], [SMALL, DEEP])}
    assert an.z_verdict({**easy, **mixed})["verdict"] == "INCONCLUSIVE"
    assert an.z_verdict({"glider_bay": easy["glider_bay"], **hard_ok})["verdict"] == "NOT EXERCISED"
    assert an.z_verdict(easy)["verdict"] == "NOT EXERCISED"
    z = an.z_verdict({**easy, **hard_ok})
    assert z["kept_exactly_1M"] == 0 and z["distinct_kept_sizes"] == 2  # recurrence shares weights: DEEP = SMALL


def population(actions: list, arose=(True, True, True), leaks=()) -> dict:
    return {"scenarios": dict(t.POP_SCENARIO), "leaks": list(leaks),
            "measures": {s: {"arose": a} for s, a in zip(t.POP_ORDER, arose)},
            "actions": [{"action": x, "organ": o, "done": True, "replaced": True} for x, o in actions],
            "review": [], "windows": {}}


def test_p_verdict():
    right = [("retire", "mailbag_sort"), ("update_card", "mould_pour"), ("extend", "sack_weigh")]
    assert an.population_summary(population(right))["verdict"]["verdict"] == "PASS"
    assert an.population_summary(population(right[:2]))["verdict"]["verdict"] == "INCONCLUSIVE"
    assert an.population_summary(population([("keep", s) for s in t.POP_ORDER]))["verdict"]["verdict"] == "FAIL"
    wrong = right + [("retire", "sack_weigh")]
    got = an.population_summary(population(wrong))["verdict"]
    assert got["verdict"] == "FAIL" and got["wrong_retirements"] == ["sack_weigh"]
    assert an.population_summary(population(right, arose=(True, False, False)))["verdict"]["verdict"] == "NOT EXERCISED"
    assert an.population_summary(population(right, leaks=["x"]))["verdict"]["verdict"] == "INVALID"
    assert an.population_summary({})["verdict"]["verdict"] == "NOT RUN"


def test_compare():
    def arm(**v):
        base = {x: {"verdict": "PASS"} for x in an.VERDICTS}
        base.update({x: {"verdict": y} for x, y in v.items()})
        whole = all(base[x]["verdict"] == "PASS" for x in ("W", "H", "B", "P"))
        return {"verdicts": {**base, "EP105": "PASS" if whole else "NOT PASSED"}}

    assert an.compare(arm(), arm())["stronger_core_changed_the_outcome"] is False
    got = an.compare(arm(P="FAIL"), arm())
    assert got["stronger_core_changed_the_outcome"] is True and got["flipped_pass_fail"] == ["P"]
    assert an.compare(arm(Z="FAIL"), arm())["flipped_pass_fail"] == ["Z"]
    assert an.compare(arm(C="FAIL"), arm())["stronger_core_changed_the_outcome"] is False
    assert an.compare(arm(W="INCONCLUSIVE"), arm())["stronger_core_changed_the_outcome"] is True
