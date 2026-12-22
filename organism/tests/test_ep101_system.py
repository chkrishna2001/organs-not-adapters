"""Offline tests for Ep101's frozen system: the check evidence (projections, floor table, extra should-refuse requests,
served counts next to the bars), the differing trainer seed, the verdict on the check stage, and the whole probe, driver
and analysis (no model, no GPU). The journey test runs the REAL probe, driver, acquisition, review, card/check/serving
stages and analysis with a scripted core, a fake organ and a fake embedder, on tasks made up for the test."""
from __future__ import annotations

import functools
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep101_analyze as an  # noqa: E402
import lifecycle_ep101_journey_run as m  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop.check_evidence import (MAX_REFUSAL_BATCHES, ProjectedCheckTool, floor_ladder,  # noqa: E402
                                          score_text)
from organism.loop.decide import Decider  # noqa: E402
from organism.loop.served_loop import serve_menu  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress, fake_train, passing_gate  # noqa: E402
from organism.tests.test_ep99_driver import Organ99, TASKS, fake_embedder, fake_probe, flip_truth  # noqa: E402,F401
from organism.tests.test_ep100_system import Reviewer  # noqa: E402

ORDERS = {210: ["flip", "noise"]}
BARS = "exact correct answer is returned for at least 80%"


class Organ101:
    """Right on every known request with confidence 0.9, except "low" ones (0.6); refusals answered at 0.7."""

    def generate(self, q):
        return q.upper()

    def confidence(self, q):
        return 0.6 if "low" in q else 0.7 if q.startswith("no") else 0.9


class Writer:
    def __init__(self, replies=("0.8",), more="no c\nno d\nno a\n"):
        self.replies, self.more, self.prompts = list(replies), more, []

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        return [self.generate(p, temperature, max_new_tokens) for p in prompts_]

    def _render_seed_block(self, seeds):
        return "seeds"

    def _render_card(self, card):
        return "card"

    def verify(self, q, a, card):
        return not q.startswith("no")

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "further requests that should be refused" in prompt:
            return self.more
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def case(q, conf):
    return {"query": q, "answer": q.upper(), "confidence": conf}


def tool_with(core, decider=None):
    cs = {"n_items": 5, "right": [case("a", 0.9), case("b low", 0.6), case("c", 0.9), case("d", 0.95)],
          "wrong": [case("e", 0.5)], "refuse": [case("no a", 0.7), case("no b", 0.99)]}
    t = ProjectedCheckTool(core, "t", [Example("a", "A")], {"name": "t"}, cs, 0, {}, decider=decider,
                           templates=co.REFUSAL_CHECK_TEMPLATES)
    t.bind_organ(Organ101(), [Example("a", "A")])
    return t


def test_projection_table_and_options_show_counts_against_the_bars():
    core = Writer()
    t = tool_with(core)
    t.start()
    assert t.floor == 0.8
    floor_prompt = core.prompts[0]
    assert BARS in floor_prompt and "floor 0.0 -> check 1: 4 (80%), 2 (100%); check 2: 4 (80%), 0 (0%)" in floor_prompt
    fields = t.decision_fields()["evidence"]
    assert "check 2: correct answer returned 3 of 5 = 60%, needed 80%; should-refuse refused 1 of 2 = 50%, needed 90%" \
        in fields
    assert "1 because the organ's answer differs from your label, 1 rejected by the floor, 0 rejected" in fields
    assert "(current floor)" in fields
    menu = dict((a, d) for a, d in t.menu())
    assert "returned 3 of 5 = 60%" in menu[("adopt", 2)] and ("refusals", None) in menu
    assert floor_ladder(t.cs, 0.8) == sorted({0.0, 0.8, 0.5, 0.6, 0.7, 0.9, 0.95, 0.99})
    assert "floor 0.99" in t.describe_all(t.spec(1)) and "What would reach the user" in t.describe_all(None)


def test_more_refusals_adds_new_requests_measures_every_check_and_is_capped():
    core = Writer()
    t = tool_with(core)
    t.start()
    before = dict(t.checks[1]["measure"])
    assert t.more_refusals() == 2  # "no a" was already written
    assert [x["query"] for x in t.cs["refuse"]] == ["no a", "no b", "no c", "no d"]
    after = t.checks[1]["measure"]
    assert after["n_refuse"] == 4 and after["refused"] == before["refused"] + 2  # confidence 0.7 below floor 0.8
    assert after["accepted_right"] == before["accepted_right"] and t.checks[0]["measure"]["refused"] == 4
    assert all(len(v) == 4 + 1 + 4 for v in t.verdicts.values())
    assert "no b" in core.prompts[-1]
    t.more_refusals()
    assert t.refusal_batches == MAX_REFUSAL_BATCHES and ("refusals", None) not in [a for a, _d in t.menu()]
    assert t.report["refusal_batches"][1]["added"] == 0


def test_choosing_more_refusals_then_adopting_records_what_was_adopted():
    class Picks(Decider):
        script = ["refusals", "adopt"]

        def menu(self, core, kind, template, menu, logger, round_number, fields):
            want = self.script.pop(0)
            assert BARS in template
            return next(a for a, _d in menu if a[0] == want and a[1] in (None, 2))

        def number(self, *a, **k):
            return 0.8

    t = tool_with(Writer(), decider=Picks(0))
    t.start()
    spec = t.choose()
    assert spec == {"kind": "accept_all", "text": "", "floor": 0.8}
    assert t.report["adoptions"] == [{"number": 2, "kind": "accept_all", "floor": 0.8, "n_items": 5,
                                      "accepted_right": 3, "n_right": 4, "refused": 3, "n_refuse": 4}]


def test_every_menu_fits_the_letters():
    t = tool_with(Writer())
    t.start()
    while len(t.checks) < co.MAX_CHECKS:
        assert len(t.menu()) <= len(cl._LETTERS)
        t.add("program", "def check(query, answer):\n    return True")
    assert len(t.menu()) <= len(cl._LETTERS)


def test_served_counts_next_to_the_bars_and_in_the_stop_option():
    scores = {"a": [23, 30, 29, 30], "b": [10, 10]}
    text = score_text(scores)
    assert "23 of 30 requests answered correctly (76%, needed 80%), 29 of 30" in text and "(96%, needed 90%)" in text
    assert "b: 10 of 10 requests answered correctly (100%)" in text
    configs = [{"number": 1, "version": 1, "scores": scores}]
    assert serve_menu(configs, 0)[0][1] == "stop here and serve configuration 1"
    assert "(76%, needed 80%)" in serve_menu(configs, 0, "a", score_text)[0][1]
    assert "b:" not in serve_menu(configs, 0, "a", score_text)[0][1]


def test_c_verdict():
    row = {"kind": "possible", "published": True, "outcome": "WORKING", "kept": True}
    miss = {**row, "kept": False, "outcome": "REFUSED"}
    assert an.c_verdict([row] * 3)["verdict"] == "NOT EXERCISED"
    assert an.c_verdict([row] * 4 + [miss] * 2)["verdict"] == "PASS"
    assert an.c_verdict([row] * 2 + [miss] * 4)["verdict"] == "FAIL"
    assert an.c_verdict([row] * 3 + [miss] * 3)["verdict"] == "INCONCLUSIVE"
    assert an.c_verdict([row] * 4 + [{**miss, "outcome": "INVALID"}, {**miss, "kind": "impossible"}])["published"] == 4


class Reviewer101(Reviewer):
    """Asks for more should-refuse requests once per organ before adopting, and fails the first gate once."""

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if "further requests that should be refused" in prompt:
            self.prompts.append(prompt)
            return f"Sing a longer song {len(self.prompts)}\nDraw a map {len(self.prompts)}"
        if "A trained organ failed its registration test" in prompt:
            return self._pick(prompt, "keep the data and the organ size, choose the training settings again")
        base = prompt.split("\nYour reasoning about this decision:\n")[0]
        if "Using the measurements, choose" in base and "Output (one letter)" in prompt \
                and "Before choosing, write your reasoning" not in prompt and "(2 batches left)" in base:
            self.prompts.append(prompt)
            return self._pick(base, "more requests that should be refused")
        return super().generate(prompt, temperature, max_new_tokens)


def run_session(tmp_path, core, monkeypatch):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", Organ99)
    monkeypatch.setattr(m100, "EP", m100.EP)
    monkeypatch.setattr(m100, "PROBE_ID", m100.PROBE_ID)
    m.configure()

    def factory(*a, **k):
        return m.register101(*a, **{"organ_cls": Organ99, "calibrate_fn": lambda o, p: orch.ConfidenceCalibration(), **k})

    class TestRun(m.Run):
        fit_fn = staticmethod(lambda model, tok, pairs, device: 0.5)

    gates: dict = {}

    def gate_answer(model, tok, q, d):
        if not q.startswith("Flip pair"):
            return "junk"
        gates[q] = gates.get(q, 0) + 1
        return flip_truth(q) if len(gates) > 60 or gates[q] > 1 else "junk"  # the first training of the run fails

    results = {"ids": [], "tasks": {n: t.kind for n, t in TASKS.items()},
               "orders": {str(k): v for k, v in ORDERS.items()}, "weights_verified_after": True}
    m100.session(core, TASKS, ORDERS, TASKS, [210], tmp_path, FakeProgress(),
                 lambda n: SessionLogger(n, sessions_dir=tmp_path / "sessions"), "cpu", results, run_cls=TestRun,
                 direct_fn=functools.partial(m.direct_probe, probe_fn=fake_probe, register_factory=factory),
                 base_gate=passing_gate, gate_answer_fn=gate_answer, train_fn=fake_train, register_factory=factory,
                 probe_fn=fake_probe)
    return json.loads(json.dumps(results))


def test_whole_session_probe_then_runs(tmp_path, monkeypatch):
    core = Reviewer101(actions=["check_first"])
    res = run_session(tmp_path, core, monkeypatch)
    probe = res["probe"]
    assert probe["passed"], probe["reasons"]
    assert "more_refusals" in {r["interface"] for r in probe["direct"]}
    j = res["ids"][0]
    assert j["status"] == "done", j.get("traceback")
    flip = j["stages"]["flip"]
    assert flip["acq"]["status"] == "done", flip["acq"]
    assert flip["certification"]["certified"], flip["certification"]
    assert flip["check"]["adoptions"] and flip["check"]["refusal_batches"]
    s = an.summarize(res)
    assert s["verdicts"]["C"] == {"published": 1, "certified": 1, "verdict": "NOT EXERCISED"}
    assert "EP101" in s["verdicts"] and "EP100" not in s["verdicts"]
    record = s["checks"]["210:flip"]
    assert record["served_own_measurement"] and record["served_returns_none_on_own_data"] is False
    assert record["certification_losses"]["returned_right"] == 30 and record["refusals_added"]
    seeds = s["seeds"]["210:flip"]
    assert seeds == list(range(len(seeds))) and seeds
    served = [p for p in core.prompts if p.startswith("You decide how the organ")]
    assert served and "needed 80%" in served[-1] and "What each confidence floor would give" in served[-1]
    assert an.an100.invalidate_leaks(res["ids"], tmp_path / "sessions")["210"]["hits"] == []


def test_each_training_has_its_own_seed_and_the_evidence_says_so():
    from organism.loop import core_decided as cd
    from organism.loop.input_supply import InputSupply

    plain = cd.SkillRun([Example("a", "b")], InputSupply(["x"]), 30, 100.0, lambda: 0.0)
    varied = cd.SkillRun([Example("a", "b")], InputSupply(["x"]), 30, 100.0, lambda: 0.0, vary_seed=True)
    assert "new random seed" not in plain.evidence() and "new random seed" in varied.evidence()
    row = {"round": 1, "organ_params": 1, "pool_size": 2, "batch_size": 8, "lr": 0.001, "weight_decay": 0.0,
           "planned_epochs": 10, "epochs": 10, "best_val_loss": 0.1, "stop_reason": "x", "seed_accuracy": 1.0,
           "pool_val_accuracy": 1.0, "user_val_accuracy": 0.5, "label_seconds": 1.0, "train_seconds": 1.0, "seed": 0}
    varied.history.append(row)
    assert "random seed of each round (round: seed): 1: 0" in varied.evidence()
    assert re.search(r"seed of each round", plain.evidence()) is None


def test_bar_templates_only_add_the_bars():
    for old, new in ((prompts.CHECK_FLOOR_REFUSAL_TEMPLATE, prompts.CHECK_FLOOR_BAR_TEMPLATE),
                     (prompts.CHECK_DECIDE_REFUSAL_TEMPLATE, prompts.CHECK_DECIDE_BAR_TEMPLATE)):
        assert new.replace(f" {prompts._USER_BARS}", "") == old
    from organism.loop.certify import BAR_CORRECT_PERCENT, BAR_REFUSED_PERCENT

    assert f"{BAR_CORRECT_PERCENT}%" in prompts._USER_BARS and f"{BAR_REFUSED_PERCENT}%" in prompts._USER_BARS


@pytest.mark.parametrize("reply", ["", "no a"])
def test_a_probe_that_gets_no_new_refusal_request_fails(reply):
    t = tool_with(Writer(more=reply))
    t.start()
    assert t.more_refusals() == 0
