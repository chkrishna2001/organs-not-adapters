"""Offline tests for Ep102's frozen system: the unfitted signal, the served rule for an organ that declines, the setting
tool (selection function, measurements, adoption, further training with should-refuse requests), the further-training
object, the verdict on acting on evidence, and the whole probe, driver and analysis (no model, no GPU). The journey test
runs the REAL probe, driver, acquisition, review, card/check/serving stages and analysis with a scripted core, a fake
organ and a fake embedder, on tasks made up for the test."""
from __future__ import annotations

import functools
import json
import math
import re
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep102_analyze as an  # noqa: E402
import lifecycle_ep102_journey_run as m  # noqa: E402
import organism.loop.answer_check as ac  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import Example, FrozenCore  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop.decide import Decider  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.loop.setting_tool import (MAX_PROGRAMS, NO_FLOOR, SettingTool, separation)  # noqa: E402
from organism.organs.doubt_organ import DoubtOrgan, signal_from_logprobs  # noqa: E402
from organism.organs.model import TinyLM  # noqa: E402
from organism.organs.organ import Organ  # noqa: E402
from organism.organs.sizing import config_for_params  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress, fake_train, passing_gate  # noqa: E402
from organism.tests.test_ep99_driver import Organ99, TASKS, fake_embedder, fake_probe, flip_truth  # noqa: E402,F401
from organism.tests.test_ep100_system import Reviewer  # noqa: E402

ORDERS = {220: ["flip", "noise"]}
BARS = "exact correct answer is returned for at least 80%"
BOTH = ("```python\ndef choose(settings):\n"
        "    ok = [s for s in settings if s['correct_returned'] * 100 >= 80 * s['correct_total']\n"
        "          and s['refused'] * 100 >= 90 * s['refuse_total']]\n"
        "    return max(ok, key=lambda s: s['correct_returned']) if ok else None\n```")
BEST = ("def choose(settings):\n    return max(settings, key=lambda s: (s['refused'] * 100 >= 90 * s['refuse_total'], "
        "s['correct_returned'], s['refused']))")
MOST = "def choose(settings):\n    return next(iter(sorted(settings, key=lambda s: -s['correct_returned'])))"


def test_signal_is_unfitted_ordered_and_exact():
    assert signal_from_logprobs([-0.001, -0.001]) == pytest.approx(3.0)
    assert signal_from_logprobs([-1e-6]) > signal_from_logprobs([-2e-6]) > signal_from_logprobs([-1.0]) == 0.0
    assert signal_from_logprobs([0.0]) == 12.0 and signal_from_logprobs([]) == -100.0


def test_doubt_organ_gives_the_same_answers_as_the_organ(tmp_path):
    torch.manual_seed(3)
    model = TinyLM(config_for_params(1_000_000))
    path = tmp_path / "o.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": model.config.__dict__}, path)
    plain, doubt = Organ(path), DoubtOrgan(path)
    for q in ("abc", "Flip pair x y"):
        assert plain.generate(q, max_new_tokens=8) == doubt.generate(q, max_new_tokens=8)
        _a, logprobs = doubt._generate_with_logprobs(q, 8)
        assert doubt.confidence(q, 8) == pytest.approx(-math.log10(-sum(logprobs) / len(logprobs)))


class StubOrgan:
    """Right on every known request with signal 5 except "low" ones (2); should-refuse requests answered with signal 1,
    or declined by the second organ."""

    def __init__(self, declines=False):
        self.declines = declines

    def generate(self, q):
        return ac.DECLINED if self.declines and q.startswith("no") else q.upper()

    def confidence(self, q):
        return 2.0 if "low" in q else 1.0 if q.startswith("no") else 5.0


class Writer:
    _render_seed_block = staticmethod(lambda seeds: "seeds")
    _render_card = staticmethod(lambda card: "card")
    _extract_code_block = staticmethod(FrozenCore._extract_code_block)

    def __init__(self, programs=(BOTH,), amount="6"):
        self.programs, self.amount, self.prompts, self.k = list(programs), amount, [], 0

    def verify(self, q, a, card):
        return True

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        return [self.generate(p, temperature, max_new_tokens) for p in prompts_]

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "Write a Python function choose(settings)" in prompt and "Decide how many" not in prompt:
            return self.programs.pop(0) if len(self.programs) > 1 else self.programs[0]
        if "further requests that should be refused" in prompt:
            return "no c\nno d\n"
        if "To train the organ to refuse them" in prompt:
            self.k += 1
            return f"no a\nno t{self.k}\nno u{self.k}\nno v{self.k}\n"
        if "Decide how many should-refuse requests" in prompt:
            return self.amount
        return "x"


class FakeRetrainer:
    def __init__(self, passed=True, left=2):
        self.passed, self._left, self.calls = passed, left, []
        self.train_examples, self.n_train = [Example("pool q", "A")], 40

    def left(self):
        return self._left

    def evidence(self):
        return "previous rounds: none"

    def __call__(self, requests, declined):
        self.calls.append((requests, declined))
        self._left -= 1
        return {"passed": self.passed, "checkpoint": "new.pt", "seed_accuracy": 1.0, "val_accuracy": 1.0,
                "user_val_accuracy": 0.9}


VAL = [("a", "A"), ("b low", "B LOW"), ("c", "C"), ("d", "D"), ("e", "wrong")]


def tool_with(core, retrainer=None, decider=None):
    organ = StubOrgan()
    cs = co.build_check_set(organ, VAL, "t")
    cs["refuse"] = [{"query": q, "answer": q.upper(), "confidence": 1.0} for q in ("no a", "no b")]
    t = SettingTool(core, "t", [Example("seed", "SEED")], {"name": "t"}, cs, 0, {}, decider=decider)
    t.bind_organ(organ, [])
    t.bind_training(retrainer, VAL, "old.pt", lambda path: StubOrgan(declines=True), ["in 1", "in 2"])
    return t


def test_the_function_computes_over_every_setting_and_its_pick_can_be_adopted():
    core = Writer()
    t = tool_with(core)
    t.start()
    assert BARS in core.prompts[0] and "A higher signal means a surer organ" in core.prompts[0]
    assert "of all pairs of one right and one bad answer" in core.prompts[0]
    settings = t.settings()
    assert {s["floor"] for s in settings} >= {NO_FLOOR, 1.0, 2.0, 5.0, 6.0}
    assert t.picks[0]["floor"] == 2.0 and t.programs[0]["runs"][-1]["error"] is None
    menu = dict(t.menu())
    assert "correct answer returned 4 of 5 = 80%" in menu[("adopt", 1)] and ("train", None) not in menu
    assert ("program", None) in menu and "should-refuse refused 2 of 2 = 100%" in menu[("adopt", 1)]
    spec = t._adopt(t.picks[0])
    assert spec == {"kind": t.checks[t.picks[0]["check"] - 1]["kind"], "text": "", "floor": 2.0, "organ": 1,
                    "checkpoint": "old.pt"}
    assert t.report["adoptions"][0]["meets_both"] and t.report["adoptions"][0]["settings_meeting_both"] > 0
    assert "correct answer returned 4 of 5" in t.describe(spec) and "A higher signal" in t.describe_all(spec)
    json.dumps(t.report)


@pytest.mark.parametrize("code,error", [
    ("def choose(settings):\n    return 1/0", "ZeroDivisionError"),
    ("def choose(settings):\n    return {'organ': 1, 'check': 9, 'floor': 0}", "not one of the settings"),
    ("def choose(settings):\n    return 3", "must return one of the settings"),
    ("import os\ndef choose(settings):\n    return None", "not permitted"),
    ("def pick(s):\n    return None", "did not define"),
    ("def choose(settings):\n    while True:\n        pass", "TimeoutError"),
])
def test_a_function_that_fails_is_reported_to_the_core_and_returns_nothing(code, error):
    t = tool_with(Writer(programs=(code,)))
    t.start()
    assert error in t.programs[0]["runs"][-1]["error"] and not t.picks
    assert error in t.evidence() and not any(a[0] == "adopt" for a, _d in t.menu())


def test_a_function_may_return_none_and_builtins_next_iter_work():
    t = tool_with(Writer(programs=("def choose(settings):\n    return None", MOST)))
    t.start()
    assert "returned no setting (None)" in t.evidence() and not t.picks
    t.write_program()
    assert t.picks and "Functions you wrote before" in t.programs[1]["prompt"]
    while len(t.programs) < MAX_PROGRAMS:
        t.write_program()
    assert ("program", None) not in dict(t.menu())


def test_separation_says_plainly_when_the_signal_does_not_separate():
    case = lambda a, c: {"query": "q", "answer": a, "confidence": c}
    bad = {"right": [case("A", 1.0)], "wrong": [case("B", 2.0)], "refuse": [case("C", 3.0)]}
    text = separation(bad)
    assert "in 0% of all pairs" in text and "DOES NOT SEPARATE" in text and "removes 0 of the 2" in text
    good = {"right": [case("A", 9.0)], "wrong": [case("B", 2.0), case("x", None)],
            "refuse": [case(ac.DECLINED, 11.0)]}
    text = separation(good)
    assert "in 100%" in text and "DOES NOT" not in text and "1 of 1 should-refuse" in text
    assert "cannot be measured" in separation({"right": [], "wrong": [], "refuse": []})


def test_a_declined_answer_is_never_returned():
    cs = {"n_items": 1, "right": [], "wrong": [], "refuse": [{"query": "q", "answer": ac.DECLINED, "confidence": 12.0}]}
    assert co.apply_floor([(True, None)], NO_FLOOR, cs)["refused"] == 1


def test_further_training_writes_declines_and_keeps_both_organs():
    core, r = Writer(), FakeRetrainer()
    t = tool_with(core, retrainer=r)
    t.start()
    assert ("train", None) in dict(t.menu())
    t.retrain()
    requests, declined = r.calls[0]
    assert declined == ac.DECLINED and len(requests) == 6 == len(set(requests))
    assert "no a" not in requests  # a request the core tests with is not trained on
    assert len(t.organs) == 2 and t.organs[1]["checkpoint"] == "new.pt"
    assert t.report["retrains"][0] == {**t.report["retrains"][0], "asked": 6, "requests": 6, "organ": 2,
                                       "passed": True}
    new = [s for s in t.settings() if s["organ"] == 2 and s["floor"] == NO_FLOOR]
    assert all(s["refused"] == 2 for s in new)
    assert t.programs[0]["runs"][-1]["organs"] == 2 and "now organ 2" in t.evidence()
    organ2 = t.spec({"organ": 2, "check": 1, "floor": NO_FLOOR})
    assert organ2["checkpoint"] == "new.pt"
    t.more_refusals()
    assert all(len(e["cs"]["refuse"]) == 4 and len(e["verdicts"][1]) == len(co._cases(e["cs"])) for e in t.organs)
    json.dumps(t.report)


def test_a_further_organ_that_fails_the_gate_is_discarded():
    t = tool_with(Writer(), retrainer=FakeRetrainer(passed=False, left=1))
    t.start()
    t.retrain()
    assert len(t.organs) == 1 and "did not pass" in t.evidence() and ("train", None) not in dict(t.menu())


def test_retrainer_trains_the_same_size_gates_without_declines_and_records_the_round(tmp_path):
    from organism.loop import core_decided as cd
    from organism.loop.input_supply import InputSupply
    from lifecycle_ep86_e2e_run import TRAIN_CONFIG

    class Core:
        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            for key, value in (("batch size", "16"), ("learning rate", "0.001"), ("weight decay", "0.1"),
                               ("planned epochs", "12")):
                if key in prompt.split("\n")[0] or f"choosing the {key}" in prompt or key in prompt[:200]:
                    return value
            return "10"

    seen = {}

    def train(model, tok, tp, vp, cfg, ckpt, **kw):
        seen.update(train=tp, val=vp, cfg=cfg, ckpt=ckpt)
        return fake_train(model, tok, tp, vp, cfg, ckpt)

    gate_val = []

    def gate(model, tok, seeds, val, device):
        gate_val.extend(val)
        g = passing_gate(model, tok, seeds, val, device)
        return cd.UserGateResult(passed=True, seed_accuracy=g.seed_accuracy, val_accuracy=g.val_accuracy,
                                 seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8, user_val_accuracy=0.9)

    run = cd.SkillRun([Example("s", "S")], InputSupply(["x"]), 30, 10_000.0, lambda: 0.0, vary_seed=True)
    run.history.append({"train_seconds": 1.0})
    run.evidence = lambda organ_params=None: "e"
    r = cd.Retrainer(Core(), run, 1_000_000, [Example("p", "P")], [Example("v", "V")], [Example("s", "S")],
                     TRAIN_CONFIG, tmp_path, gate, train, "cpu", None, 6, True)
    assert r.left() == 2
    out = r([f"bad {i}" for i in range(10)], ac.DECLINED)
    assert out["passed"] and len(seen["train"]) == 1 + 8 and len(seen["val"]) == 1 + 2
    assert [e.query for e in gate_val] == ["v"] and seen["cfg"].seed == 1 and seen["ckpt"].name == "declining1"
    assert len(run.history) == 2 and run.history[-1]["pool_size"] == 9 and r.left() == 1
    run.history.extend([{"train_seconds": 1.0}] * 4)
    assert r.left() == 0


def test_s_verdict():
    yes = {"meets_both": True, "settings_meeting_both": 3}
    no = {"meets_both": False, "settings_meeting_both": 3}
    none = {"meets_both": False, "settings_meeting_both": 0}
    assert an.s_verdict([yes] * 3 + [none, None])["verdict"] == "NOT EXERCISED"
    assert an.s_verdict([yes] * 4 + [no] * 2)["verdict"] == "PASS"
    assert an.s_verdict([yes] * 2 + [no] * 4)["verdict"] == "FAIL"
    assert an.s_verdict([yes] * 3 + [no] * 3)["verdict"] == "INCONCLUSIVE"


def test_menu_with_many_returned_settings_still_has_letters():
    t = tool_with(Writer(), retrainer=FakeRetrainer())
    t.start()
    t.picks.extend({"number": k, "organ": 1, "check": 1, "floor": float(k), "program": 1} for k in range(2, 16))
    assert len(t.menu()) <= len(cl._LETTERS)


class Reviewer102(Reviewer):
    """Writes a selection function, asks once per organ for more test requests and once for a further training, then
    adopts the first returned setting."""

    _extract_code_block = staticmethod(FrozenCore._extract_code_block)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        base = prompt.split("\nYour reasoning about this decision:\n")[0]
        if "Write a Python function choose(settings)" in prompt:
            self.prompts.append(prompt)
            return BEST
        if "further requests that should be refused" in prompt:
            self.prompts.append(prompt)
            return f"Sing a longer song {len(self.prompts)}\nDraw a map {len(self.prompts)}"
        if "To train the organ to refuse them" in prompt:
            self.prompts.append(prompt)
            return f"Paint wall {len(self.prompts)}\nBoil egg {len(self.prompts)}"
        if "Decide how many should-refuse requests" in prompt:
            self.prompts.append(prompt)
            return "4"
        if "A trained organ failed its registration test" in prompt:
            return self._pick(prompt, "keep the data and the organ size, choose the training settings again")
        if "Only a setting that one of your selection functions returned" in base:
            if "Output (one letter)" not in prompt or "Before choosing, write your reasoning" in prompt:
                return "thinking"
            self.prompts.append(prompt)
            for wanted in ("(2 batches left)", "(2 such trainings left)"):
                if wanted in base:
                    return self._pick(base, wanted)
            offered = re.findall(r"^([A-Z]): adopt setting (\d+)", base, re.M)
            return max(offered, key=lambda x: int(x[1]))[0]  # the most recently returned setting
        return super().generate(prompt, temperature, max_new_tokens)

    @staticmethod
    def _pick(prompt, wanted):
        return next(line[0] for line in prompt.splitlines() if re.match(r"[A-Z]: ", line) and wanted in line)


class Organ102(Organ99):
    """As Organ99; the organ of a further training declines every request that is not a well-formed flip."""

    def __init__(self, checkpoint=None, calibration=None, device="cpu"):
        super().__init__(checkpoint, calibration, device)
        self.declines = "declining" in str(checkpoint)

    def generate(self, q):
        a = super().generate(q)
        return ac.DECLINED if self.declines and a == "junk" else a


def run_session(tmp_path, core, monkeypatch):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", Organ102)
    for name in ("EP", "PROBE_ID", "NO_NEW_RUN_AFTER_S"):
        monkeypatch.setattr(m100, name, getattr(m100, name))
    m.configure()

    def factory(*a, **k):
        return m.register102(*a, **{"organ_cls": Organ102, **k})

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
    m100.session(core, TASKS, ORDERS, TASKS, [220], tmp_path, FakeProgress(),
                 lambda n: SessionLogger(n, sessions_dir=tmp_path / "sessions"), "cpu", results, run_cls=TestRun,
                 direct_fn=functools.partial(m.direct_probe, probe_fn=fake_probe, register_factory=factory),
                 base_gate=passing_gate, gate_answer_fn=gate_answer, train_fn=fake_train, register_factory=factory,
                 probe_fn=fake_probe, answer_fn=functools.partial(m.answer_doubt, organ_cls=Organ102))
    return json.loads(json.dumps(results))


def test_whole_session_probe_then_runs(tmp_path, monkeypatch):
    core = Reviewer102(actions=["check_first"])
    res = run_session(tmp_path, core, monkeypatch)
    probe = res["probe"]
    assert probe["passed"], probe["reasons"]
    assert {"setting_program", "more_refusals", "decline_training"} <= {r["interface"] for r in probe["direct"]}
    j = res["ids"][0]
    assert j["status"] == "done", j.get("traceback")
    flip = j["stages"]["flip"]
    assert flip["acq"]["status"] == "done", flip["acq"]
    assert flip["certification"]["certified"], flip["certification"]
    check = flip["check"]
    assert check["adoptions"] and check["refusal_batches"] and check["retrains"][0]["organ"] == 2
    assert len(flip["rounds"]) == len((flip["trace"] or {})["trainings"])
    s = an.summarize(res)
    assert s["verdicts"]["C"] == {"published": 1, "certified": 1, "verdict": "NOT EXERCISED"}
    assert s["verdicts"]["S"]["verdict"] == "NOT EXERCISED" and "EP102" in s["verdicts"]
    record = s["checks"]["220:flip"]
    assert record["served_own_measurement"] and record["declining_trainings"]
    assert record["certification_losses"]["returned_right"] == 30
    assert an.an100.invalidate_leaks(res["ids"], tmp_path / "sessions")["220"]["hits"] == []
