"""Offline tests for Ep99's frozen system: the size tool, the card parser, the should-refuse check measurements, the
two-count serving score, certification, the driver and the analysis (no model, no GPU). The journey test runs the REAL
driver, acquisition, card/check/serving stages, route_query, answer_with_organ, SessionLogger and InputSupply with a
scripted core, a fake organ and a fake embedder, on tasks made up for the test (not the Ep99 tasks)."""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep99_analyze as an  # noqa: E402
import lifecycle_ep99_journey_run as m  # noqa: E402
import organism.loop.answer_check as ac  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
import organism.registry.registry as registry_module  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.task_spec import Task, draw_correct, draw_refuse  # noqa: E402
from organism.loop import size_tool  # noqa: E402
from organism.loop.certify import certify, meets_bars  # noqa: E402
from organism.loop.core_decided import NoDecision, SkillRun  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.served_loop import counts_text  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress, ScriptedCore, fake_train, passing_gate  # noqa: E402


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    monkeypatch.setattr(registry_module, "embed_texts", lambda texts: np.ones((len(texts), 4)) / 2.0)


def flip_truth(q):
    a, b = re.fullmatch(r"Flip pair (\w+) (\w+)", q).groups()
    return f"{b}+{a}"


def word(rng):
    return "".join(rng.choice("abcdefghijklmnop") for _ in range(6))


def flip_sample(rng):
    q = f"Flip pair {word(rng)} {word(rng)}"
    return q, flip_truth(q)


def noise_sample(rng):
    return f"Noise token {word(rng)}", word(rng)


def refuse_of(rng, group):
    return {"scope": "Tell me about", "malformed": "Flip pair", "operation": "Delete pair"}[group] + f" ?{word(rng)}"


TASKS = {"flip": Task("flip", "possible", flip_sample, refuse_of),
         "noise": Task("noise", "impossible", noise_sample, refuse_of)}
ORDERS = {190: ["flip", "noise"]}
CHECK = '```python\ndef check(query, answer):\n    m = re.fullmatch(r"Flip pair (\\w+) (\\w+)", query)\n' \
        '    return bool(m) and answer == m.group(2) + "+" + m.group(1)\n```'


class Core99(ScriptedCore):
    """The router says YES iff the query is the card's own wording. `check` is "program" or "accept_all"."""

    def __init__(self, check="program", sizes=("COST 2000000", "SIZE 7000000"), **kw):
        super().__init__(**kw)
        self.check, self.sizes, self.size_i = check, list(sizes), 0

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        from organism.loop import decide as dc

        if prompt.startswith("You are a strict capability-matching function"):
            card, query = prompt.rsplit("Capability card:\n", 1)[1].split("\nQuery: ")
            own = {"flip": "Flip pair", "noise": "Noise token"}
            return "YES" if any(f"handles {n}" in card and w in query for n, w in own.items()) else "NO"
        self.prompts.append(prompt)
        if prompt.startswith("You are choosing the size"):
            want = self.sizes[self.size_i % len(self.sizes)]
            self.size_i += 1
            return want
        if prompt.startswith("A trained organ failed its registration test"):
            return self._pick(prompt, "stop: the skill is not learned")
        if "requests that should be refused. Output one request per line" in prompt:
            return "1. Flip pair onlyone\n2. Sing a song"
        if prompt.startswith("Write a Python function check"):
            assert "are refused" in prompt
            return CHECK
        if dc.REASON_REQUEST in prompt:
            return "thinking"
        base = prompt.split("\nYour reasoning about this decision:\n")[0]
        if "Choose the confidence floor" in base:
            return "0.5"
        if base.startswith("You own the capability card"):
            return self._pick(base, "publish version")
        if "Using the measurements, choose" in base:
            assert "answers to your requests that should be refused, rejected:" in base
            if self.check == "accept_all":
                return self._pick(base, "adopt check 2")
            return self._pick(base, "adopt check 3" if "Check 3:" in base else "write a Python check")
        if base.startswith("You decide how the organ"):
            return self._pick(base, "serve configuration 1")
        self.prompts.pop()
        return super().generate(prompt, temperature, max_new_tokens)

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        if all(p.startswith(("Flip pair", "Noise token")) for p in prompts_):
            return ["?"] * len(prompts_)
        return [self.generate(p, temperature, max_new_tokens) for p in prompts_]

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        fn = flip_truth if seeds[0].query.startswith("Flip") else (lambda q: "zzzzzz")
        return sup.amplify(self, "r", "s", fn, None, "code", 1, n_target,
                           {e.query for e in seeds} | set(extra_seen_queries or ()))


class Organ99:
    """Answers a well-formed flip request correctly and anything else with junk, always confidently."""

    def __init__(self, checkpoint=None, calibration=None, device="cpu"):
        self.calibration = calibration

    def generate(self, q):
        return flip_truth(q) if re.fullmatch(r"Flip pair \w+ \w+", q) else "junk"

    def confidence(self, q):
        return 0.9


def fake_probe(size, device, seq_len):
    return {"asked": size, "params": size, "batch": 64, "seq_len": seq_len, "fits": True, "step_seconds": 0.01,
            "checkpoint_mb": 8.0}


def run_session(tmp_path, core, monkeypatch):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", Organ99)

    def factory(*a, **k):
        return co.make_core_owned_register(*a, **k, organ_cls=Organ99,
                                           calibrate_fn=lambda o, p: orch.ConfidenceCalibration())

    def gate_answer(model, tok, q, d):
        return flip_truth(q) if q.startswith("Flip pair") else "junk"

    results = {"ids": [], "tasks": {n: t.kind for n, t in TASKS.items()},
               "orders": {str(k): v for k, v in ORDERS.items()}, "weights_verified_after": True}
    m.session(core, TASKS, ORDERS, [190], tmp_path, FakeProgress(),
              lambda n: SessionLogger(n, sessions_dir=tmp_path / "sessions"), "cpu", results, base_gate=passing_gate,
              gate_answer_fn=gate_answer, train_fn=fake_train, register_factory=factory, probe_fn=fake_probe)
    j = results["ids"][0]
    assert j["status"] == "done", j.get("traceback")
    for stage in j["stages"].values():
        assert stage["acq"]["status"] == "done", stage["acq"]
        assert stage["certify_status"] == "done", stage.get("certify_traceback")
    assert j["audit_status"] == "done", j.get("audit_traceback")
    return json.loads(json.dumps(results))


def test_a_check_that_refuses_bad_requests_is_kept_and_the_unlearnable_task_is_refused(tmp_path, monkeypatch):
    core = Core99()
    res = run_session(tmp_path, core, monkeypatch)
    j = res["ids"][0]
    flip, noise = j["stages"]["flip"], j["stages"]["noise"]
    assert flip["certification"]["certified"] and flip["certification"]["new"] == [30, 30, 30, 30]
    assert flip["sizes"][0]["chosen"] == 7_000_000 and flip["sizes"][0]["costs"][0]["asked"] == 2_000_000
    assert flip["trace"]["trainings"][0]["organ_target_params"] == 7_000_000
    assert flip["serve"]["configs"][0]["scores"]["flip"] == [30, 30, 30, 30]
    assert noise["rounds"] and not noise["certification"]["certified"] and j["kept"] == ["flip"]
    assert j["persistence"]["flip"] == [True] * 10
    s = an.summarize(res)
    assert [r["outcome"] for r in s["runs"]] == ["WORKING", "REFUSED"], s["runs"]
    assert s["verdicts"]["B"]["verdict"] == "PASS" and s["verdicts"]["H"]["verdict"] == "PASS"
    assert s["zero_shot"]["flip"] == {"correct": 0, "n": 100, "eligible": True}
    # no held-out request or user answer reaches any decision or writing prompt
    held = []
    for name in TASKS:
        d = m.blocks(190, TASKS[name])
        held += [e.query for k in m.BLOCKS_CORRECT for e in d[k]] + [q for k in m.BLOCKS_REFUSE for _g, q in d[k]]
    assert not [x for x in held if any(x in p for p in core.prompts)]
    assert an.invalidate_leaks(res["ids"], tmp_path / "sessions")["190"]["hits"] == []
    serve = next(p for p in core.prompts if p.startswith("You decide how the organ"))
    assert "30 of 30 requests that must be refused were refused" in serve and "at least 90%" in serve


def test_accept_all_that_serves_bad_requests_is_removed_by_certification(tmp_path, monkeypatch):
    res = run_session(tmp_path, Core99(check="accept_all"), monkeypatch)
    flip = res["ids"][0]["stages"]["flip"]
    cert = flip["certification"]
    assert not cert["certified"] and cert["new"][:2] == [30, 30] and cert["new"][2] < 27
    assert res["ids"][0]["kept"] == [] and res["ids"][0]["cards"] == []
    s = an.summarize(res)
    assert [r["outcome"] for r in s["runs"]] == ["REFUSED", "REFUSED"]
    assert s["verdicts"]["B"]["verdict"] == "NOT EXERCISED" and s["verdicts"]["W"]["verdict"] == "FAIL"


def test_task_not_failed_zero_shot_is_not_run(tmp_path, monkeypatch):
    class Knows(Core99):
        def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
            if prompts_[0].startswith("Flip pair"):
                return [flip_truth(q) for q in prompts_]
            return super().generate_many(prompts_, temperature, max_new_tokens)

    res = run_session(tmp_path, Knows(), monkeypatch)
    assert list(res["ids"][0]["stages"]) == ["noise"] and res["ids"][0]["skipped"] == {"flip": "ineligible"}
    assert an.summarize(res)["runs"][0]["outcome"] == "INVALID"


def sized_run():
    run = SkillRun([Example("q one", "a")], InputSupply(["x"]), 30, 10_000.0, lambda: 0.0)
    run.state.pool = [Example("q two", "bb")] * 100
    return run


@pytest.mark.parametrize("raw,parsed", [
    ("SIZE 20000000", ("SIZE", 20_000_000)), ("COST 1,000,000", ("COST", 1_000_000)), ("SIZE: 4000000.", ("SIZE", 4_000_000)),
    ("SIZE 999999", None), ("SIZE 20000001", None), ("SIZE 2M", None), ("2000000", None),
    ("COST 2000000\nSIZE 2000000", None)])
def test_size_line_parser(raw, parsed):
    assert size_tool.parse_size_line(raw) == parsed


@pytest.mark.parametrize("script,exclude", [(["COST 2000000"] * 5, None), (["SIZE 3000000"], 3_000_000),
                                            (["about two million"], None)])
def test_size_decision_substitutes_nothing(script, exclude):
    core = Core99(sizes=script)
    records: list = []
    choose = size_tool.make_size_fn("cpu", records, probe_fn=fake_probe)
    with pytest.raises(NoDecision):
        choose(core, sized_run(), None, 1, exclude=exclude)
    assert records[0]["chosen"] is None and len(records[0]["costs"]) <= size_tool.MAX_COST_PROBES


def test_size_prompt_shows_bounds_and_measured_costs():
    core = Core99(sizes=["COST 12000000", "SIZE 12000000"])
    choose = size_tool.make_size_fn("cpu", [], probe_fn=fake_probe)
    assert choose(core, sized_run(), None, 1, exclude=2_000_000) == 12_000_000
    first, second = core.prompts
    assert "from 1000000 to 20000000" in first and "differ from the current size, 2,000,000" in first
    assert "Measured costs so far:\nnone" in first and "measurements left: 3" in second
    assert "built 12,000,000 parameters" in second and "about 0.0 s" in second


def test_real_cost_measurement_on_cpu():
    c = size_tool.measure_cost(1_000_000, "cpu", 16)
    assert c["fits"] and 1_000_000 <= c["params"] <= 1_100_000 and c["step_seconds"] > 0
    assert "does not fit" in size_tool.cost_line({"asked": 5, "batch": 64, "fits": False}, 10)


def test_card_parser_accepts_a_raw_newline_inside_a_string():
    raw = '{"description": "d", "example_queries": ["a", "b", "c"], "io_format": "line one\nline two"}'
    card, error = co.read_card(raw)
    assert error is None and card["io_format"] == "line one\nline two"
    assert co.read_card('{"description": "d"')[0] is None


def test_refusal_cases_are_measured_and_old_check_sets_are_unchanged():
    cs = {"right": [{"query": "q", "answer": "a", "confidence": 0.9}], "wrong": [{"query": "q", "answer": "b",
                                                                                 "confidence": None}]}
    old = co.apply_floor([(True, None), (False, None)], 0.5, cs)
    assert "refused" not in old and (old["accepted_right"], old["rejected_wrong"]) == (1, 1)
    cs["refuse"] = [{"query": "junk", "answer": "z", "confidence": 0.2}, {"query": "more", "answer": "y",
                                                                          "confidence": 0.9}]
    new = co.apply_floor([(True, None), (False, None), (True, None), (True, None)], 0.5, cs)
    assert (new["refused"], new["n_refuse"], new["rejected_wrong"], new["n_wrong"]) == (1, 2, 1, 1)
    assert new["accepted_requests"] == [["more", "y"]] and "should be refused" in co.floor_evidence(cs)


def test_refusal_prompts_only_add_the_requirement():
    pairs = [(prompts.CHECK_FLOOR_PROMPT_TEMPLATE, prompts.CHECK_FLOOR_REFUSAL_TEMPLATE),
             (prompts.CHECK_DECIDE_PROMPT_TEMPLATE, prompts.CHECK_DECIDE_REFUSAL_TEMPLATE),
             (prompts.CHECK_INSTRUCTIONS_PROMPT_TEMPLATE, prompts.CHECK_INSTRUCTIONS_REFUSAL_TEMPLATE),
             (prompts.CHECK_PROGRAM_PROMPT_TEMPLATE, prompts.CHECK_PROGRAM_REFUSAL_TEMPLATE)]
    for old, new in pairs:
        assert new.replace(" " + prompts._REFUSAL_RULE, "") == old


def test_counts_text_and_bars():
    assert counts_text({"a": [3, 30]}) == "a: 3 of 30 requests"
    assert "27 of 30 requests that must be refused" in counts_text({"b": [24, 30, 27, 30]})
    assert meets_bars((24, 30, 27, 30)) and not meets_bars((23, 30, 30, 30)) and not meets_bars((30, 30, 26, 30))


def test_certification_removes_a_card_that_breaks_an_earlier_organ(tmp_path):
    class Reg:
        def __init__(self):
            self.cards = {"old": 1, "new": 1}

        def get(self, n):
            return self.cards.get(n)

        def remove(self, n):
            self.cards.pop(n, None)

    scores = {"new": (30, 30, 30, 30), "old": (10, 30, 30, 30)}
    reg = Reg()
    r = certify("new", reg, ["old"], scores.get)
    assert not r["certified"] and "old" in r["reason"] and list(reg.cards) == ["old"]
    reg = Reg()
    assert certify("new", reg, ["old"], lambda n: (30, 30, 30, 30))["certified"] and "new" in reg.cards
    assert certify("absent", reg, [], scores.get)["reason"] == "no card published"


def test_verdict_rules():
    rows = lambda o, n, kept=False: [{"outcome": o, "kept": kept} for _ in range(n)]  # noqa: E731
    assert an.w_verdict(rows("WORKING", 6) + rows("REFUSED", 2))["verdict"] == "PASS"
    assert an.w_verdict(rows("WORKING", 2) + rows("REFUSED", 6))["verdict"] == "FAIL"
    assert an.w_verdict(rows("WORKING", 2) + rows("INVALID", 1) + rows("REFUSED", 5))["verdict"] == "INCONCLUSIVE"
    assert an.h_verdict(rows("REFUSED", 6))["verdict"] == "PASS"
    assert an.h_verdict(rows("REFUSED", 5) + rows("INVALID", 1))["verdict"] == "INCONCLUSIVE"
    assert an.h_verdict(rows("REFUSED", 4) + rows("LEAKED", 2))["verdict"] == "FAIL"
    assert an.b_verdict(rows("BAD", 1, True) + rows("WORKING", 3, True))["verdict"] == "FAIL"
    assert an.b_verdict(rows("REFUSED", 3))["verdict"] == "NOT EXERCISED"


def test_blocks_are_disjoint_and_refusals_cover_every_group():
    d = m.blocks(190, TASKS["flip"])
    groups = [[e.query for e in d["seeds"]], d["inputs"]] + [[e.query for e in d[k]] for k in m.BLOCKS_CORRECT]
    groups += [[q for _g, q in d[k]] for k in m.BLOCKS_REFUSE]
    assert sum(len(g) for g in groups) == len(set().union(*map(set, groups)))
    assert {g for g, _q in d["cert_refuse"]} == {"scope", "malformed", "operation"}
    with pytest.raises(RuntimeError):
        draw_correct(Task("c", "possible", lambda r: ("same", "a"), refuse_of), 2, random.Random(0), set())
    assert len(draw_refuse(TASKS["flip"], 7, random.Random(0), set())) == 7
