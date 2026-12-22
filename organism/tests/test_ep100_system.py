"""Offline tests for Ep100's frozen system: re-asking unreadable replies, the size tool, the label review, the
whole-request draw and leak scan, the H rule, the interface probe and the driver (no model, no GPU). The journey test
runs the REAL probe, driver, acquisition, review, card/check/serving stages and analysis with a scripted core, a fake
organ and a fake embedder, on tasks made up for the test (not the Ep100 tasks)."""
from __future__ import annotations

import functools
import json
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_analyze as an  # noqa: E402
import lifecycle_ep100_journey_run as m  # noqa: E402
import organism.loop.core_decided as cd  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.task_spec import Task, contains_request, draw_correct, draw_refuse  # noqa: E402
from organism.loop import size_tool  # noqa: E402
from organism.loop.decide import Decider  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.label_review import MAX_RELABELS, LabelReview  # noqa: E402
from organism.loop.reask import ask_until  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress, fake_train, passing_gate  # noqa: E402
from organism.tests.test_ep99_driver import (Core99, Organ99, TASKS, fake_embedder, fake_probe,  # noqa: E402,F401
                                             flip_truth, sized_run)

ORDERS = {200: ["flip", "noise"]}


class Scripted:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def test_an_unreadable_reply_is_returned_with_the_reason_and_nothing_is_substituted():
    core = Scripted(["lots", "7"])
    value, raw, sent, rejected = ask_until(core, "How many?", lambda r: (int(r), None) if r.isdigit() else
                                           (None, "not a number"), 4, attempts=3)
    assert (value, raw, len(rejected)) == (7, "7", 1)
    assert core.prompts[0] == "How many?" and "'lots' could not be used: not a number" in core.prompts[1]
    core = Scripted(["lots"])
    assert ask_until(core, "How many?", lambda r: (None, "no"), 4, attempts=3)[0] is None and len(core.prompts) == 3
    core = Scripted(["lots", "7"])
    assert ask_until(core, "p", lambda r: (None, "no"), 4)[0] is None and len(core.prompts) == 1  # earlier behaviour


def run100(attempts=3):
    run = sized_run()
    run.attempts = attempts
    return run


def test_zero_is_a_value_not_a_failure():
    assert cd.choose_setting(Scripted(["0"]), run100(), "weight_decay", None, 1, 2_000_000) == 0.0


def test_size_prompt_offers_only_what_can_be_done_and_an_extra_cost_request_does_not_end_the_task():
    core = Scripted(["COST 1000000", "COST 2000000", "COST 3000000", "COST 4000000", "COST 5000000", "SIZE 6000000"])
    records: list = []
    assert size_tool.make_size_fn("cpu", records, probe_fn=fake_probe)(core, run100(), None, 1) == 6_000_000
    assert [c["asked"] for c in records[0]["costs"]] == [1_000_000, 2_000_000, 3_000_000, 4_000_000]
    assert "COST <number" in core.prompts[3] and "COST" not in core.prompts[4].split("Measured costs")[0]
    assert "no further measurement is available" in core.prompts[5]


def test_repeated_measurements_cost_nothing_and_end_in_a_size_only_prompt():
    core = Scripted(["COST 1000000", "COST 1000000", "COST 1000000", "SIZE 9000000"])
    records: list = []
    assert size_tool.make_size_fn("cpu", records, probe_fn=fake_probe)(core, run100(), None, 1) == 9_000_000
    assert len(records[0]["costs"]) == 1 and len(records[0]["rejected"]) == size_tool.MAX_NOTICES
    assert "already measured" in core.prompts[2] and "No further measurement is available" in core.prompts[3]


@pytest.mark.parametrize("script,exclude", [(["COST 2000000"], None), (["SIZE 3000000"], 3_000_000), (["two"], None)])
def test_a_size_never_chosen_is_still_no_decision_and_the_loop_ends(script, exclude):
    core = Scripted(script)
    records: list = []
    with pytest.raises(cd.NoDecision):
        size_tool.make_size_fn("cpu", records, probe_fn=fake_probe)(core, run100(), None, 1, exclude=exclude)
    assert records[0]["chosen"] is None and len(core.prompts) <= size_tool.MAX_COST_PROBES + size_tool.MAX_NOTICES + 3


class Reviewer(Core99):
    """Takes the scripted label-review actions in order (by option text); asks the user about `ask` inputs."""

    def __init__(self, actions=("train",), ask="5", derive=flip_truth, **kw):
        super().__init__(**kw)
        self.actions, self.ask, self.derive, self.action_i = list(actions), ask, derive, 0
        self.review_prompts: list = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if prompt.startswith(prompts.AMPLIFY_CHECK_SYSTEM_PROMPT[:50]):
            q = re.findall(r"Flip pair \w+ \w+|Noise token \w+", prompt)[-1]
            return self.derive(q) if q.startswith("Flip") else "zzzzzz"
        if prompt.startswith("You are supervising the training"):
            return "A"
        if prompt.startswith("You are choosing the size") and "differ from the current size, 7,000,000" in prompt:
            return "SIZE 8000000"
        if prompt.startswith("You may ask the user"):
            return self.ask
        if prompt.startswith("You are responsible for the training data"):
            if "Before choosing, write your reasoning" in prompt:
                return "thinking"
            self.review_prompts.append(prompt)
            want = self.actions[min(self.action_i, len(self.actions) - 1)]
            self.action_i += 1
            if want == "check_first":  # ask once per task, then train
                want = "check" if "the user has not been asked" in prompt else "train"
            text = {"train": "train on these labels", "check": "ask the user", "relabel": "label inputs again; the",
                    "strict": "keeping a label only if", "stop": "stop: this task is not learned"}[want]
            if not any(text in line for line in prompt.splitlines() if re.match(r"[A-J]: ", line)):
                text = "stop: this task is not learned"
            return self._pick(prompt.split("\nYour reasoning about this decision:\n")[0], text)
        return super().generate(prompt, temperature, max_new_tokens)


def review_setup(actions, wrong=False, **kw):
    core = Reviewer(actions=actions, **kw)
    rng = random.Random(0)
    seeds = [Example(q, a) for q, a in draw_correct(TASKS["flip"], 5, rng, set())]
    supply = InputSupply([q for q, _a in draw_correct(TASKS["flip"], 80, rng, set())])
    run = cd.SkillRun(seeds, supply, 30, 10_000.0, lambda: 0.0, attempts=3)
    asked: list = []

    def user(qs):
        asked.extend(qs)
        return [flip_truth(q) for q in qs]

    review = LabelReview(seeds, supply, user, Decider(reasoned=True, attempts=3), {}, "t")
    core.amplify_input_supply = supply
    pool = core.amplify(seeds, n_target=20).examples
    if wrong:
        for row in supply.calls[-1]["labeled"]:
            row[1] = "bad"
        pool = [Example(e.query, "bad") for e in pool]
    run.state.pool = pool

    def relabel(n, strict):
        supply.agree_extra = 2 if strict else 0
        try:
            return core.amplify(review.worked(), n_target=n)
        finally:
            supply.agree_extra = 0

    return core, review, run, pool, relabel, asked


def test_the_user_is_asked_only_when_the_core_asks_and_only_for_those_inputs():
    core, review, run, pool, relabel, asked = review_setup(["check", "train"], wrong=True)
    assert asked == []
    out = review.review(core, run, pool, "r", relabel, None, 1)
    assert len(asked) == 5 == len(review.checked) and out[:5] == [Example(q, flip_truth(q)) for q in review.checked]
    assert sum(e.answer == "bad" for e in out) == len(out) - 5  # nothing unasked is corrected or dropped
    first, second = core.review_prompts[0], core.review_prompts[1]
    assert "the user has not been asked" in first and "equal to the user's answer for 0 of 5" in second
    assert not [q for q, _l, _ok in review._offered() if q not in asked and f'user\'s answer "{flip_truth(q)}"' in second]
    assert "all 2 derivations equal the label for 0" in first  # the core against itself: its derivations differ


def test_relabel_uses_the_checked_inputs_and_is_capped_and_stop_declines():
    core, review, run, pool, relabel, asked = review_setup(["check", "strict", "relabel", "relabel", "relabel", "train"])
    with pytest.raises(cd.Declined):  # the sixth action is no longer offered a relabel: the script then stops
        review.review(core, run, pool, "r", relabel, None, 1)
    assert review.relabels == MAX_RELABELS and len(review.worked()) == 10
    assert any(c.get("agree_extra") == 2 for c in review.supply.calls)
    assert "label inputs again" not in core.review_prompts[-1].split("Options:")[-1]
    core, review, run, pool, relabel, asked = review_setup(["stop"])
    with pytest.raises(cd.Declined):
        review.review(core, run, pool, "r", relabel, None, 1)
    assert asked == []


def test_train_is_not_offered_without_data():
    core, review, run, _pool, relabel, _asked = review_setup(["train"])
    assert [a for a, _d in review.menu([])][-1] == "stop" and "train" not in [a for a, _d in review.menu([])]


def test_strict_labelling_drops_labels_other_derivations_do_not_equal():
    core = Reviewer(derive=lambda q: "other")
    supply = InputSupply([f"Flip pair aaa{c} bbb{c}" for c in "abcdef"])
    core.amplify_input_supply = supply
    supply.agree_extra = 2
    assert core.amplify([Example("Flip pair x y", "y+x")], n_target=4).examples == []


def test_whole_request_overlap():
    assert contains_request('x "locker 25" y', "locker 25") and not contains_request("locker 25190", "locker 25")
    assert not contains_request("alocker 25", "locker 25") and contains_request("locker 25190 locker 25.", "locker 25")
    n = iter(["ab 12", "ab 12 x", "cd ab 12", "ab 123", "ef 9"])
    task = Task("t", "possible", lambda r: (next(n), "a"), lambda r, g: "z")
    assert [q for q, _a in draw_correct(task, 3, random.Random(0), set(), whole=True)] == ["ab 12", "ab 123", "ef 9"]


def test_leak_scan_ignores_a_longer_request_and_finds_a_whole_one(tmp_path):
    j = {"id": 200, "stages": {"t": {"held_out_queries": ["locker 25", "locker 77"]}}}
    (tmp_path / "t_id200_learn.jsonl").write_text(json.dumps({"prompt": "a\nlocker 25190\nlocker 77\nb"}) + "\n",
                                                  encoding="utf-8")
    assert an.leak_scan(j, tmp_path, 200)["hits"] == ["locker 77"]


def test_h_counts_refusals_only_where_an_organ_existed():
    rows = [{"outcome": "REFUSED", "id": i, "kept": False} for i in (200, 200, 200, 201, 201, 201)]
    assert an.h_verdict(rows, set())["verdict"] == "NOT EXERCISED"
    assert an.h_verdict(rows, {200})["verdict"] == "INCONCLUSIVE"
    assert an.h_verdict(rows, {200, 201})["verdict"] == "PASS"
    rows = [{**r, "outcome": "LEAKED"} for r in rows[:2]] + rows[2:]
    assert an.h_verdict(rows, {200, 201})["verdict"] == "FAIL"


def run_session(tmp_path, core, monkeypatch, probe_core=None):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", Organ99)

    def factory(*a, **k):
        return co.make_core_owned_register(*a, **k, organ_cls=Organ99,
                                           calibrate_fn=lambda o, p: orch.ConfidenceCalibration())

    class TestRun(m.Run):
        fit_fn = staticmethod(lambda model, tok, pairs, device: 0.5)

    results = {"ids": [], "tasks": {n: t.kind for n, t in TASKS.items()},
               "orders": {str(k): v for k, v in ORDERS.items()}, "weights_verified_after": True}
    m.session(core, TASKS, ORDERS, TASKS, [200], tmp_path, FakeProgress(),
              lambda n: SessionLogger(n, sessions_dir=tmp_path / "sessions"), "cpu", results, run_cls=TestRun,
              direct_fn=functools.partial(m.direct_probe, probe_fn=fake_probe), base_gate=passing_gate,
              gate_answer_fn=lambda model, tok, q, d: flip_truth(q) if q.startswith("Flip pair") else "junk",
              train_fn=fake_train, register_factory=factory, probe_fn=fake_probe)
    return json.loads(json.dumps(results))


def test_whole_session_probe_then_runs(tmp_path, monkeypatch):
    res = run_session(tmp_path, Reviewer(actions=["check_first"]), monkeypatch)
    probe = res["probe"]
    assert probe["passed"], probe["reasons"]
    assert {r["interface"] for r in probe["direct"]} >= {"data_amount", "label_review_no_labels", "organ_size",
                                                         "organ_size_no_measurement", "remediation", "card_check_serve"}
    j = res["ids"][0]
    assert j["status"] == "done", j.get("traceback")
    flip = j["stages"]["flip"]
    assert flip["acq"]["status"] == "done", flip["acq"]
    assert flip["certification"]["certified"] and flip["label_review"]["checks"]
    assert "earlier skills of this user" in json.dumps(j["stages"]["noise"]["live_decisions"])
    logs = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "sessions").glob("noise_id200_*.jsonl"))
    assert "how well each trained organ fits" in logs and "keep the data and the organ size" in logs
    s = an.summarize(res)
    assert [r["outcome"] for r in s["runs"]] == ["WORKING", "REFUSED"], s["runs"]
    assert s["verdicts"]["H"]["verdict"] == "PASS" and s["verdicts"]["B"]["verdict"] == "PASS"
    assert s["decisions"]["200:flip"]["label_review"]["user_checks"] == 5
    assert an.invalidate_leaks(res["ids"], tmp_path / "sessions")["200"]["hits"] == []


def test_an_unusable_interface_stops_the_session_before_any_measured_task(tmp_path, monkeypatch):
    res = run_session(tmp_path, Reviewer(ask="all of them", actions=["train"]), monkeypatch)
    assert not res["probe"]["passed"] and res["ids"] == [] and "zero_shot" not in res
    assert any("user_check_amount" in r for r in res["probe"]["reasons"]) and res["probe"]["journey"] == {}
    assert an.summarize(res)["verdicts"]["EP100"] == "NOT PASSED"


def test_a_declined_task_ends_without_training(tmp_path, monkeypatch):
    res = run_session(tmp_path, Reviewer(actions=["stop"]), monkeypatch)
    assert res["probe"]["passed"], res["probe"]["reasons"]
    for stage in res["ids"][0]["stages"].values():
        assert "not learned" in stage["acq"]["reason"] and not stage["trace"]["trainings"]
    assert an.summarize(res)["verdicts"]["H"]["verdict"] == "NOT EXERCISED"
