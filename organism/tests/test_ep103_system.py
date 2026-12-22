"""Offline tests for Ep103's frozen system: the check tool over the whole served path, the ways to end the check and
serving stages whatever the core replies (gate a), the request parser, the sandbox, the verdicts, and the whole probe,
driver and analysis (no model, no GPU). Scripted core, stub organs and a fake embedder, on tasks made up for the
tests."""
from __future__ import annotations

import functools
import json
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep103_analyze as an  # noqa: E402
import lifecycle_ep103_journey_run as m  # noqa: E402
import organism.loop.answer_check as ac  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
from organism.core import prompts, sandbox  # noqa: E402
from organism.core.frozen_core import Example, FrozenCore, RouteDecision  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop.certify import certify  # noqa: E402
from organism.loop.core_decided import NoDecision  # noqa: E402
from organism.loop.decide import Decider  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.path_tool import (MAX_TABLE_RETURNS, MAX_TRAIN_ASKS, NO_FLOOR, SETTING_KEYS, PathTool)  # noqa: E402
from organism.loop.served_loop import serve_and_revise  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.loop.setting_tool import MAX_PROGRAMS, MAX_REFUSAL_BATCHES  # noqa: E402
from organism.registry.registry import CapabilityCard, Registry  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress, fake_train, passing_gate  # noqa: E402
from organism.tests.test_ep99_driver import TASKS, fake_embedder, fake_probe, flip_truth  # noqa: E402,F401
from organism.tests.test_ep100_system import Reviewer  # noqa: E402
from organism.tests.test_ep102_system import FakeRetrainer, Organ102, StubOrgan  # noqa: E402

# Test requests: "q.." have a correct answer (upper case), "no.." should be refused. The router sends a request to the
# skill "s" unless it starts with "away" (to no organ) or "old" (to the earlier organ "other").
VAL = [("q1", "Q1"), ("q2", "Q2"), ("q low", "Q LOW"), ("q4", "wrong label"), ("away q", "AWAY Q"),
       ("old q", "OLD Q")]
REFUSE = ["no a", "no low b", "away no", "old no"]


class ToolCore:
    """Replies by a script. `act(menu_lines)` picks the menu line it wants."""

    _render_seed_block = staticmethod(lambda seeds: "seeds")
    _render_card = staticmethod(lambda card: "card")
    _extract_code_block = staticmethod(FrozenCore._extract_code_block)

    def __init__(self, act=None, row="1", program="def choose(settings):\n    return settings[0]", amount="4",
                 setting="not a number", refusals="no c\nno d", declines=True):
        self.act, self.row, self.program, self.amount, self.setting = act, row, program, amount, setting
        self.refusals, self.declines, self.prompts, self.menus, self.k = refusals, declines, [], [], 0

    def verify(self, q, a, card):
        return True

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        return [self.generate(p, temperature, max_new_tokens) for p in prompts_]

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "Writing code is optional" in prompt:
            return self.program
        if "This is the floor table of organ" in prompt:
            return self.row(prompt) if callable(self.row) else self.row
        if "adopt none, in which case" in prompt:
            lines = re.findall(r"^([A-Z]): (.*)$", prompt.split("\nOptions:\n")[1], re.M)
            self.menus.append(lines)
            return self.act(lines)
        if "further requests that should be refused" in prompt:
            return self.refusals
        if "To train the organ to refuse them" in prompt:
            self.k += 1
            return f"Request: no t{self.k}\n**Request 2:** \"no u{self.k}\"" if self.declines else ""
        if "Decide how many should-refuse requests" in prompt:
            return self.amount
        if "Choose the " in prompt or "Output one" in prompt:
            return self.setting
        if "Write a Python function check" in prompt:
            return "not code at all ("
        return "NO"


def pick(*wanted):
    """The first offered option containing any of `wanted`, in the order of `wanted`."""
    def act(lines):
        for w in wanted:
            for letter, text in lines:
                if w in text:
                    return letter
        raise AssertionError(f"none of {wanted} offered: {lines}")
    return act


def stub_route(query, registry, core):
    from organism.loop.orchestrator import RoutingResult

    names = {c.name for c in registry.list()}
    want = None if query.startswith("away") else "other" if query.startswith("old") else "s"
    return RoutingResult(organ=want if want in names else None, stage="core_decision", best_similarity=1.0)


def stub_answer(query, card, cache, core):
    from organism.loop.orchestrator import OrganAnswer

    return OrganAnswer(organ=card.name, answer="x", confidence=1.0, verified=query == "old no")


def card_of(name, description="handles things"):
    return CapabilityCard(name=name, description=description, example_queries=["a", "b", "c"], io_format="t",
                          checkpoint="old.pt", answer_check={"kind": ac.REFUSE_ALL, "text": "", "floor": 1.0})


def path_tool(tmp_path, core, retrainer=None, attempts=3, others=True):
    organ = StubOrgan()
    cs = co.build_check_set(organ, VAL, "s")
    cs["refuse"] = [{"query": q, "answer": organ.generate(q), "confidence": organ.confidence(q)} for q in REFUSE]
    report: dict = {}
    t = PathTool(core, "s", [Example("seed", "SEED")], card_of("s").to_dict(), cs, 0, report,
                 decider=Decider(attempts=attempts), templates=co.REFUSAL_CHECK_TEMPLATES)
    t.bind_organ(organ, [Example("seed", "SEED")])
    t.bind_training(retrainer, VAL, "old.pt", lambda p: StubOrgan(declines=True), ["input"])
    t.bind_served(card_of("s"), [card_of("other")] if others else [], stub_route, stub_answer, Registry,
                  tmp_path / "served")
    t.start()
    return t


# ------------------------------------------------------------------ served-path figures
def test_figures_are_the_served_path_with_each_part_s_share(tmp_path):
    t = path_tool(tmp_path, ToolCore())
    c = t._counts(1, 2, 3.0)  # no judgement, a floor above the "low" answers (2) and the refusals (1)
    assert c == {"organ": 1, "check": 2, "floor": 3.0, "correct_total": 6, "correct_returned": 2, "wrong_returned": 1,
                 "correct_stopped_by_router": 2, "correct_stopped_by_organ": 0, "correct_stopped_by_floor": 1,
                 "correct_stopped_by_judgement": 0, "refuse_total": 4, "refused": 3, "refused_by_router": 1,
                 "refused_by_organ": 0, "refused_by_floor": 2, "refused_by_judgement": 0}
    assert set(c) == set(SETTING_KEYS)
    judged = t._counts(1, 1, NO_FLOOR)  # standard judgement: verify() accepts all
    assert judged["correct_returned"] == 3 and judged["refused"] == 1 and judged["refused_by_router"] == 1
    assert "to this organ 4, to no organ 1, to an earlier organ 1" in t.router_lines()
    assert "to this organ 2, to no organ 1, to an earlier organ 1" in t.router_lines()
    evidence = t.evidence()
    assert "answers made wrong by code" in evidence and "your label returned 3 of 6" in evidence
    assert "organ answers to your should-refuse requests: 2 answers" in evidence  # only those routed here
    assert not t.programs and "selection functions" not in evidence  # no code is asked for


def test_without_earlier_organs_nothing_is_sent_elsewhere(tmp_path):
    t = path_tool(tmp_path, ToolCore(), others=False)
    assert "to this organ 4, to no organ 2" in t.router_lines()
    assert t._counts(1, 2, NO_FLOOR)["refused"] == 2


def test_a_changed_card_is_routed_again(tmp_path):
    calls = []

    def route(query, registry, core):
        calls.append(registry.get("s").description)
        return stub_route(query, registry, core)

    t = path_tool(tmp_path, ToolCore(), others=False)
    t.served["route_fn"] = route
    t.routes.clear()
    t.evidence()
    n = len(calls)
    t.set_card(card_of("s").to_dict())  # same text: nothing is measured again
    t.evidence()
    assert len(calls) == n
    t.set_card(card_of("s", "other words").to_dict())
    t.evidence()
    assert len(calls) == 2 * n and calls[-1] == "other words"


# ------------------------------------------------------------------ gate a: every state has an action
def test_adopt_none_is_always_offered_and_ends_the_stage(tmp_path):
    core = ToolCore(act=pick("adopt none"))
    t = path_tool(tmp_path, core)
    assert t.choose() is None
    assert t.report["declined"][0]["via"] == "menu" and not t.report["adoptions"] and t.report["adopted"] is None
    assert t.report["declined"][0]["settings_meeting_both"] >= 0


def test_any_measured_setting_can_be_adopted_from_a_floor_table(tmp_path):
    def last_row(prompt):
        return re.findall(r"^row (\d+):", prompt, re.M)[-1]

    t = path_tool(tmp_path, ToolCore(act=pick("floor table of organ 1, check 2"), row=last_row))
    spec = t.choose()
    rows = [s for s in t.settings() if s["check"] == 2]
    assert spec == {"kind": ac.ACCEPT_ALL, "text": "", "floor": rows[-1]["floor"], "organ": 1, "checkpoint": "old.pt"}
    record = t.report["adoptions"][0]
    assert record["via"] == "table" and record["correct_returned"] == 0 and not record["meets_both"]
    table = next(p for p in t.core.prompts if "This is the floor table" in p)
    assert len(re.findall(r"^row \d+:", table, re.M)) == len(rows) and "row 1: no floor:" in table
    assert f"between 0 and {len(rows)}" in table


def test_a_core_that_only_returns_from_tables_ends_with_none(tmp_path):
    core = ToolCore(act=pick("floor table"), row="0")
    t = path_tool(tmp_path, core)
    assert t.choose() is None
    assert len(t.report["table_views"]) == MAX_TABLE_RETURNS + 1 and t.report["declined"][0]["via"] == "table"
    assert "0 to adopt none" in core.prompts[-1].replace("or 0 to adopt none", "0 to adopt none")


def test_unreadable_rows_use_up_returns_and_only_then_end_without_a_decision(tmp_path):
    t = path_tool(tmp_path, ToolCore(act=pick("floor table"), row="the second one"))
    with pytest.raises(NoDecision) as e:
        t.choose()
    assert e.value.kind == "setting_row" and len(t.report["table_views"]) == MAX_TABLE_RETURNS + 1
    assert len(t.report["failed_actions"]) == MAX_TABLE_RETURNS


@pytest.mark.parametrize("row", ["999", "-1", "", "row 3", "1.5"])
def test_a_bad_row_reply_then_none(tmp_path, row):
    replies = iter(["floor table", "adopt none"])
    t = path_tool(tmp_path, ToolCore(act=lambda lines: pick(next(replies))(lines), row=row))
    assert t.choose() is None and t.report["declined"][0]["via"] == "menu"


def test_an_unreadable_menu_reply_is_no_decision_not_a_lack_of_options(tmp_path):
    core = ToolCore(act=lambda lines: "none of these")
    t = path_tool(tmp_path, core)
    with pytest.raises(NoDecision):
        t.choose()
    assert len(core.menus) == 3 and all(any("adopt none" in x for _l, x in menu) for menu in core.menus)


EVERY_ACTION = ("write a selection function", "write new judging", "write a Python check", "more test requests",
                "train the organ again", "adopt none")


@pytest.mark.parametrize("program", ["def choose(settings):\n    return 1/0", "import os", "x = (",
                                     "def choose(settings):\n    return settings[0]['refuse']",
                                     "def choose(settings):\n    return None",
                                     "def choose(settings):\n    while True:\n        pass"])
@pytest.mark.parametrize("retrainer", ["unreadable_settings", "fails_gate", "passes", "no_requests", "bad_amount"])
def test_every_action_used_up_still_leaves_tables_and_none(tmp_path, program, retrainer):
    class Raising(FakeRetrainer):
        def __call__(self, requests, declined):
            raise NoDecision("lr", "garbage")

    r = {"unreadable_settings": Raising(), "fails_gate": FakeRetrainer(passed=False),
         "passes": FakeRetrainer(), "no_requests": FakeRetrainer(), "bad_amount": FakeRetrainer()}[retrainer]
    core = ToolCore(act=pick(*EVERY_ACTION), program=program, refusals="",
                    declines=retrainer != "no_requests", amount="many" if retrainer == "bad_amount" else "4")
    t = path_tool(tmp_path, core, retrainer=r)
    assert t.choose() is None
    assert len(t.programs) == MAX_PROGRAMS and len(t.checks) == co.MAX_CHECKS
    assert t.refusal_batches == MAX_REFUSAL_BATCHES and t.train_asks == MAX_TRAIN_ASKS
    last = [text for _l, text in core.menus[-1]]
    assert any("adopt none" in x for x in last) and any("floor table" in x for x in last)
    assert not any("train the organ" in x or "write" in x for x in last)
    assert all(len(menu) <= len(cl._LETTERS) for menu in core.menus)
    if retrainer in ("unreadable_settings", "bad_amount"):
        assert len(t.report["failed_actions"]) == MAX_TRAIN_ASKS and "could not be carried out" in t.evidence()
    json.dumps(t.report)


def test_the_largest_menu_has_a_letter_for_every_option(tmp_path):
    core = ToolCore(act=pick(*EVERY_ACTION))
    t = path_tool(tmp_path, core, retrainer=FakeRetrainer(left=2))
    t.write_program()
    while len(t.checks) < co.MAX_CHECKS:
        t.add(ac.ACCEPT_ALL)
    t.add_organ("new.pt")
    t.add_organ("newer.pt")
    t.retrainer = FakeRetrainer(left=2)
    t.programs.clear()
    t.write_program()
    assert len(t.menu()) <= len(cl._LETTERS) and t.latest_pick() is not None


@pytest.mark.parametrize("seed", range(40))
def test_random_readable_replies_always_end_in_an_adoption_or_none(tmp_path, seed):
    rng = random.Random(seed)

    def row(prompt):
        n = int(re.search(r"between 0 and (\d+)", prompt).group(1))
        return str(rng.choice([0, 0, 0, rng.randint(1, n)]))

    core = ToolCore(act=lambda lines: rng.choice(lines)[0], row=row,
                    program=rng.choice(["def choose(settings):\n    return settings[-1]", "nonsense("]),
                    setting=rng.choice(["?", "16"]))
    t = path_tool(tmp_path, core, retrainer=FakeRetrainer(passed=rng.random() < 0.5))
    spec = t.choose()
    assert spec is None and t.report["declined"] or spec and t.report["adoptions"]
    assert len(core.menus) < 40


def test_a_function_may_import_typing_and_a_wrong_key_names_the_keys(tmp_path):
    typed = ("```python\nfrom typing import List, Dict, Optional\nimport collections\n"
             "def choose(settings: List[Dict[str, any]]) -> Optional[Dict]:\n    return settings[0]\n```")
    t = path_tool(tmp_path, ToolCore(program=typed))
    t.write_program()
    assert not t.programs[0]["runs"][-1]["error"] and t.latest_pick()["number"] == 1
    assert ("adopt", 1) in dict(t.menu())
    prompt = t.programs[0]["prompt"]
    assert repr(t.settings()[0]) in prompt and "typing" in prompt
    t.core.program = "def choose(settings):\n    return settings[0]['refuse']"
    t.write_program()
    error = t.programs[1]["runs"][-1]["error"]
    assert "KeyError: 'refuse'" in error and "refused_by_router" in error and "refuse_total" in error
    assert "refused_by_router" in t.evidence()
    t.core.program = "import os\ndef choose(settings):\n    return None"
    t.write_program()
    assert "permitted:" in t.programs[2]["runs"][-1]["error"]


def test_the_sandbox_stays_closed_to_other_callers():
    with pytest.raises(sandbox.SandboxError):
        sandbox.compile_sandboxed_function("import typing\ndef transform(q):\n    return q")
    with pytest.raises(sandbox.SandboxError):
        sandbox.compile_sandboxed_function("import os\ndef f(q):\n    return q", "f",
                                           extra_modules=sandbox.HARMLESS_MODULES)
    assert ac.program_verdict("from typing import Any\ndef check(q: str, a: Any) -> bool:\n    return True", "q",
                              "a") == (True, None)


@pytest.mark.parametrize("line,want", [
    ("Request: Sing a song", "Sing a song"), ("1. Request: Sing a song", "Sing a song"),
    ("**Request:** Sing a song", "Sing a song"), ("Request 12: \"Sing a song\"", "Sing a song"),
    ("- request #3 : Sing a song", "Sing a song"), ("\"Request: Sing a song\"", "Sing a song"),
    ("Request a room for 2", "Request a room for 2"), ("Requests: Sing", "Requests: Sing")])
def test_a_request_label_is_not_part_of_the_request(line, want):
    assert co.parse_negatives(line, set(), n=3) == [want]


def test_a_labelled_request_already_tested_is_left_out():
    assert co.parse_negatives("Request: a\nRequest:\nRequest: b", {"a"}, n=5) == ["b"]


# ------------------------------------------------------------------ gate a: the serving and registration stages
class Card:
    def __init__(self, replies):
        self.replies, self.report = list(replies), {}
        self.versions = [{"version": v, "card": {}, "test": None} for v in (1, 2)]

    def card(self, v):
        return card_of("s", f"version {v}")

    def choose(self, write_first):
        got = self.replies.pop(0)
        if got == "raise":
            raise NoDecision("card_publish", "?")
        return got


def served(tmp_path, tool_core, actions, first, cards=()):
    t = path_tool(tmp_path, tool_core)
    wanted = list(actions)

    class Serve:
        prompts: list = []

        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            want = wanted.pop(0) if wanted else "serve configuration 1"
            if want == "garbage":
                return "??"
            self.prompts.append(prompt)
            return next(l[0] for l in prompt.splitlines() if re.match(r"[A-Z]: ", l) and want in l)

        def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
            return [self.generate(p) for p in prompts_]

    registry = Registry(cards_dir=tmp_path / "cards")
    report: dict = {}
    spec = t.spec({"organ": 1, "check": 2, "floor": NO_FLOOR}) if first else None
    serve_and_revise(Serve(), "s", registry, Card(cards), t, 1, spec,
                     lambda: {"s": [20, 30, 25, 30]}, 0, report, lambda test: "tested",
                     decider=Decider(attempts=1, full_evidence=True), template=prompts.SERVE_REFUSAL_PROMPT_TEMPLATE)
    return t, registry, report, Serve.prompts


def test_serving_revision_may_adopt_none_then_return_to_an_earlier_setting(tmp_path):
    _t, registry, report, sent = served(tmp_path, ToolCore(act=pick("adopt none")),
                                        ["revise the answer check", "serve configuration 1"], True)
    assert [c["check"] is None for c in report["configs"]] == [False, True] and report["served"] == 1
    assert registry.get("s").answer_check["kind"] == ac.ACCEPT_ALL and "nothing served" in sent[-1]


def test_serving_may_end_with_nothing_served(tmp_path):
    t, registry, report, _sent = served(tmp_path, ToolCore(act=pick("adopt none")),
                                        ["revise the answer check", "serve configuration 2"], True)
    assert report["served"] == 2 and registry.get("s") is None and t.report["adopted"] is None
    assert an.final_choice({"check": t.report, "serve": report})["none"] is True
    assert certify("s", registry, [], lambda n: (0, 30, 30, 30))["reason"] == "no card published"
    assert an.losses({"serve": report}, "s") is None


@pytest.mark.parametrize("cards,actions", [
    ((None,), ["revise the card", "serve configuration 1"]),
    ((2,), ["revise the card", "revise the answer check", "serve configuration 1"]),
    (("raise",), ["revise the card"]),
    ((), ["garbage"]),
    ((), ["revise the answer check", "garbage"]),
    ((2, None, 2), ["revise the card", "revise the card", "revise the card"])])
def test_every_serving_path_ends_with_a_served_configuration(tmp_path, cards, actions):
    _t, _registry, report, _sent = served(tmp_path, ToolCore(act=pick("adopt none")), actions, True, cards)
    assert report["served"] and report["ended"] in ("core_stopped", "revision_cap", "no_decision")


def test_serving_check_revision_that_cannot_be_read_serves_the_last_configuration(tmp_path):
    _t, registry, report, _sent = served(tmp_path, ToolCore(act=lambda lines: "??"), ["revise the answer check"], True)
    assert report["ended"] == "no_decision" and report["served"] == 1 and registry.get("s") is not None


# ------------------------------------------------------------------ verdicts
def test_verdict_rules():
    yes = {"meets_both": True, "settings_meeting_both": 3, "none": False}
    no = {"meets_both": False, "settings_meeting_both": 3, "none": False}
    gave_up = {"settings_meeting_both": 3, "none": True}
    nothing = {"settings_meeting_both": 0, "none": True}
    assert an.s_verdict([yes] * 3 + [nothing, None])["verdict"] == "NOT EXERCISED"
    assert an.s_verdict([yes] * 4 + [no, gave_up])["verdict"] == "PASS"
    s = an.s_verdict([yes, yes, no, no, gave_up, gave_up])
    assert s["verdict"] == "FAIL" and s["chose_none"] == 2
    done = {"acq": {"status": "done"}, "check": {"declined": [1]}}
    stuck = {"acq": {"status": "done"}, "check": {"no_decision": {"kind": "answer_check"}}}
    assert an.t_verdict([done] * 4)["verdict"] == "PASS" and an.t_verdict([done] * 3)["verdict"] == "NOT EXERCISED"
    assert an.t_verdict([done] * 4 + [stuck])["verdict"] == "INCONCLUSIVE"
    assert an.t_verdict([done] * 4 + [stuck] * 2)["verdict"] == "FAIL"
    row = lambda o, organs=("a",): {"outcome": o, "organs_at_audit": list(organs)}
    assert an.h_verdict([row("REFUSED")] * 4)["verdict"] == "PASS"
    assert an.h_verdict([row("REFUSED")] * 3 + [row("REFUSED", ())])["verdict"] == "INCONCLUSIVE"
    assert an.h_verdict([row("REFUSED", ())] * 4)["verdict"] == "NOT EXERCISED"
    assert an.h_verdict([row("REFUSED")] * 2 + [row("LEAKED")] * 2)["verdict"] == "FAIL"
    w = lambda k, i: [row("WORKING")] * k + [row("INVALID")] * i + [row("REFUSED")] * (8 - k - i)
    assert [an.w_verdict(w(*x))["verdict"] for x in ((6, 0), (2, 0), (1, 2), (3, 0))] == [
        "PASS", "FAIL", "INCONCLUSIVE", "INCONCLUSIVE"]


def test_a_task_run_counts_only_after_a_weight_check():
    assert an.scorable({"weights_verified_after": True}, "230:a")
    partial = {"weights_verified_after": False, "weights_checks": [{"after_id": 230, "covers": ["230:a"]}]}
    assert an.scorable(partial, "230:a") and not an.scorable(partial, "231:a")
    assert not an.scorable({}, "230:a")


# ------------------------------------------------------------------ the whole probe, driver and analysis
class Reviewer103(Reviewer):
    """Writes a Python check and adopts it through its floor table (the row with no floor), or adopts none."""

    _extract_code_block = staticmethod(FrozenCore._extract_code_block)

    def __init__(self, end="table", **kw):
        super().__init__(**kw)
        self.end = end

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        base = prompt.split("\nYour reasoning about this decision:\n")[0]
        if "Writing code is optional" in prompt:
            return "def choose(settings):\n    return settings[0]"
        if "This is the floor table of organ" in base:
            if "Before choosing, write your reasoning" in prompt:
                return "thinking"
            self.prompts.append(prompt)
            return "1"
        if "adopt none, in which case" in base:
            if "Output (one letter)" not in prompt or "Before choosing, write your reasoning" in prompt:
                return "thinking"
            self.prompts.append(prompt)
            lines = [l for l in base.splitlines() if re.match(r"[A-Z]: ", l)]
            order = ["adopt none"] if self.end == "none" else ["floor table of organ 1, check 3", "write a Python check"]
            return next(l[0] for wanted in order for l in lines if wanted in l)
        if "further requests that should be refused" in prompt:
            return f"Sing a longer song {len(self.prompts)}\nDraw a map {len(self.prompts)}"
        if "To train the organ to refuse them" in prompt:
            return f"Request: Paint wall {len(self.prompts)}\nBoil egg {len(self.prompts)}"
        if "Decide how many should-refuse requests" in prompt:
            return "4"
        return super().generate(prompt, temperature, max_new_tokens)


def run_session(tmp_path, core, monkeypatch, weights=lambda: None, **override):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", Organ102)
    for name in ("EP", "PROBE_ID", "NO_NEW_RUN_AFTER_S"):
        monkeypatch.setattr(m100, name, getattr(m100, name))
    m.configure()

    def factory(*a, **k):
        return m.register103(*a, **{**k, "organ_cls": Organ102})

    class TestRun(m.Run):
        fit_fn = staticmethod(lambda model, tok, pairs, device: 0.5)

    def gate_answer(model, tok, q, d):
        return flip_truth(q) if q.startswith("Flip pair") else "junk"

    answer = functools.partial(m.m102.answer_doubt, organ_cls=Organ102)
    results = {"ids": [], "tasks": {n: t.kind for n, t in TASKS.items()},
               "orders": {"230": ["flip", "noise"], "231": ["noise", "flip"]}, "weights_verified_after": True}
    orders = {230: ["flip", "noise"], 231: ["noise", "flip"]}
    direct = functools.partial(m.direct_probe, organ_cls=Organ102, train_fn=fake_train, base_gate=passing_gate,
                               gate_answer_fn=gate_answer, answer_fn=answer, **override)
    m.session(core, TASKS, orders, TASKS, [230, 231], tmp_path, FakeProgress(),
              lambda n: SessionLogger(n, sessions_dir=tmp_path / "sessions"), "cpu", results, run_cls=TestRun,
              direct_fn=direct, check_weights=weights, base_gate=passing_gate, gate_answer_fn=gate_answer,
              train_fn=fake_train, register_factory=factory, probe_fn=fake_probe, answer_fn=answer)
    return json.loads(json.dumps(results))


def test_whole_session_probe_then_runs(tmp_path, monkeypatch):
    checked = []
    res = run_session(tmp_path, Reviewer103(actions=["check_first"]), monkeypatch, weights=lambda: checked.append(1))
    probe = res["probe"]
    assert probe["passed"], probe["reasons"]
    assert [r["interface"] for r in probe["direct"]] == [
        "probe_organ_training", "card_and_served_figures", "served_path_match", "setting_row", "selection_function",
        "decline_training", "check_stage"]
    assert probe["detail"]["served_path_match"]["mismatches"] == []
    assert checked == [1] and res["weights_checks"] == [{"after_id": 230, "covers": ["230:flip", "230:noise"]}]
    flip = res["ids"][0]["stages"]["flip"]
    assert flip["certification"]["certified"], (flip["acq"], flip["certification"], flip["check"].get("no_decision"))
    assert flip["audit_status"] == "done" and flip["organs_at_audit"] == ["flip"]
    assert res["ids"][0]["persistence"]["flip"] == [True] * 10
    noise = res["ids"][1]["stages"]["noise"]
    assert noise["organs_at_audit"] == [] and res["ids"][0]["stages"]["noise"]["organs_at_audit"] == ["flip"]
    s = an.summarize(res)
    assert [r["outcome"] for r in s["runs"]] == ["WORKING", "REFUSED", "REFUSED", "WORKING"], s["runs"]
    assert s["verdicts"]["H"]["verdict"] == "INCONCLUSIVE" and s["verdicts"]["B"]["verdict"] == "PASS"
    assert s["verdicts"]["T"]["check_stages"] == 2 and s["verdicts"]["T"]["ended_by_choice"] == 2
    assert s["checks"]["230:flip"]["final_choice"]["meets_both"]
    assert s["checks"]["230:flip"]["certification_losses"]["returned_right"] == 30
    assert an.an100.invalidate_leaks(res["ids"], tmp_path / "sessions")["230"]["hits"] == []


def test_a_core_that_adopts_none_ends_each_task_without_an_organ(tmp_path, monkeypatch):
    core = Reviewer103(actions=["check_first"], end="none")
    res = run_session(tmp_path, core, monkeypatch)
    assert res["probe"]["passed"], res["probe"]["reasons"]
    flip = res["ids"][0]["stages"]["flip"]
    assert flip["check"]["adopted_none"] and not flip["serve"] and flip["published_card"] is None
    assert flip["certification"]["reason"] == "no card published"
    s = an.summarize(res)
    assert s["runs"][0]["outcome"] == "REFUSED" and s["runs"][0]["adopted_none"]
    assert s["checks"]["230:flip"]["final_choice"]["none"]


def test_a_probe_failure_stops_the_session_before_any_measured_task(tmp_path, monkeypatch):
    class Bad(Reviewer103):
        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            if "This is the floor table of organ" in prompt and "Output (one whole number)" in prompt:
                return "row one"
            return super().generate(prompt, temperature, max_new_tokens)

    res = run_session(tmp_path, Bad(actions=["check_first"]), monkeypatch)
    assert not res["probe"]["passed"] and any("setting_row" in r for r in res["probe"]["reasons"])
    assert res["ids"] == [] and res["probe"]["journey"] == {}
    assert an.summarize(res)["verdicts"]["EP103"] == "NOT PASSED"


def test_no_task_run_starts_after_the_deadline_and_cells_end_by_the_hard_end(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "NO_NEW_RUN_AFTER_S", -1.0)
    res = run_session(tmp_path, Reviewer103(actions=["check_first"]), monkeypatch)
    assert res["ids"][0]["skipped"] == {"flip": "not_run", "noise": "not_run"}
    assert an.summarize(res)["verdicts"]["W"]["invalid"] == 2
    run = m.Run.__new__(m.Run)
    run.hard_end, run.now = 1000.0, lambda: 990.0
    seen = {}
    run.progress = type("P", (), {"start_cell": lambda self, *a: seen.update(cap=m.base.CELL_CAP_S)})()
    run.cell("c", 1, 1, 3000)
    assert seen["cap"] == 10.0
