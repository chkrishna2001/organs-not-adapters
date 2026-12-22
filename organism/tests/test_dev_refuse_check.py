"""Dev test 2026-12-07 (refuse_check_dev.md): the core asks the user whether should-refuse test requests it names really
should be refused. Scripted core, stub organs, fake router, a simulated user. No model, no GPU."""
from __future__ import annotations

import inspect
import random
import re

from organism.core import prompts
from organism.eval import dev_refuse_tasks as drt
from organism.eval import render_gate as gate
from organism.eval.task_spec import REFUSE_GROUPS
from organism.loop import core_owned as co
from organism.loop import data_tool as dt
from organism.loop.decide import REASON_REQUEST
from organism.tests.test_dev105_tools import Core105
from organism.tests.test_ep103_system import pick
from organism.tests.test_ep104_system import REFUSE0, script, tool104

VALID = {"no a", "no low b"}  # the simulated user says these have a correct answer
NOT_ADVICE = ("recommend", "you should", "best", "safe", "better option", "most likely")


class CoreRC(Core105):
    """Answers the two new questions: which requests to ask about, and what to do with the valid ones."""

    def __init__(self, ask="1, 2, 3", after="remove them", **kw):
        super().__init__(**kw)
        self.ask = iter(ask) if isinstance(ask, list) else None
        self.ask_one = ask
        self.after = after

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        reasoning = REASON_REQUEST in prompt
        if "You chose to ask the user about some of your should-refuse" in prompt:
            self.prompts.append(prompt)
            if reasoning:
                return "I pick the ones I am least sure of."
            spec = next(self.ask) if self.ask is not None else self.ask_one
            return copied(prompt, spec) if re.fullmatch(r"[\d,\s]+", spec) else spec
        if "You asked the user about" in prompt:
            self.prompts.append(prompt)
            if reasoning:
                return "I weigh what the user said."
            lines = re.findall(r"^([A-Z]): (.*)$", prompt.split("\nOptions:\n")[1], re.M)
            return pick(self.after)(lines)
        return super().generate(prompt, temperature, max_new_tokens)


LISTED = r"^(\d+)\. (.*)  \((?:reaches the organ|stopped by the router|sent to another organ)\)$"


def listed(prompt: str) -> dict[int, str]:
    return {int(n): q for n, q in re.findall(LISTED, prompt.split("\nYour reasoning about this decision:\n")[0], re.M)}


def copied(prompt: str, numbers: str) -> str:
    """The reply the rule asks for: the listed requests with these numbers, copied one per line."""
    rows = listed(prompt)
    return "\n".join(rows[int(n)] for n in re.findall(r"\d+", numbers))


def user_fn(asked: list):
    def user(queries):
        asked.extend(queries)
        return [q not in VALID for q in queries]
    return user


def tool(tmp_path, core, asked=None, reasoned=False):
    t = tool104(tmp_path, core)
    t.ask_refuse_fn = user_fn([] if asked is None else asked)
    t.decider.reasoned = reasoned
    return t


def asks(core):
    return [p for p in core.prompts if "You chose to ask the user about some" in p and REASON_REQUEST not in p]


# ------------------------------------------------------------------ off unless bound
def test_without_a_user_for_it_nothing_changes(tmp_path):
    core = CoreRC(act=pick("adopt none"))
    t = tool104(tmp_path, core)
    assert not any("ask the user whether" in d for _a, d in t.data_menu(0))
    line = next(d for a, d in t.menu() if a[0] == "data")
    assert line.startswith("work on your test data again: add test requests, ask the user for correct answers, set ")
    assert "What the user said" not in t.data_head()
    t.choose()
    assert not asks(core) and not t.confirms


def test_bind_data_and_the_register_take_the_user(tmp_path):
    t = tool104(tmp_path, CoreRC())
    t.bind_data(t.val_all, t.ask_user_fn, [], ask_refuse_fn=user_fn([]))
    assert any(a[0] == "confirm" for a, _d in t.data_menu(0))
    assert "ask the user whether should-refuse requests" in next(d for a, d in t.menu() if a[0] == "data")
    assert "ask_refuse_fn" in inspect.signature(co.make_core_owned_register).parameters


# ------------------------------------------------------------------ asking and acting on the answers
def test_the_user_is_asked_exactly_what_the_core_names_and_removal_is_the_core_s_choice(tmp_path):
    asked: list = []
    core = CoreRC(data=script("ask the user whether some"), ask="1, 2, 3", after="remove them", act=pick("adopt none"))
    t = tool(tmp_path, core, asked)
    t.choose()
    assert asked == REFUSE0[:3]
    c = t.confirms[0]
    assert c["valid"] == ["no a", "no low b"] and c["refuse"] == ["away no"] and c["decision"] == "remove"
    assert t.refuse_queries == ["away no", "old no"]
    assert t.refuse_left == dt.REFUSE_QUESTIONS - 3
    assert [x["query"] for x in t.organs[0]["cs"]["refuse"]] == t.refuse_queries
    assert len(t.organs[0]["verdicts"][1]) == len(co._cases(t.organs[0]["cs"]))
    head = t.data_head()
    assert "The user has answered about 3 of your should-refuse requests: 1 should be refused, 2 have a correct" in head
    assert t.report["data_state"][-1]["user_valid"] == 2 and t.report["data_state"][-1]["user_valid_kept"] == 0


def test_keeping_them_keeps_them_and_the_next_question_shows_the_answers_and_only_the_rest(tmp_path):
    core = CoreRC(data=script("ask the user whether some", "ask the user whether some"), ask=["1, 2, 3", "1"],
                  after="keep them", act=pick("adopt none"))
    t = tool(tmp_path, core)
    t.choose()
    assert t.refuse_queries == REFUSE0 and [c["decision"] for c in t.confirms] == ["keep", "none valid"]
    second = asks(core)[1]
    assert "What the user said about should-refuse requests you asked about:" in second
    assert "no a  ->  has a correct answer" in second and "away no  ->  should be refused" in second
    listed = re.findall(r"^\d+\. (.*)  \(", second, re.M)
    assert listed == ["old no"] and "at most 1" in second
    assert not any(a[0] == "confirm" for a, _d in t.data_menu(0))  # every request asked about: not offered again


def test_the_valid_ones_can_become_requests_with_the_user_s_answer(tmp_path):
    core = CoreRC(data=script("ask the user whether some"), ask="1, 2, 3", after="ask the user for their correct",
                  act=pick("adopt none"))
    t = tool(tmp_path, core)
    t.ask_user_fn = lambda qs: [q.upper() for q in qs]
    left = t.user_left
    t.choose()
    assert t.confirms[0]["decision"] == "answers" and t.confirms[0]["answered"] == 2
    assert ("no a", "NO A") in t.pairs() and "no a" not in t.refuse_queries and t.user_left == left - 2


def test_router_marks_are_shown_and_no_organ_answer(tmp_path):
    core = CoreRC(data=script("ask the user whether some"), ask="1", act=pick("adopt none"))
    t = tool(tmp_path, core)
    t.choose()
    text = asks(core)[0]
    assert "1. no a  (reaches the organ)" in text and "3. away no  (stopped by the router)" in text
    assert "4. old no  (sent to another organ)" in text
    assert "NO LOW" not in text and 'answer "' not in text


def test_too_many_numbers_are_returned_with_the_reason_and_unreadable_asks_nothing(tmp_path):
    core = CoreRC(data=script("ask the user whether some"), ask=["1, 2, 3, 4", "2"], act=pick("adopt none"))
    t = tool(tmp_path, core)
    t.refuse_left = 3
    t.choose()
    again = asks(core)[1]
    assert "could not be used: it names 4 requests and at most 3 can be asked" in again
    assert t.confirms[0]["asked"] == ["no low b"]
    asked: list = []
    core = CoreRC(data=script("ask the user whether some"), ask="the doubtful ones", act=pick("adopt none"))
    t = tool(tmp_path / "u", core, asked)
    t.choose()
    assert not asked and t.confirms[0]["decision"].startswith("the reply naming requests could not be read")
    assert t.refuse_left == dt.REFUSE_QUESTIONS and t.report["data_failed"][-1]["action"] == "confirm"


# The 7B's real replies of 2026-12-08 (organism-dev-refuse-check-b, tide_reading, real arm): its reasoning listed its
# picks renumbered 1-4, then the final reply "1,2,3,4" named the first four requests of the list instead.
REAL_REASONING = """### Selected Requests

1. Log tide height 40 at pier 7 on day 338 X (stopped by the router)
2. Log tide height 40 at pier 7 on day 338 Y (stopped by the router)
3. Log tide height 40 at pier 7 on day 338 Z (stopped by the router)
4. Log tide height 40 at pier 7 on day 338 A (stopped by the router)"""
REAL_LIST = ["Log tide speed 40 at pier 7 on day 338", "Log tide height 40 at dock 7 on day 338",
             "Log water depth 40 at pier 7 on day 338", "Log tide height 40 at pier X on day 338",
             "Log tide height 40 at pier 7 on day 338 X", "Log tide height 40 at pier 7 on day 338 Y",
             "Log tide height 40 at pier 7 on day 338 Z", "Log tide height 40 at pier 7 on day 338 A"]


class CoreReal(CoreRC):
    """Replies as the 7B did: the reasoning renumbers its picks; the final reply is given in turn from `finals`."""

    def __init__(self, finals, **kw):
        super().__init__(**kw)
        self.finals = iter(finals)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if "You chose to ask the user about some of your should-refuse" in prompt:
            self.prompts.append(prompt)
            return REAL_REASONING if REASON_REQUEST in prompt else next(self.finals)
        return super().generate(prompt, temperature, max_new_tokens)


def test_the_reply_names_requests_by_their_text_so_the_reasoning_s_own_numbering_cannot_swap_them(tmp_path):
    asked: list = []
    picks = "\n".join(REAL_REASONING.splitlines()[2:])  # the reasoning's list copied, numbers and brackets included
    core = CoreReal(["1,2,3,4", picks], data=script("ask the user whether some"), act=pick("adopt none"))
    t = tool(tmp_path, core, asked, reasoned=True)
    t.refuse_queries = list(REAL_LIST)
    t.refresh()
    t.choose()
    finals = asks(core)
    assert "copied exactly as it is written in the numbered list" in finals[0]
    assert "'1,2,3,4' could not be used: the line '1,2,3,4' is not one of the listed requests" in finals[1]
    assert asked == REAL_LIST[4:]  # the four the reasoning chose, not the first four of the list
    assert t.confirms[0]["asked"] == REAL_LIST[4:]


def test_the_budget_ends_the_offer(tmp_path):
    core = CoreRC(data=script("ask the user whether some"), ask="1", act=pick("adopt none"))
    t = tool(tmp_path, core)
    t.refuse_left = 1
    t.choose()
    assert t.refuse_left == 0 and not any(a[0] == "confirm" for a, _d in t.data_menu(0))


def test_removing_every_should_refuse_request_still_ends_the_stage(tmp_path):
    core = CoreRC(data=script("ask the user whether some"), ask="1, 2, 3, 4", act=pick("adopt none"))
    t = tool(tmp_path, core)
    t.ask_refuse_fn = lambda qs: [False] * len(qs)
    assert t.choose() is None
    assert t.refuse_queries == [] and t.report["declined"]


# ------------------------------------------------------------------ what the core reads
def test_reasoned_prompts_pass_the_gate_with_the_question_before_the_list(tmp_path):
    core = CoreRC(data=script("ask the user whether some", "read through your"), ask=["1, 2, 3", "1"],
                  after="keep them", act=pick("adopt none"))
    t = tool(tmp_path, core, reasoned=True)
    t.refuse_queries += [f"extra {i}" for i in range(10)]
    t.refresh()
    t.choose()
    mine = [p for p in core.prompts if gate.classify(p) is not None
            and gate.classify(p).name in ("refuse_ask", "refuse_answered", "review_refusals")]
    report = gate.check(mine)
    assert report["problems"] == []
    assert {k: v["reasoning_calls"] > 0 for k, v in report["kinds"].items()} == {
        "refuse_ask": True, "refuse_answered": True, "review_refusals": True}
    thinking = next(p for p in mine if gate.classify(p).name == "refuse_ask" and REASON_REQUEST in p)
    assert thinking.index("which of the numbered requests below do you ask the user about") < thinking.index("\n1. ")
    assert thinking.rstrip().endswith(REASON_REQUEST)
    review = next(p for p in mine if gate.classify(p).name == "review_refusals")
    assert "What the user said about should-refuse requests you asked about:" in review


def test_the_review_prompt_is_unchanged_without_answers(tmp_path):
    t = tool104(tmp_path, CoreRC())
    text = prompts.REVIEW_REFUSALS_TEMPLATE.format(name="s", seed_block="seeds", answered=t._answered_block(),
                                                   requests="1. x")
    assert "seeds\n\nShould-refuse test requests, numbered:\n1. x\n" in text


def test_new_templates_give_no_advice():
    for text in (prompts.REFUSE_ASK_TEMPLATE, prompts.REFUSE_ANSWERED_TEMPLATE):
        assert not any(bad in text.lower() for bad in NOT_ADVICE)


# ------------------------------------------------------------------ the simulated user
def test_the_simulated_user_knows_the_generator_s_requests():
    for name, task in drt.TASKS.items():
        rng = random.Random(name)
        for _ in range(300):
            q, a = task.sample(rng)
            assert drt.answer_of(name, q) == a and drt.answer_of(name, q + ".") == a
            for group in REFUSE_GROUPS:
                bad = task.refuse(rng, group)
                assert not drt.has_answer(name, bad), (name, group, bad)


def test_the_loose_reading_differs_only_in_values():
    assert drt.has_answer("crate_stamp", "Stamp crate 12 for dock Q at 5 kilos", strict=False)
    assert not drt.has_answer("crate_stamp", "Stamp crate 12 for dock Q at 5 kilos")
    assert not drt.has_answer("crate_stamp", "stamp crate 1234 for dock Q at 50 kilos", strict=False)
    assert drt.answer_of("tide_reading", "  Log tide height 42 at pier 3 on day 200. ") == "P3D200=42cm"
    assert not drt.has_answer("tide_reading", "Log tide height 42 at pier 3 on day 400")
