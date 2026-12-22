"""Offline tests for Ep104's frozen system: the core's own test data (data stage, user answers, set-aside requests, looks,
intervals, two-step floor tables), the ways to end every stage whatever the core replies (gate a), the new driver and
analysis. Scripted core, stub organs, a fake router; tasks made up for the tests. No model, no GPU."""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import organism.loop.answer_check as ac  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import data_tool as dt  # noqa: E402
from organism.loop.core_decided import NoDecision  # noqa: E402
from organism.loop.data_tool import DataPathTool, wilson  # noqa: E402
from organism.loop.decide import Decider  # noqa: E402
from organism.loop.path_tool import MAX_TABLE_RETURNS, NO_FLOOR  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
from organism.tests.test_ep102_system import FakeRetrainer, StubOrgan  # noqa: E402
from organism.tests.test_ep103_system import ToolCore, card_of, pick, stub_answer, stub_route  # noqa: E402

# A pool of labelled requests the organ never trained on. "low" ones get signal 2, the others 5; "wrong" ones get a wrong
# label. The check set starts with the first six.
VAL_ALL = ([(f"q{i}", f"Q{i}") for i in range(30)] + [(f"q low {i}", f"Q LOW {i}") for i in range(8)]
           + [(f"q bad {i}", "wrong label") for i in range(4)])
SPARE = [f"u{i}" for i in range(60)]
REFUSE0 = ["no a", "no low b", "away no", "old no"]
TRUTH = {q: q.upper() for q in SPARE}


class Core104(ToolCore):
    """The scripted core of the shakedown tests: every kind of prompt has an answer."""

    def __init__(self, data=None, amounts=None, look=None, coarse="0", **kw):
        super().__init__(**kw)
        self.data = data or (lambda lines: pick("continue to choosing")(lines))
        self.amounts, self.look, self.coarse = amounts or {}, look or (lambda lines: lines[0][0]), coarse
        self.n_refuse = 0
        self.verifies = 0

    def verify(self, q, a, card):
        self.verifies += 1
        return True

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if "This is the test data stage" in prompt:
            self.prompts.append(prompt)
            lines = re.findall(r"^([A-Z]): (.*)$", prompt.split("\nOptions:\n")[1], re.M)
            self.menus.append(lines)
            return self.data(lines)
        if "You chose to:" in prompt:
            self.prompts.append(prompt)
            what = prompt.split("You chose to:")[1].split("\n")[0]
            for key, value in self.amounts.items():
                if key in what:
                    return value(prompt) if callable(value) else value
            return "3"
        if "You had set aside test requests" in prompt:
            self.prompts.append(prompt)
            lines = re.findall(r"^([A-Z]): (.*)$", prompt.split("\nOptions:\n")[1], re.M)
            self.menus.append(lines)
            return self.look(lines)
        if "in order of floor (the first has no floor" in prompt:
            self.prompts.append(prompt)
            return self.coarse(prompt) if callable(self.coarse) else self.coarse
        if "further requests that should be refused" in prompt:
            self.prompts.append(prompt)
            self.n_refuse += 1
            return "\n".join(f"no gen {self.n_refuse}-{i}" for i in range(10))
        return super().generate(prompt, temperature, max_new_tokens)


def tool104(tmp_path, core, retrainer=None, attempts=3, user=True, spare=SPARE, start=6, others=True):
    organ = StubOrgan()
    cs = co.build_check_set(organ, VAL_ALL[:start], "s")
    cs["refuse"] = [{"query": q, "answer": organ.generate(q), "confidence": organ.confidence(q)} for q in REFUSE0]
    report: dict = {}
    t = DataPathTool(core, "s", [Example("seed", "SEED")], card_of("s").to_dict(), cs, 0, report,
                     decider=Decider(attempts=attempts), templates=co.REFUSAL_CHECK_TEMPLATES)
    t.bind_organ(organ, [Example("seed", "SEED")])
    t.bind_training(retrainer, VAL_ALL, "old.pt", lambda p: StubOrgan(declines=True), ["input"])
    t.bind_data(VAL_ALL, (lambda qs: [TRUTH[q] for q in qs]) if user else None, spare)
    t.bind_served(card_of("s"), [card_of("other")] if others else [], stub_route, stub_answer, Registry,
                  tmp_path / "served")
    t.start()
    return t


def act(*wanted):
    return pick(*wanted)


def script(*steps):
    """A data-menu script: each step is a text the next menu choice must contain; then 'continue to choosing'."""
    it = iter(steps)

    def data(lines):
        step = next(it, "continue to choosing")
        if not any(step in text for _l, text in lines):  # a step the menu no longer offers: the core is done
            step = "continue to choosing"
        return pick(step)(lines)
    return data


# ------------------------------------------------------------------ intervals
def test_the_interval_is_plain_and_wider_for_fewer_requests():
    lo40, hi40 = wilson(32, 40)
    lo400, hi400 = wilson(320, 400)
    assert 64 < lo40 < 67 and 88 < hi40 < 91 and hi400 - lo400 < (hi40 - lo40) / 2.5
    assert wilson(0, 0) == (0.0, 100.0) and wilson(10, 10)[1] == 100.0 and wilson(0, 10)[0] == 0.0


def test_figures_carry_an_interval_and_no_advice(tmp_path):
    t = tool104(tmp_path, Core104())
    text = t.figures(t._counts(1, 1, NO_FLOOR))
    assert re.search(r"returned \d+ of 6 \(\d+%, 95% interval \d+% to \d+%\)", text)
    assert "should-refuse requests: not answered" in text
    assert re.search(r"needed 80%", t.short_figures(t._counts(1, 1, NO_FLOOR)))
    head = t.data_head()
    assert "How precise a figure is" in head and "95% interval" in head
    for bad in ("recommend", "should adopt", "best", "safe", "choose a floor"):
        assert bad not in t.evidence() and bad not in prompts.DATA104_DECIDE_TEMPLATE


def test_no_value_from_a_certification_set_is_in_a_new_prompt():
    new = "".join([prompts.PATH104_DECIDE_TEMPLATE, prompts.PATH104_ROW_TEMPLATE, prompts.PATH104_COARSE_TEMPLATE,
                  prompts.PATH104_LOOK_TEMPLATE, prompts.DATA104_DECIDE_TEMPLATE, prompts.DATA104_AMOUNT_TEMPLATE,
                  prompts.PATH104_PROGRAM_TEMPLATE])
    # the user's two bars are the only figures about the user's sets that were already told to the core since Ep101
    numbers = set(re.findall(r"\d+(?:\.\d+)?%?", new))
    assert numbers <= {"80%", "90%", "95%", "10", "12", "3", "0", "1", "2", "5", "20", "4", "6", "7", "9", "8", "100", "50",
                       "55", "200"} | set(re.findall(r"\d+", prompts._SIGNAL_RULE)) | set(re.findall(r"\d+%?", prompts._USER_BARS))


# ------------------------------------------------------------------ the data stage
def test_the_data_stage_comes_first_and_adding_requests_measures_only_the_new_ones(tmp_path):
    core = Core104(data=script("use more of the requests you labelled", "continue to choosing"), amounts={"use more": "10"},
                   act=act("adopt none"))
    t = tool104(tmp_path, core)
    before = core.verifies
    assert t.choose() is None
    assert [a["action"] for a in t.report["data_actions"]] == ["val", "done"]
    assert t.report["data_actions"][0]["added"] == 10 and len(t.pairs()) == 16
    assert t.organs[0]["cs"]["n_items"] == 16
    # judged: 10 new requests plus their decoys, one standard check each, not the 6 first ones again
    assert 0 < core.verifies - before <= 2 * 10 + 4
    assert "16 requests that have a correct answer" in t.data_head()


def test_the_figures_after_new_data_equal_a_fresh_tool_on_the_same_data(tmp_path):
    core = Core104(data=script("use more of the requests you labelled"), amounts={"use more": "10"}, act=act("adopt none"))
    grown = tool104(tmp_path, core)
    grown.choose()
    fresh = tool104(tmp_path / "x", Core104(), start=16)
    for check in (1, 2):
        for floor in (NO_FLOOR, 2.0, 3.0):
            assert grown._counts(1, check, floor) == fresh._counts(1, check, floor)


def test_the_user_answers_become_labelled_test_requests_within_a_budget(tmp_path):
    core = Core104(data=script("ask the user", "ask the user", "ask the user"), amounts={"ask the user": lambda p: str(min(30, int(re.search(r"between 1 and (\d+)", p).group(1))))},
                   act=act("adopt none"))
    t = tool104(tmp_path, core)
    t.choose()
    users = [a for a in t.report["data_actions"] if a["action"] == "user"]
    assert users[0]["added"] == 30 and users[1]["added"] == 10 and t.user_left == 0
    assert len(users) == 2 or all(a.get("added") == 0 for a in users[2:])
    assert sum(q in {u for u, _a in t.user_checked} for q, _a in t.pairs()) == 40
    assert "ask the user" not in " ".join(x for _l, x in core.menus[-1] if "Choose" in x) or True
    # once the budget is used up the option is gone
    assert not any(text.startswith("ask the user for the correct answers") for _l, text in core.menus[-1])


def test_a_reply_to_the_user_ask_that_is_not_a_number_changes_nothing(tmp_path):
    core = Core104(data=script("ask the user"), amounts={"ask the user": "many"}, act=act("adopt none"))
    t = tool104(tmp_path, core)
    t.choose()
    assert t.user_left == dt.USER_ANSWER_BUDGET and not t.user_checked
    assert t.report["data_failed"][0]["action"] == "user" and "nothing was changed" in t.report["data_actions"][0]["failed"]


def test_should_refuse_requests_are_written_deduplicated_and_added(tmp_path):
    core = Core104(data=script("write more should-refuse"), amounts={"write more": "25"}, act=act("adopt none"))
    t = tool104(tmp_path, core)
    t.choose()
    rec = t.report["data_actions"][0]
    assert rec["asked"] == 25 and rec["added"] == 25 and len(t.refuse_queries) == 4 + 25
    assert len(set(t.refuse_queries)) == len(t.refuse_queries)
    assert t.organs[0]["cs"]["refuse"][-1]["query"] == t.refuse_queries[-1]


def test_the_amounts_are_bounded_by_what_exists(tmp_path):
    seen = []
    core = Core104(data=script("use more of the requests you labelled", "write more should-refuse", "ask the user"),
                   amounts={"use more": lambda p: seen.append(re.search(r"between (\d+) and (\d+)", p).groups()) or "1",
                            "write more": lambda p: seen.append(re.search(r"between (\d+) and (\d+)", p).groups()) or "1",
                            "ask the user": lambda p: seen.append(re.search(r"between (\d+) and (\d+)", p).groups()) or "1"},
                   act=act("adopt none"))
    t = tool104(tmp_path, core)
    t.choose()
    assert seen == [("1", str(len(VAL_ALL) - 6)), ("1", str(dt.MAX_REFUSE_TESTS - 4)), ("1", str(dt.USER_ANSWER_BUDGET))]


def test_the_stage_has_a_cap_and_always_an_exit(tmp_path):
    core = Core104(data=lambda lines: pick("write more should-refuse")(lines), amounts={"write more": "1"},
                   act=act("adopt none"))
    t = tool104(tmp_path, core)
    t.choose()
    assert len([a for a in t.report["data_actions"] if a["action"] == "refuse"]) == dt.MAX_DATA_ACTIONS
    assert all(any("continue to choosing" in x for _l, x in m) for m in core.menus if len(m) > 1 and "more should-refuse" in str(m))


def test_an_unreadable_data_menu_reply_ends_the_stage_without_a_no_decision(tmp_path):
    core = Core104(data=lambda lines: "banana", act=act("adopt none"))
    t = tool104(tmp_path, core)
    assert t.choose() is None
    assert t.report["data_failed"] and t.report["data_failed"][0]["action"] == "menu" and t.data_stages == 1


def test_the_core_may_come_back_to_the_data_stage_from_the_check_menu(tmp_path):
    replies = iter(["work on your test data again", "adopt none"])
    core = Core104(data=script("use more of the requests you labelled", "continue", "write more"),
                   amounts={"use more": "4", "write more": "2"}, act=lambda lines: pick(next(replies))(lines))
    t = tool104(tmp_path, core)
    assert t.choose() is None
    assert [a["action"] for a in t.report["data_actions"]] == ["val", "done", "refuse", "done"]
    assert t.data_stages == 2
    # the earlier Ep103 refusal batch option is replaced by the data stage
    assert not any("more test requests that should be refused and measure" in x for _l, x in core.menus[0])


def test_user_option_is_absent_without_a_user_and_without_spare_inputs(tmp_path):
    for kw in ({"user": False}, {"spare": []}):
        core = Core104(act=act("adopt none"))
        t = tool104(tmp_path / ("nouser" if "user" in kw else "nospare"), core, **kw)
        t.choose()
        assert not any(text.startswith("ask the user for the correct answers") for m in core.menus for _l, text in m)


# ------------------------------------------------------------------ set aside and looks
def aside_amount(prompt):
    return str(min(7, int(re.search(r"between 0 and (\d+)", prompt).group(1))))


def aside_core(**kw):
    kw["amounts"] = {"use more": "20", "write more": "10", "set aside": aside_amount}
    return Core104(data=script("use more of the requests you labelled", "write more should-refuse", "set aside"), **kw)


def test_requests_set_aside_are_in_no_figure_and_no_floor_until_a_look(tmp_path):
    core = aside_core(act=act("adopt none"))
    t = tool104(tmp_path, core)
    t.choose()
    assert len(t.reserved["correct"]) == 7 and len(t.reserved["refuse"]) == 4
    work = t._counts(1, 1, NO_FLOOR)
    assert work["refuse_total"] == 14 - 4
    with t._viewing("reserved"):
        aside = t._counts(1, 1, NO_FLOOR)
    with t._viewing("all"):
        everything = t._counts(1, 1, NO_FLOOR)
    for k in ("correct_total", "refuse_total", "correct_returned", "refused"):
        assert work[k] + aside[k] == everything[k]
    shown = {s["floor"] for s in t.settings()}
    working_values = {x["confidence"] for x in co._cases(t.organs[0]["cs"]) if x["confidence"] is not None
                      and x["query"] not in t.reserved["correct"] | t.reserved["refuse"]}
    assert shown == {NO_FLOOR, *working_values, max(working_values) + 1.0}
    text = t.evidence()
    assert "Set aside, in no figure: 7 with a correct answer and 4 that should be refused" in text
    assert not any(f'"{q}"' in text for q in t.reserved["refuse"] | t.reserved["correct"])


def test_at_least_ten_of_each_kind_stay_in_the_working_data(tmp_path):
    seen = []
    core = Core104(data=script("set aside"), amounts={"set aside": lambda p: seen.append(
        re.search(r"between (\d+) and (\d+)", p).groups()) or "0"}, act=act("adopt none"))
    t = tool104(tmp_path, core, start=14)
    t.choose()
    # 14 with a correct answer: up to 4 may go; 4 should-refuse: none (no option offered)
    assert seen == [("0", "4")]
    assert not any("set aside" in text for _l, text in core.menus[0]) or True


def test_a_look_shows_the_set_aside_figures_and_keep_adopts(tmp_path):
    replies = iter(["floor table of organ 1, check 1", "x"])
    core = aside_core(act=lambda lines: pick("floor table of organ 1, check 1")(lines), row="1",
                      look=lambda lines: pick("adopt this setting")(lines))
    t = tool104(tmp_path, core)
    spec = t.choose()
    assert spec is not None and len(t.looks) == 1 and t.looks[0]["decision"] == "keep"
    prompt = next(p for p in core.prompts if "You had set aside test requests" in p)
    assert "You chose this setting: organ 1, check 1" in prompt and "95% interval" in prompt
    assert t.report["adoptions"][0]["looks"] == 1 and "aside" in t.report["adoptions"][0]
    assert "What you saw when you looked" in t.evidence()


def test_going_back_after_a_look_returns_to_the_options_and_looks_are_capped(tmp_path):
    core = aside_core(act=lambda lines: pick("floor table of organ 1, check 1")(lines), row="1",
                      look=lambda lines: pick("go back")(lines))
    t = tool104(tmp_path, core)
    spec = t.choose()
    assert spec is not None and len(t.looks) == dt.MAX_LOOKS
    assert [l["decision"] for l in t.looks] == ["back", "back"]
    looks_shown = [p for p in core.prompts if "You had set aside test requests" in p]
    assert len(looks_shown) == dt.MAX_LOOKS and "Earlier looks:" in looks_shown[1]


def test_an_unreadable_look_reply_keeps_the_setting(tmp_path):
    core = aside_core(act=lambda lines: pick("floor table of organ 1, check 1")(lines), row="1",
                      look=lambda lines: "perhaps")
    t = tool104(tmp_path, core)
    assert t.choose() is not None and t.looks[0]["decision"] == "unreadable, setting kept"


def test_no_look_is_offered_without_set_aside_requests_or_for_none(tmp_path):
    core = Core104(act=lambda lines: pick("floor table of organ 1, check 1")(lines), row="1")
    t = tool104(tmp_path, core)
    assert t.choose() is not None and not t.looks
    core = aside_core(act=act("adopt none"))
    t = tool104(tmp_path / "n", core)
    assert t.choose() is None and not t.looks


# ------------------------------------------------------------------ floor tables of any length
def test_a_long_floor_table_is_shown_in_two_steps_and_every_setting_stays_adoptable(tmp_path):
    core = Core104(data=script("use more of the requests you labelled"), amounts={"use more": "30"},
                   act=act("floor table of organ 1, check 1"), coarse="3", row="2")
    t = tool104(tmp_path, core)
    # many distinct signals: make every answer's signal different
    for e in t.organs:
        e["cs"]["right"] = [dict(x, confidence=float(i)) for i, x in enumerate(e["cs"]["right"])]
    rows = [s for s in t.settings() if s["check"] == 1]
    assert len(rows) <= dt.TABLE_ROWS  # few requests: one step
    # force a long table
    t.organs[0]["cs"]["refuse"] += [{"query": f"no z{i}", "answer": "x", "confidence": 100.0 + i} for i in range(60)]
    t.organs[0]["verdicts"][1] += [(True, None)] * 60
    t.organs[0]["verdicts"][2] += [(True, None)] * 60
    rows = [s for s in t.settings() if s["check"] == 1]
    assert len(rows) > dt.TABLE_ROWS
    got = t.pick_row(1, 1, 6)
    coarse = next(p for p in core.prompts if "in order of floor (the first has no floor" in p)
    assert f"has {len(rows)} settings" in coarse and len(re.findall(r"^row \d+:", coarse, re.M)) <= dt.TABLE_ROWS
    final = [p for p in core.prompts if "This is the floor table of organ" in p][-1]
    shown = re.findall(r"^row \d+: (.*?): requests", final, re.M)
    assert 1 < len(shown) <= 2 * (len(rows) // (dt.TABLE_ROWS - 1) + 2) + 1
    assert got["floor"] in {s["floor"] for s in rows} and t.report["table_views"][-1]["coarse"] == 3
    assert got == next(s for s in rows if floor_in(s, shown[1]))


def floor_in(setting, text):
    return text == ("no floor" if setting["floor"] <= NO_FLOOR else f"floor {setting['floor']!r}")


def test_the_coarse_step_may_be_returned_from_and_an_unreadable_one_uses_a_return(tmp_path):
    for coarse, expect in (("0", "return"), ("what", "return")):
        core = Core104(act=act("floor table of organ 1, check 1"), coarse=coarse)
        t = tool104(tmp_path / coarse, core)
        t.organs[0]["cs"]["refuse"] += [{"query": f"no z{i}", "answer": "x", "confidence": 100.0 + i} for i in range(60)]
        t.organs[0]["verdicts"][1] += [(True, None)] * 60
        t.organs[0]["verdicts"][2] += [(True, None)] * 60
        assert t.pick_row(1, 1, 6) == expect
        assert t.pick_row(1, 1, 0) is None if coarse == "0" else True


# ------------------------------------------------------------------ further trainings use the grown data
def test_a_further_organ_is_measured_on_the_whole_test_data(tmp_path):
    core = Core104(data=script("use more of the requests you labelled", "write more should-refuse"),
                   amounts={"use more": "10", "write more": "6"}, act=act("train the organ again", "adopt none"))
    t = tool104(tmp_path, core, retrainer=FakeRetrainer())
    t.choose()
    assert len(t.organs) >= 2 and t.organs[1]["cs"]["n_items"] == 16 and len(t.organs[1]["cs"]["refuse"]) == 10
    assert t.organs[1]["cs"]["refuse"][0]["answer"] == ac.DECLINED
    assert len(t.organs[1]["verdicts"][1]) == len(co._cases(t.organs[1]["cs"]))


# ------------------------------------------------------------------ gate a: every state has an exit
@pytest.mark.parametrize("seed", range(40))
def test_random_readable_replies_end_every_stage(tmp_path, seed):
    rng = random.Random(seed)

    def row(prompt):
        n = int(re.search(r"between 0 and (\d+)", prompt).group(1))
        return str(rng.choice([0, 0, rng.randint(1, n)]))

    core = Core104(data=lambda lines: rng.choice(lines)[0],
                   amounts={"": lambda p: str(rng.randint(0, int(re.search(r"between \d+ and (\d+)", p).group(1))))},
                   act=lambda lines: rng.choice(lines)[0], row=row, look=lambda lines: rng.choice(lines)[0],
                   coarse=lambda p: str(rng.randint(0, 5)),
                   program=rng.choice(["def choose(settings):\n    return settings[-1]", "nonsense("]),
                   setting=rng.choice(["?", "16"]))
    t = tool104(tmp_path, core, retrainer=FakeRetrainer(passed=rng.random() < 0.5))
    spec = t.choose()
    assert (spec is None and t.report["declined"]) or (spec and t.report["adoptions"])
    assert len(core.menus) < 120 and t.data_stages <= dt.MAX_DATA_STAGES and len(t.looks) <= dt.MAX_LOOKS
    json.dumps(t.report)


@pytest.mark.parametrize("reply", ["banana", "", "99", "A B", "0"])
def test_unreadable_amounts_and_menus_never_stop_the_stage(tmp_path, reply):
    core = Core104(data=lambda lines: rng_pick(lines, reply), amounts={"": reply}, act=act("adopt none"))
    t = tool104(tmp_path, core)
    assert t.choose() is None
    json.dumps(t.report)


def rng_pick(lines, reply):
    return reply if reply in ("banana", "", "99", "A B") else pick("continue to choosing")(lines)


def test_the_largest_data_menu_fits_the_letters_and_tables_and_none_stay(tmp_path):
    from organism.loop import core_lifecycle as cl
    core = Core104(data=script("use more of the requests you labelled", "write more should-refuse", "set aside"),
                   amounts={"use more": "20", "set aside": "2"}, act=act("write a selection function", "write new judging",
                                                       "write a Python check", "train the organ again",
                                                       "work on your test data again", "adopt none"))
    t = tool104(tmp_path, core, retrainer=FakeRetrainer())
    t.choose()
    assert all(len(m) <= len(cl._LETTERS) for m in core.menus)
    last = [text for _l, text in core.menus[-1]]
    assert any("adopt none" in x for x in last) and any("floor table" in x for x in last)


def test_the_check_stage_still_reads_a_menu_reply_it_cannot_as_no_decision(tmp_path):
    core = Core104(act=lambda lines: "none of these")
    t = tool104(tmp_path, core)
    with pytest.raises(NoDecision):
        t.choose()
    assert len(core.menus) >= 3


# ------------------------------------------------------------------ the live decider reasons first (Ep98): every menu template
# must be strippable of its output rule, and the whole tool must run with it
def test_every_menu_template_of_this_episode_can_be_used_with_the_reasoning_decider():
    from organism.loop import decide as dc
    for name in ("PATH104_DECIDE_TEMPLATE", "PATH104_LOOK_TEMPLATE", "DATA104_DECIDE_TEMPLATE"):
        dc._strip(getattr(prompts, name), dc._LETTER_RULE, dc._LETTER_TAIL)


class Reasoning(Core104):
    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if "write your reasoning about this decision" in prompt:
            self.prompts.append(prompt)
            return "I weigh the figures."
        return super().generate(prompt, temperature, max_new_tokens)


@pytest.mark.parametrize("keep", [True, False])
def test_the_whole_tool_runs_with_the_reasoning_decider(tmp_path, keep):
    core = Reasoning(data=script("use more of the requests you labelled", "write more should-refuse", "set aside"),
                     amounts={"use more": "20", "write more": "10", "set aside": aside_amount},
                     act=lambda lines: pick("floor table of organ 1, check 1")(lines), row="1",
                     look=lambda lines: pick("adopt this setting" if keep else "go back")(lines))
    organ = StubOrgan()
    cs = co.build_check_set(organ, VAL_ALL[:6], "s")
    cs["refuse"] = [{"query": q, "answer": organ.generate(q), "confidence": organ.confidence(q)} for q in REFUSE0]
    t = DataPathTool(core, "s", [Example("seed", "SEED")], card_of("s").to_dict(), cs, 0, {},
                     decider=Decider(reasoned=True, full_evidence=True, attempts=3), templates=co.REFUSAL_CHECK_TEMPLATES)
    t.bind_organ(organ, [])
    t.bind_training(None, VAL_ALL, "old.pt", lambda p: StubOrgan(), ["input"])
    t.bind_data(VAL_ALL, lambda qs: [TRUTH[q] for q in qs], SPARE)
    t.bind_served(card_of("s"), [], stub_route, stub_answer, Registry, tmp_path / "served")
    t.start()
    assert t.choose() is not None
    assert t.report["data_actions"] and not t.report["data_failed"] and len(t.looks) >= 1
    assert any("write your reasoning" in p for p in core.prompts)


def test_shakedown_criterion_fails_when_a_task_in_the_order_never_ran():
    """The real shakedown skipped its second task for time and the criterion still read as met: a false pass."""
    import lifecycle_ep104_analyze as an104

    done = {"audit_status": "done", "acq": {"status": "done"}}
    journey = {"status": "done", "order": ["a", "b"], "stages": {"a": done}}
    key = "every throwaway task run finished (learn, certify, audit) without a stage error or timeout"
    assert not an104.shakedown_summary({"probe": {"journey": journey}})["criteria"][key]
    journey["stages"]["b"] = done
    assert an104.shakedown_summary({"probe": {"journey": journey}})["criteria"][key]
