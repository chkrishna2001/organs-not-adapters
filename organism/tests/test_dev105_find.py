"""Development phase before Ep105: the settings that reach two shares the core states (off unless switched on). Code
filters by the stated shares only, keeps floor order, and offers it as one more option. Scripted core, stub organs."""
from __future__ import annotations

import re

import pytest

from organism.eval import render_gate as gate
from organism.loop import data_tool as dt
from organism.loop.decide import REASON_REQUEST
from organism.tests.test_ep103_system import pick
from organism.tests.test_ep104_system import tool104
from organism.tests.test_dev105_tools import Core105

OPTION = "reach two shares you state"


class FindCore(Core105):
    def __init__(self, shares=("0", "0"), listed="1", menu=(OPTION, "adopt none"), **kw):
        super().__init__(**kw)
        self.shares, self.listed, self.menu_wants = shares, listed, list(menu)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        base = prompt.split("\nYour reasoning about this decision:\n")[0]
        mine = ("What is the first share" in base, "What is the second share" in base, "settings reach both." in base,
                "adopt none, in which case" in base and "Options:\n" in base)
        if not any(mine):
            return super().generate(prompt, temperature, max_new_tokens)
        self.prompts.append(prompt)
        if REASON_REQUEST in prompt:
            return "I weigh the figures."
        if mine[0]:
            return self.shares[0]
        if mine[1]:
            return self.shares[1]
        if mine[2]:
            return self.listed
        want = self.menu_wants.pop(0) if len(self.menu_wants) > 1 else self.menu_wants[0]
        return pick(want)(re.findall(r"^([A-Z]): (.*)$", base.split("\nOptions:\n")[1], re.M))


def tool(tmp_path, core, on=True):
    t = tool104(tmp_path, core)
    t.find_tool = on
    t.data_started = True
    t.decider.reasoned = True  # as in production: the question must be in the reasoning call
    return t


def menus(core):
    return [p for p in core.prompts if "Options:\n" in p and "adopt none, in which case" in p and REASON_REQUEST in p]


def test_the_option_is_off_unless_switched_on(tmp_path):
    core = FindCore(menu=("adopt none",))
    t = tool(tmp_path, core, on=False)
    assert dt.DataPathTool.find_tool is False
    t.choose()
    assert OPTION not in menus(core)[0] and not t.report["finds"] and not t.report["find_offers"]


def test_the_other_options_keep_their_order(tmp_path):
    off, on = FindCore(menu=("adopt none",)), FindCore(menu=("adopt none",))
    tool(tmp_path / "off", off, on=False).choose()
    t = tool(tmp_path / "on", on)
    t.choose()
    lines = lambda c: [x[3:] for x in re.findall(r"^[A-Z]: .*$", menus(c)[0], re.M)]
    assert [x for x in lines(on) if OPTION not in x] == lines(off)
    offer = t.report["find_offers"][0]
    assert OPTION in lines(on)[offer["position"] - 1] and offer["of"] == len(lines(off)) + 1


@pytest.mark.parametrize("first,second", [(0, 0), (50, 50), (80, 90)])
def test_exactly_the_settings_reaching_the_stated_shares_are_listed_in_floor_order(tmp_path, first, second):
    core = FindCore(shares=(str(first), str(second)))
    t = tool(tmp_path, core)
    want = [s for s in t.settings() if s["correct_returned"] * 100 >= first * s["correct_total"]
            and s["refused"] * 100 >= second * s["refuse_total"]]
    spec = t.choose()
    view = t.report["finds"][0]
    assert view["matches"] == len(want) and view["total"] == len(t.settings())
    if not want:
        assert spec is None
        return
    assert spec is not None and t.report["adoptions"][0]["via"] == "find"
    table = next(p for p in core.prompts if "settings reach both." in p and REASON_REQUEST in p)
    floors = [s["floor"] for s in sorted(want, key=lambda s: (s["floor"], s["organ"], s["check"]))]
    assert t.report["adoptions"][0]["floor"] == floors[0] and len(re.findall(r"^row \d+: organ", table, re.M)) == len(want)
    assert not gate.check(core.prompts)["problems"]


def test_no_match_is_said_with_the_count_and_the_core_chooses_again(tmp_path):
    core = FindCore(shares=("100", "100"))
    t = tool(tmp_path, core)
    # as if no setting refused anything
    t.settings = lambda real=t.settings: [dict(s, refused=0) for s in real()]
    assert t.choose() is None
    assert t.report["finds"][0]["matches"] == 0
    assert re.search(r"at least 100%[^\n]*: 0 of \d+ measured settings reach both", menus(core)[1])
    assert not gate.check(core.prompts)["problems"]


def test_a_share_that_is_not_a_number_lists_nothing_and_it_is_offered_only_while_returns_are_left(tmp_path):
    core = FindCore(shares=("most", "90"), menu=(OPTION,) * dt.MAX_TABLE_RETURNS + ("adopt none",))
    t = tool(tmp_path, core)
    assert t.choose() is None
    assert len(t.report["finds"]) == dt.MAX_TABLE_RETURNS
    assert OPTION not in menus(core)[-1] and all(f["matches"] is None for f in t.report["finds"])


def test_more_than_a_table_of_matches_is_shown_in_two_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(dt, "TABLE_ROWS", 3)
    core = FindCore(listed="2")
    t = tool(tmp_path, core)
    assert len(t.settings()) > 3
    assert t.choose() is not None
    view = t.report["finds"][0]
    assert view["coarse"] == 2 and view["region"] and view["row"] == 2
    assert any("The list below shows 3 of those" in p for p in core.prompts)
    assert not gate.check(core.prompts)["problems"]
