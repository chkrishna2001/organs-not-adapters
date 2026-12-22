"""Development phase before Ep105: what a choice that misses a bar does (figures; keep or change), the review of the
core's own should-refuse requests, and the gate over what the core reads. Scripted core, stub organs."""
from __future__ import annotations

import re

import pytest

from organism.core import prompts
from organism.eval import render_gate as gate
from organism.loop import data_tool as dt
from organism.loop.core_decided import NoDecision
from organism.loop.decide import REASON_REQUEST
from organism.loop.path_tool import NO_FLOOR
from organism.tests.test_ep103_system import pick
from organism.tests.test_ep104_system import Core104, script, tool104

NOT_ADVICE = ("recommend", "you should adopt", "best", "safe", "better option")


class Core105(Core104):
    def __init__(self, consequence=("keep this",), review="NONE", **kw):
        super().__init__(**kw)
        self.wants = list(consequence)
        self.review = review

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        reasoning = REASON_REQUEST in prompt
        if "reviewing the should-refuse test requests" in prompt:
            self.prompts.append(prompt)
            return "I read them." if reasoning else (self.review(prompt) if callable(self.review) else self.review)
        if "This is what that setting does" in prompt:
            self.prompts.append(prompt)
            if reasoning:
                return "I read it."
            want = self.wants.pop(0) if len(self.wants) > 1 else self.wants[0]
            lines = re.findall(r"^([A-Z]): (.*)$", prompt.split("\nOptions:\n")[1], re.M)
            return pick(want)(lines)
        if reasoning:
            self.prompts.append(prompt)
            return "I weigh the figures."
        return super().generate(prompt, temperature, max_new_tokens)


def shown(core):
    return [p for p in core.prompts if "This is what that setting does" in p and REASON_REQUEST not in p]


def test_adopting_none_shows_what_none_does_and_keeping_it_stands(tmp_path):
    core = Core105(act=lambda lines: pick("adopt none")(lines))
    t = tool104(tmp_path, core)
    assert t.choose() is None and len(shown(core)) == 1
    text = shown(core)[0]
    assert "You chose: adopt none" in text and "returned for 0 of 6" in text and "requests short of it" in text
    assert "open the same floor table" not in text
    assert t.consequences[0]["decision"] == "keep" and t.report["declined"]
    assert not any(bad in text.lower() for bad in NOT_ADVICE)


def test_a_row_that_misses_a_bar_can_be_chosen_again_and_the_history_is_shown(tmp_path):
    rows = iter(["1", "2"])
    core = Core105(consequence=("open the same", "keep this"), act=lambda lines: pick("floor table of organ 1, check 1")(lines),
                   row=lambda prompt: next(rows, "2"))
    t = tool104(tmp_path, core)
    spec = t.choose()
    assert spec is not None
    assert [c["decision"] for c in t.consequences][0] == "again"
    tables = [p for p in core.prompts if "This is the floor table of organ" in p]
    assert "did not keep" not in tables[0] and "did not keep" in tables[-1]
    assert len(t.report["adoptions"]) == 1 and len(t.report["decisions"]) == 1  # the table was reopened, not the menu


def test_the_consequence_is_shown_a_bounded_number_of_times_and_code_never_blocks(tmp_path):
    core = Core105(consequence=("go back",), act=lambda lines: pick("adopt none")(lines))
    t = tool104(tmp_path, core)
    assert t.choose() is None
    assert len(shown(core)) == dt.MAX_CONSEQUENCES == len(t.consequences)
    assert t.report["declined"]


def test_no_consequence_for_a_choice_that_meets_both(tmp_path):
    core = Core105(act=lambda lines: pick("adopt none")(lines))
    t = tool104(tmp_path, core)
    meeting = {"organ": 1, "check": 1, "floor": NO_FLOOR}
    t._counts = lambda organ, check, floor: {**dict.fromkeys(__import__("organism.loop.path_tool").loop.path_tool.SETTING_KEYS, 0),
                                             "organ": organ, "check": check, "floor": floor, "correct_total": 10,
                                             "correct_returned": 8, "refuse_total": 10, "refused": 9}
    assert t._consequence(meeting, True, "") == "keep" and not shown(core)
    assert t._consequence_figures(meeting)[3]


def test_an_unreadable_consequence_reply_keeps_the_choice(tmp_path):
    class Bad(Core105):
        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            if "This is what that setting does" in prompt:
                return "perhaps"
            return super().generate(prompt, temperature, max_new_tokens)

    t = tool104(tmp_path, Bad(act=lambda lines: pick("adopt none")(lines)))
    assert t.choose() is None and t.consequences[0]["decision"] == "unreadable, choice kept"


@pytest.mark.parametrize("raw,want", [("NONE", []), ("none.", []), ("3", [3]), ("1, 4, 2", [1, 2, 4]), ("1 and 2", [1, 2]),
                                      ("`2,3`", [2, 3]), ("0", None), ("9", None), ("remove 2", None), ("", None),
                                      ("1-3", None)])
def test_the_review_reply_is_a_list_of_numbers_or_none(raw, want):
    assert dt.parse_numbers(raw, 5) == want


def test_the_review_removes_only_what_the_core_names_and_shows_no_organ_answer(tmp_path):
    core = Core105(data=script("write more should-refuse", "read through your"), amounts={"write more": "20"},
                   review="2", act=lambda lines: pick("adopt none")(lines))
    t = tool104(tmp_path, core)
    t.choose()
    r = t.report["reviews"][0]
    assert r["read"] == 24 and r["named"] == 2 and len(r["removed"]) == 2 and len(t.refuse_queries) == 22
    assert not set(r["removed"]) & set(t.refuse_queries)
    assert [x["query"] for x in t.organs[0]["cs"]["refuse"]] == t.refuse_queries
    assert len(t.organs[0]["verdicts"][1]) == len(__import__("organism.loop.core_owned").loop.core_owned._cases(t.organs[0]["cs"]))
    asked = [p for p in core.prompts if "reviewing the should-refuse" in p]
    assert asked and all("answer \"" not in p and "NO LOW" not in p for p in asked)


def test_the_review_keeps_a_minimum_and_an_unreadable_batch_removes_nothing(tmp_path):
    core = Core105(data=script("write more should-refuse", "read through your"), amounts={"write more": "10"},
                   review=lambda p: ",".join(str(i) for i in range(1, len(re.findall(r"^\d+\. ", p, re.M)) + 1)),
                   act=lambda lines: pick("adopt none")(lines))
    t = tool104(tmp_path, core)
    t.choose()
    assert len(t.refuse_queries) == dt.KEEP_WORKING
    core = Core105(data=script("write more should-refuse", "read through your"), amounts={"write more": "10"},
                   review="the first", act=lambda lines: pick("adopt none")(lines))
    t = tool104(tmp_path / "u", core)
    t.choose()
    assert t.report["reviews"][0]["unreadable"] == 1 and len(t.refuse_queries) == 14


# ------------------------------------------------------------------ the gate over what the core reads
def test_the_gate_finds_the_ep104_amount_prompt_defect():
    fields = {"name": "n", "what": "write more should-refuse test requests", "evidence": "Your working test data: 4",
              "low": 1, "high": 9}
    old = ('You decide how the answers of the organ "{name}" are checked before they reach the user. ' + prompts._D104_ALL
           + " You chose to: {what}\n{evidence}\n")
    bad = gate.problems(old.format(**fields) + f"\n{REASON_REQUEST}\n")
    assert any("how many" in b for b in bad)
    assert gate.problems(prompts.DATA104_AMOUNT_TEMPLATE.format(**fields) + f"\n{REASON_REQUEST}\n") == []


def test_the_gate_rejects_an_unknown_prompt_and_an_unfilled_field():
    assert "no known kind" in gate.problems("Tell me something")[0]
    text = prompts.DATA104_AMOUNT_TEMPLATE.replace("{low}", "1").replace("{high}", "9") + f"\n{REASON_REQUEST}\n"
    assert any("unfilled field" in p for p in gate.problems(text))


def test_every_prompt_of_a_whole_check_stage_passes_the_gate(tmp_path):
    core = Core105(data=script("use more of the requests you labelled", "write more should-refuse", "read through your",
                               "ask the user", "set aside"),
                   amounts={"use more": "20", "write more": "10", "ask the user": "5", "set aside": "2"}, review="1",
                   consequence=("open the same", "go back", "keep this"),
                   act=lambda lines: pick("floor table of organ 1, check 1")(lines), row="1",
                   look=lambda lines: pick("adopt this setting")(lines))
    t = tool104(tmp_path, core)
    t.decider.reasoned = True
    t.choose()
    got = gate.check(core.prompts)
    assert got["problems"] == []
    for kind in ("data_menu", "data_amount", "review_refusals", "answer_check", "setting_row", "consequence", "look"):
        assert got["kinds"][kind]["reasoning_calls"] >= 1, kind


def test_unreadable_is_still_a_no_decision_for_the_check_menu(tmp_path):
    t = tool104(tmp_path, Core105(act=lambda lines: "?"))
    with pytest.raises(NoDecision):
        t.choose()
