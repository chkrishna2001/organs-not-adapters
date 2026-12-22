import pytest

from organism.loop import experiment_loop as ex
from organism.loop.decide import Decider
from organism.loop.guide import GUIDE_PATH, TrainingGuide, consult, with_guide


class Core:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, temperature=0.0, max_new_tokens=0):
        self.prompts.append(prompt)
        return self.replies.pop(0)

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=0):
        return [self.generate(p) for p in prompts]


def test_guide_sections_and_size():
    g = TrainingGuide()
    assert sorted(g.sections) == list(range(1, 10))
    assert all(body for _t, body in g.sections.values())
    # three sections are the most one decision can take; they must stay a small part of a 16,384-token context
    longest = sorted((len(g.block([n])) for n in g.sections), reverse=True)[:3]
    assert sum(longest) < 8000


def test_guide_names_no_task():
    from organism.eval import dev_trial_tasks, ep105_tasks, ep106_tasks

    text = GUIDE_PATH.read_text(encoding="utf-8").lower()
    for module in (dev_trial_tasks, ep105_tasks, ep106_tasks):
        for name in module.TASKS:
            assert name not in text and name.replace("_", " ") not in text


@pytest.mark.parametrize("raw,numbers", [
    ("NONE", []), ("none.", []), ("2", [2]), ("2, 3", [2, 3]), ("Sections 2 and 6", [2, 6]),
    ("2: Every trial scores zero, or near zero", [2]), ("8\n", [8]), ("1,2,3,4", [1, 2, 3]),
])
def test_guide_reply_read(raw, numbers):
    assert TrainingGuide().read_reply(raw)[0] == numbers


@pytest.mark.parametrize("raw", ["", "I would read section 2 because", "12", "MORE 500", "2: something else", "all"])
def test_guide_reply_unclear_adds_nothing(raw):
    g = TrainingGuide()
    assert g.read_reply(raw)[0] is None
    assert g.record(raw, None, "k", 1) == ""


def test_consult_off_without_guide():
    core = Core([])
    assert consult(None, core, "x") == ""
    assert with_guide(None, core, "x") == "x"
    assert core.prompts == []


def test_consult_adds_only_the_sections_named():
    g = TrainingGuide()
    core = Core(["7"])
    text = consult(g, core, "BASE", kind="loop_action")
    assert core.prompts[0].startswith("BASE") and "7: Size" in core.prompts[0]
    assert g.sections[7][1] in text and g.sections[2][1] not in text
    assert g.consults[0]["sections"] == [7]


def test_decider_with_guide_puts_sections_into_the_reasoned_decision():
    g = TrainingGuide()
    core = Core(["6", "reasoning", "A"])
    template = "Pick.{options} Output EXACTLY one letter and nothing else.\nOutput (one letter):\n"
    choice = Decider(reasoned=True, guide=g).menu(core, "k", template, [("x", "do x"), ("y", "do y")], None, 1, {})
    assert choice == "x"
    assert g.sections[6][1] in core.prompts[1] and g.sections[6][1] in core.prompts[2]


@pytest.mark.parametrize("raw,command", [
    ("TRY", "TRY"), ("TRY.", "TRY"), ("`TRY`", "TRY"), ("TRY 23", "TRY"), ("TRY 4 180", "TRY"), ("TRY 22,23,24", "TRY"),
    ("TRY recipe 5", "TRY"), ("TRY: layers=6 width=512 heads=8 recur=1", "TRY"),
    ("TRY\nRecipe: layers=4 width=256 heads=4 recur=1", "TRY"), ("TRY\nlayers=6 width=256 heads=4 recur=1", "TRY"),
    ("TRY = try recipes now (this line is only the word)", "TRY"), ("STOP = this skill is not learned", "STOP"),
    ("MORE 500", "MORE 500"), ("MORE: 500", "MORE 500"), ("MORE <500>", "MORE 500"), ("MORE 500 inputs", "MORE 500"),
    ("TRAIN 3", "TRAIN 3"), ("TRAIN recipe 3", "TRAIN 3"), ("CHECK labels", "CHECK"),
])
def test_clear_replies(raw, command):
    got, why = ex.parse_command(raw, {"TRY", "MORE", "CHECK", "TRAIN", "STOP"}, 1000, {3})
    assert got == command, why


@pytest.mark.parametrize("raw", [
    "MORE", "TRAIN", "TRAIN 23", "TRAIN 3 4", "TRY or MORE 500", "TRY then TRAIN 3", "TRY\nMORE 500", "MORE 500 or TRY",
    "STOP trying and MORE 100", "STOP 3", "I will TRY", "TRY new recipes with a higher learning rate", "",
    "TRAIN 3: layers=4 width=64", "MORE 2000 and then TRAIN 3",
])
def test_unclear_replies_are_refused(raw):
    got, why = ex.parse_command(raw, {"TRY", "MORE", "CHECK", "TRAIN", "STOP"}, 1000, {3})
    assert got is None and why


def test_form_says_how_a_reply_was_read():
    assert ex.read_form("TRY")[1] == "exact"
    assert ex.read_form("TRY 23") == ("TRY", "TRY with numbers after it; the numbers were not used")
