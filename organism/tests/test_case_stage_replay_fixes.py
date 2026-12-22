"""Fixes found by the Ep116 development replay (the real 7B wrote several CASE numbers on one line, again and again, and the
reads that failed used up the stage's typed asks)."""
import pytest

from organism.loop import case_stage as stage
from organism.tests.test_core_guide import ALLOWED, EXACT, ScriptedUser, StageCore, new_stage


@pytest.mark.parametrize("raw,want", [
    ("CASE 1 CASE 3 CASE 4", [1, 3, 4]), ("CASE 2, 3, 4", [2, 3, 4]), ("CASES 1 2", [1, 2]), ("CASE 1 and 2", [1, 2]),
    ("case 4, case 2.", [4, 2]), ("CASE 2 CASE 2 CASE 3", [2, 3])])
def test_several_cases_on_one_line_are_read_as_one_ask_for_each(raw, want):
    value, how = stage.read_ask(raw, ALLOWED)
    assert value == ("CASE", want), how


@pytest.mark.parametrize("raw,why", [
    ("CASE 3 CASE 9", "from 1 to 4"), ("INPUTS 5 WRITE 5", "holds 2 asks"), ("CASE 3 INPUTS 5", "holds 2 asks"),
    ("INPUTS 5 ANSWER 3", "'INPUTS 5 ANSWER 3' holds 2 asks")])
def test_other_lines_with_several_asks_are_returned_quoting_the_line(raw, why):
    value, how = stage.read_ask(raw, ALLOWED)
    assert value is None and why in how


def test_the_stage_asks_for_each_named_case_and_counts_one_typed_ask():
    user = ScriptedUser()
    core = StageCore(EXACT, ["CASE 1 CASE 2 CASE 3", "READY"])
    res = new_stage(user, core).run(core)
    assert [x for x in user.log if x[0] == "example_for"] and res.cases.items_asked == 3
    assert sum(h.startswith("the user gave an example of case") for h in res.history) == 3
    assert any("several cases named on one line" in h for h in res.history)


def test_asks_that_could_not_be_read_do_not_use_up_the_typed_asks():
    user = ScriptedUser()
    core = StageCore(EXACT, ["maybe INPUTS"] * 12 + ["INPUTS 5", "READY"])
    stg = new_stage(user, core, attempts=1)
    res = stg.run(core)
    assert stg.unread == stage.MAX_UNREAD and stg.asks == 0 and res.cases.items_asked == 0
    assert any("too many of your asks could not be read" in h for h in res.history)
    core = StageCore(EXACT, ["maybe INPUTS"] * 3 + ["INPUTS 5", "READY"])
    stg = new_stage(ScriptedUser(), core, attempts=1)
    res = stg.run(core)
    assert stg.unread == 3 and stg.asks == 2 and res.cases.items_asked == 5


def test_the_reason_for_an_unread_ask_is_told_to_the_core_in_the_history():
    core = StageCore(EXACT, ["INPUTS 5 WRITE 5", "READY"])
    res = new_stage(ScriptedUser(), core, attempts=1).run(core)
    assert any("holds 2 asks" in h for h in res.history)


def test_a_case_the_user_could_not_give_is_shown_as_such_and_not_offered_again():
    user = ScriptedUser(cannot=["billing question"])
    core = StageCore(EXACT, ["CASE 1", "READY"])
    res = new_stage(user, core).run(core)
    last = [p for p in core.prompts if "which ask do you make next" in p and "the user could not give one" in p]
    assert last and "(the user could not give one for case(s) 1)" in last[-1]
    assert "cases with no example: 2, 3" in last[-1].split("The asks you may make now")[1]
    assert [c.number for c in res.cases.open_cells()] == [2, 3]


def test_kept_back_inputs_are_not_counted_as_unused():
    # replay run 2: 30 kept-back inputs were still shown as unused, so "label 28 more" was offered and added nothing
    from organism.loop.core_decided import SkillRun
    from organism.loop.input_supply import InputSupply

    supply = InputSupply([f"q{i}" for i in range(10)])
    supply.consumed.update({"q0", "q1"})
    supply.reserved.update({"q2", "q3", "q4"})
    run = SkillRun([], supply, 5, deadline=100.0, now=lambda: 0.0)
    assert (run.total_inputs, run.inputs_left) == (7, 5)


def test_a_sorting_that_names_a_case_by_its_text_is_read():
    # replay run 3: the core answered "1: not missed", the text of case 2, instead of its number
    from organism.loop import cases as cs

    names = {"missed": 1, "not missed": 2}
    value, _how = cs.parse_sorting("1: not missed\n2: Missed\n3: something else", ["a", "b", "c"], 2, names)
    assert value == {"a": [2], "b": [1]}
    assert cs.parse_sorting("1: not missed", ["a"], 2)[0] is None


def test_the_simulated_user_does_not_answer_a_negated_case_with_the_negated_answer():
    # replay run 3: asked for an example of "not missed", the stand-in gave a "missed" request
    from organism.eval import ep116_dev_tasks as dev
    from organism.eval.simulated_user import SimulatedUser
    import scripts.lifecycle_ep100_journey_run as m100

    task = dev.TASKS["lateness_flag"]
    d = m100.blocks(365, task)
    user = SimulatedUser(task, d, set(), tag="t")
    assert user.example_for("Output Label", "not missed")[1] in ("ok", "late")
    assert user.example_for("Output Label", "missed")[1] == "missed"


def test_worked_examples_are_not_counted_as_unused():
    # replay runs 3 and 4: inputs that were worked examples showed as unused, so "label 8 more" added nothing again and again
    from organism.core.frozen_core import Example
    from organism.loop.core_decided import SkillRun
    from organism.loop.input_supply import InputSupply

    supply = InputSupply([f"q{i}" for i in range(6)])
    run = SkillRun([Example("q0", "a")], supply, 5, deadline=100.0, now=lambda: 0.0)
    assert (run.total_inputs, run.inputs_left) == (5, 5)
    supply.begin(fresh=False)
    assert supply._take(10, {"q0", "q1"}) == ["q2", "q3", "q4", "q5"]      # q1: an example the user gave on a return
    assert (run.total_inputs, run.inputs_left) == (4, 0)
