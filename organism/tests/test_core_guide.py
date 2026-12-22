"""The core guide and its tools (no model, no GPU): the guide at the decisions, the facts, the case list and its closing rule,
the evidence tools, the typed asks and the case stage with a scripted core and a scripted user, the suspect finder and the
seed part of a recipe. Replies in the tests are written in the styles the 7B has been seen to use (fenced blocks, markdown
bold, bullets and numbers, a sentence of introduction, table rows, the menu line copied)."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep103_analyze as an103  # noqa: E402

_W = (an103.W_PASS, an103.W_FAIL)       # importing test_experiment_loop below loads Ep104's analyzer, which changes these
import organism.loop.case_stage as stage  # noqa: E402
import organism.loop.case_tools as ct  # noqa: E402
import organism.loop.cases as cs  # noqa: E402
import organism.loop.core_decided as cd  # noqa: E402
import organism.loop.experiment_loop as ex  # noqa: E402
import organism.loop.recipe_tool as rt  # noqa: E402
from organism.loop import facts, knowledge  # noqa: E402
from organism.loop.decide import REASON_REQUEST, Decider  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.tests.test_experiment_loop import LoopCore, PROPOSAL, run_loop  # noqa: E402

an103.W_PASS, an103.W_FAIL = _W         # other test modules collected in the same run read Ep103's own thresholds
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def guided():
    knowledge.activate_guide(True)
    yield
    knowledge.activate_guide(False)


# ------------------------------------------------------------------ the guide at the decisions
def test_the_package_guide_is_the_research_guide():
    assert (ROOT / "organism" / "guide" / "core_guide.md").read_bytes() == (ROOT / "docs" / "research" / "core-guide.md").read_bytes()


def test_the_guide_has_seven_sections_and_every_step_once():
    sections = knowledge.guide_sections()
    assert sorted(sections) == [1, 2, 3, 4, 5, 6, 7]
    text = "\n".join(body for _t, body in sections.values())
    steps = [int(m) for m in re.findall(r"^(\d+)\. ", text, re.MULTILINE)]
    assert steps == list(range(1, 23))


def test_the_guide_holds_no_measured_numbers_and_no_history():
    text = "\n".join(body for _t, body in knowledge.guide_sections().values()).lower()
    for bad in ("ep1", "episode", "%", " of 20", "capacity", "we found", "earlier run"):
        assert bad not in text, bad


def test_guide_and_facts_are_off_unless_a_run_turns_them_on():
    assert knowledge.block("loop_action") == "" and facts.block("data_amount") == ""


def test_the_guide_reaches_every_decision_it_is_mapped_to(guided):
    for kind, numbers in knowledge.GUIDE_BY_KIND.items():
        text = knowledge.block(kind)
        assert text.startswith("\nFrom the guide"), kind
        for n in numbers:
            assert knowledge.guide_sections()[n][0] in text
    assert knowledge.block("organ_size") == ""      # a kind that is not mapped shows nothing
    assert "General knowledge about" not in knowledge.block("data_amount")   # replaces the two older blocks


def test_facts_carry_a_source_and_limits_and_say_what_was_measured(guided):
    block = knowledge.block("data_amount")
    assert "0 of 20" in block and "9 of 9" in block and "source: capacity_diagnostic_2026-12-15.md" in block
    assert "limits:" in block
    for f in facts.FACTS:
        assert f.source and f.limits and f.kinds
        low = f.text.lower()
        assert not re.search(r"\b(you should|you must|choose|pick|always|never use)\b", low), f.id


def test_the_guide_and_facts_sit_inside_a_decision_before_its_answer_form(guided):
    text = knowledge.put("Pick.\n\nEvidence:\nE\n\nOutput (one whole number):\n", "data_amount")
    assert text.index("From the guide") < text.index("Output (one whole number)") and text.endswith(":\n")
    sent: list = []

    class Core:
        def generate_many(self, ps, temperature=0.0, max_new_tokens=4):
            sent.extend(ps)
            return ["A"] * len(ps)

    d = Decider()
    d.menu(Core(), "label_review", "pick:\n{options}\n", [("x", "do x")], None, 1, {})
    assert "Label by reading" in sent[-1] and "equals every one of n kept-back answers" in sent[-1]


# ------------------------------------------------------------------ statistics
def test_the_lower_bound_is_exact_and_matches_the_rule_of_three():
    assert ct.lower_bound(10, 10) == pytest.approx(0.05 ** 0.1, abs=1e-9)
    assert abs(ct.lower_bound(30, 30) - (1 - 3 / 30)) < 0.02
    assert ct.lower_bound(0, 10) == 0.0 and ct.lower_bound(0, 0) == 0.0
    # a miss lowers it; more answers raise it
    assert ct.lower_bound(9, 10) < ct.lower_bound(10, 10) and ct.lower_bound(90, 100) > ct.lower_bound(9, 10)
    # a known value: 8 of 10 at 95% one-sided (Clopper-Pearson) is about 0.493
    assert ct.lower_bound(8, 10) == pytest.approx(0.4931, abs=2e-3)


def test_gate_scale_line_says_how_many_are_short():
    line = ct.gate_scale_line({"worked examples": 6, "kept-back answers": 30}, {"worked examples": 5, "kept-back answers": 30,
                                                                                 "requests to refuse": 30})
    assert "0 supplied" in line and "30 short" in line and "worked examples: 6 supplied, 5 used" in line


# ------------------------------------------------------------------ reading a checklist in the styles the 7B writes
EXACT = """CATEGORY Output labels
CELL billing question
CELL cancel request
CATEGORY Refusals
CELL not a support message
RULE a message about money is billing
QUESTION is a refund request billing or cancel?"""

MARKDOWN = """Sure! Here is the case checklist for this task:

**CATEGORY**: Output labels
- **CELL**: billing question
- **CELL**: cancel request

**CATEGORY**: Refusals
1. CELL: not a support message
- RULE: a message about money is billing
- QUESTION: is a refund request billing or cancel?
"""

FENCED_TABLE = """```
CATEGORY | Output labels |
CELL | billing question |
CELL | cancel request |
CATEGORY | Refusals |
CELL | not a support message |
RULE | a message about money is billing |
QUESTION | is a refund request billing or cancel? |
```"""

HEADINGS = """### Output labels
- billing question
- cancel request

### Refusals:
- not a support message
"""


@pytest.mark.parametrize("raw", [EXACT, MARKDOWN, FENCED_TABLE])
def test_a_checklist_is_read_in_every_style_with_the_same_cells(raw):
    cl, how = cs.parse_checklist(raw)
    assert cl is not None, how
    assert [c.text for c in cl.cells] == ["billing question", "cancel request", "not a support message"]
    assert [c.category for c in cl.cells] == ["Output labels", "Output labels", "Refusals"]
    assert cl.rules == ["a message about money is billing"] and [q.text for q in cl.questions] == [
        "is a refund request billing or cancel?"]
    assert cl.cells[2].is_refusal and not cl.cells[0].is_refusal


def test_a_heading_with_bullets_is_read_as_cells_and_a_reply_with_no_case_is_returned():
    cl, how = cs.parse_checklist(HEADINGS)
    assert [c.text for c in cl.cells] == ["billing question", "cancel request", "not a support message"]
    assert [c.category for c in cl.cells][-1] == "Refusals"
    value, why = cs.parse_checklist("I would need to know more about the task before listing cases.")
    assert value is None and "no case was found" in why


def test_sorting_real_inputs_into_cases_is_read_in_every_style():
    inputs = ["pay my bill", "stop my plan", "what is the weather"]
    for raw in ("1: 1\n2: 2\n3: NONE", "```\n1 -> case 1\n2 -> case 2\n3 -> none\n```", "- Input 1: 1.\n- Input 2: 2\n- Input 3: no case",
                "1 = 1, 2\n2 = 2\n3 = NONE"):
        out, how = cs.parse_sorting(raw, inputs, 3)
        assert out is not None, (raw, how)
        assert out["what is the weather"] == [] and 1 in out["pay my bill"]
    out, how = cs.parse_sorting("1: 1\n2: 9", inputs, 3)
    assert "input 2 left unsorted" in how and "pay my bill" in out and "stop my plan" not in out
    assert cs.parse_sorting("I put the first in the billing case.", inputs, 3)[0] is None


def test_the_closing_rule_is_printed_as_facts_and_never_decided():
    cl, _ = cs.parse_checklist(EXACT)
    lines = cl.closing_lines()
    assert lines[0].startswith("1.") and "no, no example for case(s) 1, 2, 3" in lines[0] and "open questions: 1" in lines[0]
    assert "no real inputs sorted yet" in lines[1] and "no kept-back answers sorted" in lines[2]
    assert "no, no example for refusal case(s) 3" in lines[3]
    for n, q, a in ((1, "pay", "billing"), (2, "stop", "cancel"), (3, "hello", "REFUSE")):
        cl.give_example(n, q, a)
    cl.questions[0].answer = "billing"
    cl.real_inputs = ["a", "b", "c", "d"]
    cl.sort_inputs({"a": [1], "b": [1], "c": [2], "d": []})
    lines = cl.closing_lines({1: (2, 2), 2: (0, 1)})
    assert lines[0].endswith("open questions: none") and "yes" in lines[0]
    assert "cases hit exactly once: 1" in " ".join(cl.singleton_lines()) and "25%" in cl.singleton_lines()[1]
    assert "no, a miss in case(s) 2" in lines[2] and "yes" in lines[3]
    cl.mark_na(1)       # a case with an example cannot be marked not applicable
    assert cl.cell(1).state == "example"


# ------------------------------------------------------------------ the evidence tools
def test_kept_back_table_scores_every_method_in_all_and_per_case():
    answers = {f"q{i}": "x" for i in range(10)}
    methods = {"program": {f"q{i}": "x" if i < 7 else "y" for i in range(10)}, "reading": {f"q{i}": "x" for i in range(10)}}
    case_of = {f"q{i}": [1] if i < 5 else [2] for i in range(10)}
    lines, per = ct.kept_back_table(methods, answers, case_of)
    assert "'program': equals the user's answer for 7 of 10" in lines[0] and "case 1: 5 of 5, case 2: 2 of 5" in lines[0]
    assert "'reading': equals the user's answer for 10 of 10" in lines[1] and "at least 74%" in lines[1]
    assert per["program"] == {1: (5, 5), 2: (2, 5)}
    assert "What this lets you conclude" in lines[-1]


def test_pool_report_splits_by_source_and_shows_one_label_dominating():
    pool = [(f"in{i}", "unknown" if i < 90 else "billing", "invented") for i in range(100)] + [("in0", "x", "user")]
    lines = ct.pool_report(pool, {"in1": [1], "in2": [1, 2]}, 2)
    assert "101 examples" in lines[0] and "invented 100, user 1" in lines[0] and "exact duplicates of an input: 1" in lines[0]
    assert "'unknown' 90 (89%)" in lines[2]
    assert "2 of 101 inputs are sorted" in lines[3] and "1: 2, 2: 1" in lines[3]


def test_distinguishing_inputs_and_suspects_change_nothing():
    methods = {"program": {"a": "1", "b": "2", "c": "3"}, "reading": {"a": "1", "b": "9", "c": "3"}}
    lines, found = ct.disagreements(methods, ["a", "b", "c", "d"])
    assert found == ["b"] and "1 of 4" in lines[0] and "program: '2'" in lines[1] and "reading: '9'" in lines[1]
    labels = {"a": "1", "b": "2", "c": "3"}
    folds = [{"a": "1", "b": "9"}, {"b": "9", "c": "7"}, {"b": "9", "c": "3"}]
    out = ct.suspects(folds, labels)
    assert "2 of 3 inputs predicted (1 in every training that predicted them)" in out[0]
    assert "'b'" in out[1] and "3 of 3" in out[1] and "'c'" in out[2] and "1 of 2" in out[2]
    assert labels == {"a": "1", "b": "2", "c": "3"}


def test_the_probe_table_shows_differences_only_and_ranks_nothing():
    base = rt.Recipe(2, 32, 2, 1, 1e-3, 100, 64, 0.01)
    trials = [{"number": i + 1, "recipe": r, "fits": True, "right": right, "n_scored": 20} for i, (r, right) in enumerate(
        [(base, 3), (rt.Recipe(2, 32, 2, 1, 3e-4, 100, 64, 0.01), 15), (rt.Recipe(2, 32, 2, 1, 1e-3, 100, 64, 0.01, 7), 1)])]
    lines = ct.probe_table(trials)
    assert "lr=0.0003" in lines[2] and "3 of 20" in lines[1] and "seed=7" in lines[3] and "15 of 20" in lines[2]
    assert ct.probe_table(trials[:1]) == []


def test_the_dossier_quotes_what_was_tried():
    text = ct.dossier(["labelling 'reading': 3 of 10"], ["recipe 1: 1 of 20"], [])
    assert "Score against data volume: nothing yet" in text and "labelling 'reading': 3 of 10" in text


# ------------------------------------------------------------------ the seed part of a recipe
def test_a_recipe_may_end_with_a_seed_and_the_text_stays_the_same_without_one():
    line = "RECIPE layers=2 width=32 heads=2 recur=1 lr=0.001 epochs=100 batch=64 wd=0.01"
    r, why = rt.parse_recipe(line)
    assert r.seed == 0 and "seed" not in r.text() and "seed" not in r.settings()
    r2, why = rt.parse_recipe(line + " seed=7")
    assert r2.seed == 7 and r2.text().endswith("seed=7") and r2.settings()["seed"] == 7
    assert rt.parse_recipe(line + " seed=1.5")[0] is None or rt.parse_recipe(line + " seed=1.5")[0].seed == 1
    assert "unknown part" in rt.parse_recipe(line + " dropout=0.1")[1]


# ------------------------------------------------------------------ the typed asks
ALLOWED = {"CASE": (1, 4), "QUESTION": (1, 2), "INPUTS": (1, 40), "ANSWER": (1, 10), "REFUSE-EXAMPLES": (1, 40), "READY": (0, 0),
           "STOP": (0, 0)}


@pytest.mark.parametrize("raw,want", [
    ("CASE 3", ("CASE", 3)), ("case #3.", ("CASE", 3)), ("**INPUTS 20**", ("INPUTS", 20)), ("`ANSWER 10`", ("ANSWER", 10)),
    ("INPUTS: 12 real inputs", ("INPUTS", 12)), ("REFUSE-EXAMPLES 5", ("REFUSE-EXAMPLES", 5)),
    ("refuse examples 5", ("REFUSE-EXAMPLES", 5)), ("REFUSE_EXAMPLES: 5", ("REFUSE-EXAMPLES", 5)), ("READY", ("READY", None)),
    ("STOP.", ("STOP", None)), ("CASE <2>", ("CASE", 2)),
    ("CASE <case number> = ask the user for one example (an input and the exact output they want) of that case; cases with no example: 1, 2",
     None)])
def test_an_ask_is_read_in_the_forms_the_core_writes(raw, want):
    value, how = stage.read_ask(raw, ALLOWED)
    if want is None:        # the menu line copied whole without its number is not a number: returned to the core
        assert value is None and "needs a number" in how or "not one of the asks" in how
    else:
        assert value == want, how


@pytest.mark.parametrize("raw,why", [
    ("CASE 9", "from 1 to 4"), ("CASE", "needs a number"), ("READY 3", "has no number"), ("CONTRAST", "not one of the asks offered now"),
    ("I think I should ask for INPUTS 10", "not one of the asks"), ("INPUTS 10\nbecause real inputs show new cases", "not one line"),
    ("ANSWER 99", "from 1 to 10"), ("", "not one line")])
def test_an_unclear_ask_is_returned_with_its_reason_and_nothing_is_guessed(raw, why):
    value, how = stage.read_ask(raw, ALLOWED)
    assert value is None and why in how


# ------------------------------------------------------------------ the case stage with a scripted core and user
class ScriptedUser:
    """A user who has a fixed set of things: an example per case, real inputs, answers, refusal requests."""

    def __init__(self, na=(), cannot=()):
        self.log: list = []
        self.na, self.cannot = set(na), set(cannot)
        self.pool = [f"msg{i}" for i in range(60)]

    def example_for(self, category, case_text):
        self.log.append(("example_for", case_text))
        if case_text in self.na:
            return "NA"
        if case_text in self.cannot:
            return None
        return (f"example of {case_text}", f"ans {case_text}")

    def real_inputs(self, n):
        self.log.append(("real_inputs", n))
        out, self.pool = self.pool[:n], self.pool[n:]
        return out

    def answers(self, inputs):
        self.log.append(("answers", list(inputs)))
        return [f"A:{q}" for q in inputs]

    def refusal_examples(self, n):
        self.log.append(("refusal_examples", n))
        return [f"refuse{i}" for i in range(n)]

    def answer_question(self, text):
        self.log.append(("question", text))
        return "billing"

    def can_answer(self, query):
        return True


class StageCore:
    """Replies in order: the draft, the placement of the user's first examples, then one ask at a time. Each reply is for
    the prompt that names it; reasoning calls get a sentence."""

    def __init__(self, draft, asks, sortings=("1: 1\n2: 2",), place="1: 1"):
        self.draft, self.asks, self.sortings, self.place = draft, list(asks), list(sortings), place
        self.prompts: list = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if REASON_REQUEST in prompt:
            return "I think so."
        if "Write the checklist of this task's cases" in prompt:
            return self.draft
        if "For each input write the numbers of the cases" in prompt:
            if "Real inputs the user gave" in prompt and "example of" not in prompt:
                n = len(re.findall(r"^\d+: msg", prompt, re.MULTILINE))
                return "\n".join(f"{i}: {1 + i % 2}" for i in range(1, n + 1)) if n else self.place
            return self.place
        if "which ask do you make next" in prompt:
            return self.asks.pop(0)
        return "?"


def new_stage(user, core, **kw):
    return stage.CaseStage(user, "sort support messages into billing or cancel and refuse everything else", **kw)


def test_the_stage_asks_one_example_per_case_and_records_what_the_user_gave():
    user = ScriptedUser(na=["cancel request"])
    core = StageCore(EXACT, ["CASE 1", "CASE 2", "CASE 3", "QUESTION 1", "READY"])
    res = new_stage(user, core).run(core)
    assert res.declined is None
    assert [e.query for e in res.seeds] == ["example of billing question"]      # a refusal has no output to train on
    assert res.refusal_inputs == ["example of not a support message"]
    assert res.cases.cell(2).state == "na" and res.cases.cell(1).state == "example"
    assert res.cases.questions[0].answer == "billing" and res.cases.items_asked == 4
    assert not res.cases.open_cells() and not res.cases.open_questions()
    status = [p for p in core.prompts if "which ask do you make next" in p and REASON_REQUEST not in p][-1]
    assert "1 example from the user" in status and "not applicable (the user)" in status
    assert "The closing rule, as it stands" in status and "READY = you have what you need" in status


def test_real_inputs_are_sorted_by_the_core_and_kept_back_answers_never_reach_the_labelling():
    user = ScriptedUser()
    core = StageCore(EXACT, ["INPUTS 20", "ANSWER 5", "REFUSE-EXAMPLES 3", "READY"])
    res = new_stage(user, core).run(core)
    answered = set(res.holdout)
    assert len(res.holdout) == 5 and not answered & set(res.inputs) and len(res.inputs) == 15
    assert len(res.cases.case_of) == 20 and res.refusal_inputs == ["refuse0", "refuse1", "refuse2"]
    assert all(e.query not in answered for e in res.seeds) and not any("refuse" in e.query for e in res.seeds)
    assert res.cases.items_asked == 28
    assert [x[0] for x in user.log].count("answers") == 1


def test_the_users_first_examples_are_placed_in_cases_by_the_core_and_not_asked_for_again():
    user = ScriptedUser()
    core = StageCore(EXACT, ["CASE 1", "CASE 2", "READY"], place="1: 1")
    res = new_stage(user, core, first_examples=[("pay my bill", "billing")]).run(core)
    assert res.cases.cell(1).examples == [("pay my bill", "billing")]
    assert ("example_for", "billing question") not in user.log     # the menu offered it as open? it is not open
    assert {e.query for e in res.seeds} == {"pay my bill", "example of cancel request"}
    assert any("the user's 1 examples given with the task: placed in 1 case" in h for h in res.history)


def test_a_task_the_core_refuses_stops_the_stage_with_its_reason():
    core = StageCore("REFUSE the answer depends on facts about the customer that the message does not contain", [])
    res = new_stage(ScriptedUser(), core).run(core)
    assert res.declined and "facts about the customer" in res.declined and res.seeds == []
    core = StageCore(EXACT, ["STOP"])
    assert "cannot be learned" in new_stage(ScriptedUser(), core).run(core).declined


def test_an_unreadable_checklist_or_ask_never_becomes_a_guess():
    core = StageCore("I am not sure what you mean by the task.", [])
    res = new_stage(ScriptedUser(), core, attempts=2).run(core)
    assert res.declined and "could not be read" in res.declined
    user = ScriptedUser()
    core = StageCore(EXACT, ["maybe INPUTS", "CASE 9", "I want to ask the user for examples", "READY"])
    res = new_stage(user, core, attempts=1).run(core)
    assert user.log == [] and sum("could not be read" in h for h in res.history) == 3 and res.cases.items_asked == 0


def test_the_menu_copied_back_is_read_and_told_to_the_core():
    core = StageCore(EXACT, ["READY = you have what you need; go on to making the training examples"])
    res = new_stage(ScriptedUser(), core).run(core)
    assert any("read as READY (the menu line copied" in h for h in res.history)


def test_the_caps_on_items_and_asks_are_resource_limits_the_core_is_shown():
    user = ScriptedUser()
    core = StageCore(EXACT, ["INPUTS 30", "INPUTS 30", "INPUTS 5", "READY"])      # the second is past the cap: returned, not clipped
    res = new_stage(user, core, max_items=35).run(core)
    assert any("must be from 1 to 5" in r["why"] for rec in res.records for r in rec["rejected"])
    assert res.cases.items_asked == 35 and len(res.cases.real_inputs) == 35
    assert any("of at most 35" in p for p in core.prompts)
    core = StageCore(EXACT, ["CASE 1", "CASE 2", "CASE 3"])
    res = new_stage(ScriptedUser(), core, max_asks=3).run(core)
    assert "the asks you were allowed are used up" in res.history


def test_contrast_is_offered_only_when_there_are_two_labellings_to_compare():
    core = StageCore(EXACT, ["READY"])
    new_stage(ScriptedUser(), core).run(core)
    assert not any("CONTRAST" in p for p in core.prompts)
    user = ScriptedUser()
    core = StageCore(EXACT, ["CONTRAST", "READY"])
    res = new_stage(user, core, contrast_fn=lambda: ["msg3", "msg4"]).run(core)
    assert res.holdout == {"msg3": "A:msg3"} and res.cases.items_asked == 1


def test_the_stage_makes_no_example_of_its_own():
    user = ScriptedUser(cannot=["billing question"])
    core = StageCore(EXACT, ["CASE 1", "READY"])
    res = new_stage(user, core).run(core)
    assert res.seeds == [] and res.cases.cell(1).state == "none"
    assert any("could not give an example of case 1" in h for h in res.history)


def test_the_guide_is_inside_the_stage_prompts_when_it_is_on(guided):
    core = StageCore(EXACT, ["READY"])
    new_stage(ScriptedUser(), core).run(core)
    draft = [p for p in core.prompts if "Write the checklist of this task's cases" in p][0]
    ask = [p for p in core.prompts if "which ask do you make next" in p][0]
    assert "Ask for the cases first" in draft and "Too hard? Say so" in draft and "Keep asking until the case list is closed" in ask
    assert "Label by reading" not in draft


# ------------------------------------------------------------------ the suspect finder and the loop's guide facts
def test_suspects_is_a_command_for_a_tried_recipe_only():
    allowed = {"TRY", "SUSPECTS", "TRAIN", "STOP"}
    assert ex.parse_command("SUSPECTS 2", allowed, 10, {1, 2}) == ("SUSPECTS 2", None)
    assert ex.parse_command("suspects recipe #1.", allowed, 10, {1, 2}) == ("SUSPECTS 1", None)
    assert "was not trained" in ex.parse_command("SUSPECTS 3", allowed, 10, {1, 2})[1]
    assert "not one of the actions" in ex.parse_command("SUSPECTS 1", {"TRY"}, 10, {1})[1]


def test_the_suspect_finder_trains_folds_lists_labels_and_hands_them_to_the_review(tmp_path, monkeypatch, guided):
    monkeypatch.setattr(ex, "MIN_FOLD", 4)
    got: dict = {}
    orig = ex.LoopOps

    def ops(**kw):
        return orig(**{**kw, "set_suspects": lambda lines, queries: got.update(lines=lines, queries=queries)})

    monkeypatch.setattr(ex, "LoopOps", ops)
    core = LoopCore(["TRY", "SUSPECTS 1", "STOP"], [PROPOSAL])
    res, records, tool = run_loop(tmp_path, core, max_rounds=1)
    assert got["queries"] and "labels the trial organs disagree with" in got["lines"][0]
    assert any(h.startswith("suspect finder, recipe 1, 3 trainings") for h in tool.history)
    assert records[0]["suspects"][0]["folds"] == 3
    prompts = core.action_prompts()
    assert "SUSPECTS <recipe number>" in prompts[1] and "SUSPECTS <recipe number>" not in prompts[0]
    assert "From the guide" in prompts[1] and "seed=<whole number>" in prompts[1]


def test_the_probe_table_and_the_proposal_facts_are_in_the_loop_prompts_when_the_guide_is_on(tmp_path, guided):
    core = LoopCore(["TRY", "TRY", "STOP"], [PROPOSAL])
    res, records, tool = run_loop(tmp_path, core, max_rounds=1)
    ps = core.action_prompts()
    assert "tried recipes side by side" in ps[1] and "what differs from recipe 1" in ps[1]
    asked = [p for p in core.prompts if "which recipes do you want to try now" in p and REASON_REQUEST not in p]
    assert asked and "1M parameters was enough" in asked[0]          # the size facts at the proposal
    assert "tried recipes side by side" not in ps[0]


def test_nothing_changes_for_a_run_that_does_not_turn_the_guide_on(tmp_path):
    core = LoopCore(["TRY", "STOP"], [PROPOSAL])
    run_loop(tmp_path, core, max_rounds=1)
    text = "\n".join(core.prompts)
    assert "From the guide" not in text and "seed=<whole number>" not in text and "side by side" not in text


# ------------------------------------------------------------------ the label review: suspects and the bound
def test_the_suspect_list_is_a_review_action_and_its_answers_become_worked_examples(guided):
    from organism.tests.test_ep100_system import review_setup

    core, review, run, pool, relabel, asked = review_setup(["train"], ask="2")
    assert "suspects" not in [a for a, _ in review.menu(pool)]
    offered = [r[0] for r in review._offered()]
    review.set_suspects(["labels the trial organs disagree with: 3"], [offered[3], offered[1], offered[7]])
    text = dict(review.menu(pool))["suspects"]
    assert "3 left on it" in text and "top of the list first" in text
    assert "labels the trial organs disagree with: 3" in review.label_evidence(core, "rule", pool)
    review._ask_suspects(core, run, "ev", None, 1)
    assert asked == [offered[3], offered[1]]                         # the top two, in the list's order
    assert set(review.checked) == {offered[3], offered[1]} and review.checks[0]["from"] == "suspect list"
    assert {e.query for e in review.worked()} >= set(review.checked)  # asked inputs are worked examples afterwards
    assert "1 left on it" in dict(review.menu(pool))["suspects"]
    assert [e.query for e in review.with_checked(pool)][:2] == [offered[3], offered[1]]


def test_the_kept_back_line_carries_its_lower_bound_only_with_the_guide(guided):
    from organism.tests.test_ep115 import holdout_review

    core, review, run, pool, relabel, asked = holdout_review()
    review._ask_holdout(core, run, "ev", None, 1)
    text = "\n".join(review.holdout_check(core, "rule"))
    assert "equals the user's answer for 4 of 4" in text and "at least 47%" in text
    knowledge.activate_guide(False)
    review._hold = None
    assert "at least" not in "\n".join(review.holdout_check(core, "rule"))


# ------------------------------------------------------------------ the core writes inputs; the user side; the run wiring
import random as _random  # noqa: E402

from organism.eval.simulated_user import SimulatedUser  # noqa: E402
from organism.eval.task_spec import Task  # noqa: E402
from organism.loop.input_writer import InputWriter, read_lines  # noqa: E402
from organism.loop.user_channel import ConsoleUser  # noqa: E402


def test_read_lines_takes_off_bullets_numbers_quotes_and_the_introduction():
    raw = "Here are 4 inputs:\n1. `Swap pair abc def`\n- \"Swap pair ghi jkl\"\n* Swap pair mno pqr\n\n```\n```\nInput 4: Swap pair stu vwx"
    assert read_lines(raw) == ["Swap pair abc def", "Swap pair ghi jkl", "Swap pair mno pqr", "Swap pair stu vwx"]


class WriterCore:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        self.prompts += prompts_
        return [self.replies.pop(0) for _ in prompts_]


def test_the_writer_drops_repeats_copies_and_overlong_inputs_and_records_the_case(guided):
    c = cs.CaseList()
    c.add_cell("Forms", "a billing question")
    c.add_cell("Refusals", "not a support message")
    core = WriterCore(["a1\na1\nex\n" + "x" * 800 + "\na2\na3"])
    w = InputWriter("sort support messages")
    got = w.write(core, c, 3, known=set(), examples=[("ex", "billing")])
    assert got == ["a1", "a2", "a3"] and w.dropped == {"repeat": 1, "too long": 1, "an example": 1}
    assert set(w.case_for.values()) == {1}                    # the refusal cell is not written for
    assert "Make varied inputs" in core.prompts[0] and "Write 3 different new inputs" in core.prompts[0]


def test_the_stage_offers_write_only_with_a_writer_and_keeps_written_inputs_apart_from_the_users():
    user = ScriptedUser()
    core = StageCore(EXACT, ["INPUTS 5", "ANSWER 2", "WRITE 7", "READY"])

    class W:
        dropped = {}
        case_for = {}

        def write(self, core_, cases, n, known, examples, logger=None):
            out = [f"written{i}" for i in range(n)]
            self.case_for.update({q: 1 for q in out})
            return out

    res = new_stage(user, core, writer=W()).run(core)
    menu = [p for p in core.prompts if "which ask do you make next" in p][-1]
    assert "WRITE <number>" in menu
    assert len(res.written) == 7 and res.provenance["written0"] == "invented" and res.provenance["msg2"] == "user"
    assert res.inputs[-7:] == res.written and not set(res.written) & set(res.holdout)
    core2 = StageCore(EXACT, ["READY"])
    new_stage(ScriptedUser(), core2).run(core2)
    assert not any("WRITE <number>" in p for p in core2.prompts)


def _task():
    def sample(rng):
        n = rng.randint(100, 999)
        return f"Close ticket {n}", f"CLOSED-{n}"

    return Task("close", "possible", sample, lambda rng, g: f"{g} request {rng.randint(1, 99999)}")


def _sim():
    rng = _random.Random(1)
    pairs = [_task().sample(rng) for _ in range(60)]
    d = {"inputs": [q for q, _a in pairs], "truth": dict(pairs)}
    return SimulatedUser(_task(), d, held_out=set()), d


def test_the_simulated_user_answers_only_from_the_generator_and_says_what_it_is():
    user, d = _sim()
    assert user.IS_SIMULATION and "simulated user" in user.NOTE
    qs = user.real_inputs(5)
    assert qs == d["inputs"][:5] and user.answers(qs) == [d["truth"][q] for q in qs]
    assert user.can_answer(qs[0]) and not user.can_answer("something the core wrote")
    assert user.answer_question("what is x?") is None
    ex = user.example_for("Forms", "the output reads CLOSED with a number")
    assert ex is not None and ex[0] in d["truth"] and ex[1] == d["truth"][ex[0]] and ex[0] not in qs
    assert user.example_for("Forms", "a haiku about autumn") is None
    q, a = user.example_for("Refusals", "an out-of-scope request")
    assert a == "" and q.startswith("scope request")
    assert user.example_for("Refusals", "a request nobody can describe") is None


def test_the_console_user_cases(monkeypatch):
    typed = iter(["Close ticket 5", "CLOSED-5", "", "n/a", "", "wrong thing", "", "a", "b", "mine one", "mine two", ""])
    user = ConsoleUser(input_fn=lambda _p: next(typed), print_fn=lambda s: None)
    assert user.initial_examples(3) == [("Close ticket 5", "CLOSED-5")]
    assert user.example_for("Forms", "x") == "NA"
    assert user.example_for("Forms", "y") is None
    assert user.example_for("Refusals", "a refused request") == ("wrong thing", "")
    assert user.answers(["q1", "q2"]) == ["a", "b"]
    assert user.real_inputs(5) == ["mine one", "mine two"]


def test_the_review_asks_only_about_inputs_the_user_can_answer(guided):
    from organism.tests.test_ep100_system import review_setup

    core, review, run, pool, relabel, asked = review_setup(["train"], ask="2")
    offered = [r[0] for r in review._offered()]
    review.askable = lambda q: q in offered[:3]
    assert review._spare_inputs() == [q for q in review.supply.inputs if q in offered[:3] and q not in review.checked]
    review._ask_user(core, run, "ev", None, 1)
    assert set(asked) <= set(offered[:3])
    review.askable = lambda q: False
    assert "check" not in [a for a, _ in review.menu(pool)]


def test_contrast_compares_the_program_with_reading_and_asks_only_where_they_differ(guided):
    from organism.tests.test_ep100_system import review_setup

    core, review, run, pool, relabel, asked = review_setup(["train"], ask="1")
    rows = review._contrast_rows()
    if review.supply.fn is None:                      # a program-labelled set is needed for the action
        review.supply.fn = lambda q: "x"
    assert "contrast" in [a for a, _ in review.menu(pool)]
    knowledge.activate_guide(False)
    assert "contrast" not in [a for a, _ in review.menu(pool)]
    knowledge.activate_guide(True)
    first = rows[0][1]
    reads = {rows[0][0]: first + "!"}
    label = {r[0]: r[1] for r in rows}

    def read(ps, **kw):
        out = []
        for p in ps:
            q = max((x for x in label if x in p), key=len)        # the input this prompt is about
            out.append(reads.get(q, label[q]))
        return out

    core.generate_many = read
    review._contrast(core, run, "rule", "ev", None, 1)
    assert review.report["contrasts"][0]["differ"] == 1
    assert asked == [rows[0][0]] and review.checks[-1]["from"] == "contrast"


def test_gate_config_changes_the_gate_sets_only_when_set():
    sys.path.insert(0, str(ROOT / "scripts"))
    import lifecycle_ep116_run as k116
    from organism.core.frozen_core import Example

    class R(k116.StagedRun):
        def __init__(self):
            pass

    r = R()
    d = {"user_val": [Example(f"u{i}", "a") for i in range(30)], "gate_eval": [Example(f"g{i}", "a") for i in range(30)]}
    res = stage.StageResult(cases=cs.CaseList())
    res.holdout = {"k1": "x", "k2": "y"}
    r.gate_config = k116.GateConfig()
    r.apply_stage("t", d, res)
    assert len(d["user_val"]) == 30 and len(d["gate_eval"]) == 30                # Ep115's gate by default
    r.gate_config = k116.GateConfig(user_val_n=10, gate_eval_n=5, include_kept_back=True)
    r.apply_stage("t", d, res)
    assert len(d["user_val"]) == 12 and len(d["gate_eval"]) == 5 and d["user_val"][-1].query == "k2"


def test_the_whole_loop_runs_through_the_stage_offline(tmp_path):
    import subprocess

    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "ep116_cpu_e2e.py"), "--out", str(tmp_path), "--threads", "2"],
                         capture_output=True, text=True, timeout=900)
    assert "offline gate: PASS" in out.stdout, out.stdout[-3000:] + out.stderr[-2000:]


# ------------------------------------------------------------------ the core returns to the user; the caps it is shown
def test_the_core_returns_to_the_same_asks_and_the_allowance_for_returns_is_its_own():
    user = ScriptedUser()
    core = StageCore(EXACT, ["INPUTS 4", "READY", "CASE 1", "ANSWER 1", "READY"])
    s = new_stage(user, core, max_asks=2, later_asks=4)
    res = s.run(core)
    assert s.can_return() and res.cases.cell(1).state == "open"
    used = {res.cases.real_inputs[0], res.cases.real_inputs[1], res.cases.real_inputs[2]}
    s.used_fn = lambda: used                       # labelled since: these can no longer be kept back
    s.resume(core, None, facts="kept-back answers right: 2 of 5", where="the label review")
    assert set(res.holdout) == {res.cases.real_inputs[3]}
    assert s.later_left == 1 and "you came back from the label review to ask the user for more" in res.history
    prompt = [p for p in core.prompts if "which ask do you make next" in p][-1]
    assert "What the later step measured:\nkept-back answers right: 2 of 5" in prompt and "Limits: asks left" in prompt
    assert "only inputs not yet labelled, checked or trained on can be kept back" in "".join(core.prompts)


def test_a_case_with_an_example_can_be_asked_again_only_on_a_return():
    user = ScriptedUser()
    core = StageCore(EXACT, ["CASE 1", "READY", "CASE 1", "READY"])
    s = new_stage(user, core)
    s.run(core)
    s.asks, before = s.asks, len(s.cases.cell(1).examples)
    s.resume(core)
    assert before == 1 and len(s.cases.cell(1).examples) == 2
    assert "cases that have an example and can be asked for another: 1" in "".join(core.prompts)


def test_an_example_equal_to_a_kept_back_input_is_not_added():
    user = ScriptedUser()
    core = StageCore(EXACT, ["READY", "CASE 1", "READY"])
    s = new_stage(user, core)
    res = s.run(core)
    res.holdout[user.example_for("Requests", s.cases.cell(1).text)[0]] = "billing"
    s.resume(core)
    assert not s.cases.cell(1).examples and "not added to the examples" in "".join(res.history)


def test_stop_on_a_return_refuses_the_task_and_an_exhausted_allowance_ends_returns():
    core = StageCore(EXACT, ["READY", "STOP"])
    s = new_stage(ScriptedUser(), core)
    s.run(core)
    assert s.resume(core).declined and not s.can_return()
    core = StageCore(EXACT, ["READY", "INPUTS 1"])
    s = new_stage(ScriptedUser(), core, later_asks=1)
    s.run(core)
    s.resume(core)
    assert s.later_left == 0 and not s.can_return()


def test_the_review_offers_the_return_only_with_the_guide_and_while_actions_and_asks_are_left(guided):
    from organism.tests.test_ep100_system import review_setup

    core, review, run, pool, relabel, asked = review_setup(["train"], ask="2")
    assert "ask" not in dict(review.menu(pool))                       # no way back wired
    review.ask_more, review.ask_line = (lambda *a: ""), (lambda: "3 asks left")
    assert "3 asks left" in dict(review.menu(pool))["ask"]
    review.ask_line = lambda: ""
    assert "ask" not in dict(review.menu(pool))
    review.ask_line = lambda: "3 asks left"
    knowledge.activate_guide(False)
    assert "ask" not in dict(review.menu(pool))
    assert "limits of the label review" not in review.label_evidence(core, "rule", pool)
    knowledge.activate_guide(True)
    review.actions = 5
    assert "actions left in this task: 3 of 8" in review.label_evidence(core, "rule", pool)
    review.actions = 8
    assert [a for a, _d in review.menu(pool)] == ["train", "stop"]


def test_examples_given_on_a_return_are_worked_and_trained_on_and_kept_back_ones_never(guided):
    from organism.tests.test_ep100_system import review_setup

    core, review, run, pool, relabel, asked = review_setup(["train"], ask="2")
    held = pool[0].query
    review.holdout[held] = pool[0].answer
    review.added.update({"new request": "new answer", held: "x"})
    trained = [e.query for e in review.with_checked(pool)]
    assert "new request" in trained and held not in trained
    assert "new request" in [e.query for e in review.worked()]
    assert ("new request", "new answer") in review.user_answers()


def test_ask_is_a_loop_command_only_when_offered():
    assert ex.parse_command("ASK", {"ASK", "STOP"}, 0, set()) == ("ASK", None)
    assert ex.parse_command("ASK = go back to asking the user", {"ASK"}, 0, set())[0] == "ASK"
    assert ex.parse_command("ASK", {"STOP"}, 0, set())[0] is None


def test_the_full_trainings_left_are_a_fact_only_with_the_guide(guided):
    run = cd.SkillRun([], InputSupply(["a"]), 3, 1000.0, lambda: 0.0)
    run.max_rounds = 6
    assert "full trainings of this task: 0 run, 6 left (at most 6)" in run.evidence()
    knowledge.activate_guide(False)
    assert "full trainings" not in run.evidence()


def test_inputs_added_later_follow_the_ones_already_held():
    supply = InputSupply(["a", "b"])
    assert supply.add(["b", "c", "c"]) == 1 and supply.inputs == ["a", "b", "c"]


# ------------------------------------------------------------------ a number above what there is is refused with the fact
def _refusals(core_replies, high, run_supply):
    class C:
        def __init__(self):
            self.replies = list(core_replies)
            self.prompts = []

        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            self.prompts.append(prompt)
            return self.replies.pop(0)

    run = cd.SkillRun([], run_supply, 3, 1000.0, lambda: 0.0, attempts=3)
    core = C()
    n = cd.choose_amount(core, run, "training examples", 2, high, None, 1)
    return n, core.prompts


def test_a_label_count_above_the_inputs_says_how_many_there_are_and_that_writing_adds(guided):
    supply = InputSupply(["a", "b", "c"])
    supply.more_fact = lambda: "inputs you write (WRITE <number>) add to them"
    n, prompts = _refusals(["1000", "3"], 3, supply)
    assert n == 3 and "there are 3 inputs not yet used; inputs you write (WRITE <number>) add to them" in prompts[-1]
    _n, prompts = _refusals(["1", "3"], 3, supply)                  # too low: the bound above is not the reason
    assert "there are 3 inputs" not in prompts[-1]
    knowledge.activate_guide(False)
    _n, prompts = _refusals(["1000", "3"], 3, supply)
    assert "there are 3 inputs" not in prompts[-1] and "it is not one number between 2 and 3" in prompts[-1]


def test_more_above_the_unused_inputs_says_how_many_there_are(guided):
    why = ex.parse_command("MORE 50", {"MORE", "STOP"}, 4, set(), "WRITE adds to them")[1]
    assert why.endswith("there are 4 inputs not yet used; WRITE adds to them")
    why = ex.parse_command("MORE 50", {"STOP"}, 0, set(), "WRITE adds to them")[1]
    assert why == "MORE is not one of the actions offered now: there are 0 inputs not yet used; WRITE adds to them"


def test_the_stage_and_the_trial_time_say_why_a_number_is_too_high():
    why = stage.read_ask("INPUTS 90", {"INPUTS": (1, 40)}, {"INPUTS": "one ask may request at most 40"})[1]
    assert why == "the number for INPUTS must be from 1 to 40: one ask may request at most 40"
    why = ex.parse_proposal("SECONDS 900", 3, 10, 100, "100 seconds is the time left")[1]
    assert "from 10 to 100: 100 seconds is the time left" in why

