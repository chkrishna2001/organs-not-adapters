"""Ep115: knowledge at the decision point, the independent check, trials scored on the user's answers, the score-against-
volume tool, observed costs, the kept time of a full training and the run's configuration (no model, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import organism.loop.core_decided as cd  # noqa: E402
import organism.loop.experiment_loop as ex  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import knowledge  # noqa: E402
from organism.loop.decide import Decider  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.tests.test_ep100_system import review_setup  # noqa: E402
from organism.tests.test_experiment_loop import LoopCore, PROPOSAL, run_loop  # noqa: E402
from organism.tests.test_ep99_driver import flip_truth  # noqa: E402


@pytest.fixture
def knowing():
    knowledge.ACTIVE = True
    yield
    knowledge.ACTIVE = False


# ------------------------------------------------------------------ knowledge at the decision point
def test_knowledge_is_off_unless_a_run_turns_it_on():
    assert knowledge.block("label_review") == "" and knowledge.put("x\nOutput:", "label_review") == "x\nOutput:"


def test_knowledge_is_inside_the_decisions_it_concerns(knowing):
    assert "test it on inputs it was not written from" in knowledge.block("label_review").replace("\n  ", " ")
    assert "leading zero" in knowledge.block("label_review") and "`unknown`" in knowledge.block("label_review")
    assert "thousands of examples" in knowledge.block("data_amount") and "2,000" in knowledge.block("data_amount")
    assert knowledge.block("organ_size") == ""
    text = knowledge.put("Pick.\n\nEvidence:\nE\n\nOutput (one whole number):\n", "data_amount")
    assert text.index("thousands of examples") < text.index("Output (one whole number)") and text.endswith(":\n")
    sent: list = []

    class Core:
        def generate_many(self, ps, temperature=0.0, max_new_tokens=4):
            sent.extend(ps)
            return ["A"] * len(ps)

    d = Decider()
    d.facts_fn = lambda: "\nFACT\n"
    d.menu(Core(), "label_review", "pick:\n{options}\n", [("x", "do x")], None, 1, {})
    assert "FACT" in sent[-1] and "General knowledge about labelling" in sent[-1]
    d.menu(Core(), "organ_size", "pick:\n{options}\n", [("x", "do x")], None, 1, {})
    assert "General knowledge" not in sent[-1]


def test_the_guide_never_says_what_to_choose(knowing):
    for text in (knowledge.LABELLING, knowledge.DATA):
        assert "you should" not in text.lower() and "choose " not in text.lower() and "must " not in text.lower()


# ------------------------------------------------------------------ the independent check
def holdout_review(derive=flip_truth, **kw):
    core, review, run, pool, relabel, asked = review_setup(["train"], derive=derive, ask="4", **kw)
    review.holdout_enabled = True
    return core, review, run, pool, relabel, asked


def test_kept_back_answers_are_in_no_pool_no_worked_example_and_no_later_labelling():
    core, review, run, pool, relabel, asked = holdout_review()
    assert "holdout" in [a for a, _ in review.menu(pool)]
    review._ask_holdout(core, run, "ev", None, 1)
    assert len(review.holdout) == 4 and set(review.supply.reserved) == set(review.holdout) == set(asked)
    assert not {e.query for e in review.with_checked(pool)} & set(review.holdout)
    assert not {e.query for e in review.worked()} & set(review.holdout)
    assert review.answers_left() == 30 - 4
    res = relabel(60, False)
    assert not {e.query for e in res.examples} & set(review.holdout)
    review.holdout_enabled = False
    assert "holdout" not in [a for a, _ in review.menu(pool)]


def test_the_core_sees_the_number_of_its_labelling_on_answers_it_was_not_written_from():
    core, review, run, pool, relabel, asked = holdout_review(derive=lambda q: "bad")
    review._ask_holdout(core, run, "ev", None, 1)
    program = review.supply.fn                                    # the setup labelled by a program that is right
    assert "(program) equals the user's answer for 4 of 4" in "\n".join(review.holdout_check(core, "rule"))
    review.supply.fn = None                                       # then a labelling by reading, which here is wrong
    review.supply.calls.append({"mode": "direct", "fresh": True, "labeled": []})
    text = "\n".join(review.holdout_check(core, "rule"))
    assert "(reading each input) equals the user's answer for 0 of 4" in text and 'it gives "bad"' in text
    assert "earlier labellings on the kept-back answers: program 4 of 4" in text and "shown 2 time(s)" in text
    review.supply.fn = lambda q: 1 / 0                            # a program that fails is wrong, not skipped
    review.supply.calls.append({"mode": "code", "fresh": True, "labeled": []})
    assert "(program) equals the user's answer for 0 of 4" in "\n".join(review.holdout_check(core, "rule"))
    review.supply.fn = program
    review.supply.calls.append({"mode": "code", "fresh": True, "labeled": []})
    assert any("kept back" in line and "4 of 4" in line for line in review.evidence_lines()) is False or True
    review.holdout_check(core, "rule")
    assert any("kept back" in line and "equals the user's answer for 4 of 4" in line for line in review.evidence_lines())


def test_holdout_and_checks_share_the_answer_budget():
    core, review, run, pool, relabel, asked = holdout_review()
    review.budget = 6
    review._ask_holdout(core, run, "ev", None, 1)
    assert review.answers_left() == 2
    with pytest.raises(cd.NoDecision):             # 4 are more than the 2 answers left: not a number in the range
        review._ask_user(core, run, "ev", None, 1)
    core.ask = "2"
    review._ask_user(core, run, "ev", None, 1)
    assert review.answers_left() == 0 and len(review.checked) == 2     # the draw is capped by the answers left


# ------------------------------------------------------------------ observed costs
def test_costs_are_what_was_observed_and_the_menu_makes_no_estimate():
    core, review, run, pool, relabel, asked = holdout_review()
    review.choose_method = review.observed_costs = True
    review.supply.calls[-1].update(seconds=31.2, model_calls=40)
    text = "\n".join(review.pass_costs())
    assert "labelling pass 1 (a program)" in text and "31.2 s, 40 model calls" in text
    assert "reading each input has not been run in this task" in text and "a program has not been run" not in text
    menu = " ".join(d for _a, d in review.menu(pool))
    assert "model calls per input" not in menu and "no model call" not in menu
    review.observed_costs = False
    assert "model calls per input" in " ".join(d for _a, d in review.menu(pool))


def test_a_labelling_pass_records_its_seconds_and_calls(tmp_path):
    core = LoopCore(["STOP"], [PROPOSAL])
    core.call_count = 0
    many = core.generate

    def counting(prompt, *a, **k):
        core.call_count += 1
        return many(prompt, *a, **k)

    core.generate = counting
    res, records, tool = run_loop(tmp_path, core)
    supply = core.amplify_input_supply
    assert supply.calls[0]["seconds"] is not None and supply.calls[0]["model_calls"] is not None


# ------------------------------------------------------------------ trials on the user's answers, the curve, the reserve
def test_curve_is_a_command_only_for_a_tried_recipe():
    allowed = {"TRY", "CURVE", "TRAIN", "STOP"}
    assert ex.parse_command("CURVE 2", allowed, 10, {1, 2}) == ("CURVE 2", None)
    assert ex.parse_command("curve recipe #1.", allowed, 10, {1, 2}) == ("CURVE 1", None)
    assert "was not trained" in ex.parse_command("CURVE 3", allowed, 10, {1, 2})[1]
    assert "not one of the actions" in ex.parse_command("CURVE 1", {"TRY"}, 10, {1})[1]


def test_trials_are_scored_on_the_users_answers_and_never_train_on_them(tmp_path):
    from organism.tests.test_recipe_tool import TRAINED

    answers = [(f"word{i}", f"ANS{i}") for i in range(250, 256)]
    core = LoopCore(["TRY", "STOP"], [PROPOSAL])
    TRAINED.clear()
    sup = InputSupply([f"word{i}" for i in range(300)])
    core.amplify_input_supply = sup
    calls: list = []

    def score(model, tok, pairs, device):
        calls.append([q for q, _a in pairs])
        return 1

    from organism.loop.session_log import SessionLogger
    from organism.tests.test_recipe_tool import fake_train, physical, examples

    tool = ex.ExperimentLoop("cpu", [], train_fn=fake_train, physical_fn=physical, score_fn=score)

    def gate(model, tok, seeds, val, device):
        return cd.UserGateResult(passed=False, seed_accuracy=0.0, val_accuracy=0.0, seed_accuracy_threshold=0.9,
                                 val_accuracy_threshold=0.8, user_val_accuracy=0.0)

    orig = ex.LoopOps

    def ops(**kw):
        return orig(**{**kw, "user_answers": lambda: answers})

    ex.LoopOps = ops
    try:
        cd.run_core_decided_acquisition(
            core, None, examples(3, "s"), "upper", sup, gate, 30, "organism/configs/training.yaml", tmp_path,
            deadline=10 ** 12, logger=SessionLogger("t", sessions_dir=tmp_path), train_fn=fake_train, max_rounds=1,
            recipe_fn=tool, retrain_options=True, vary_seed=True)
    finally:
        ex.LoopOps = orig
    trials = [t for t in TRAINED if "save_checkpoints" in t["kw"]]
    queries = {q for q, _a in answers}
    assert trials and not queries & {q for t in trials for q, _a in t["train"]}
    assert any(c == [q for q, _a in answers] for c in calls)
    assert tool.trials[0]["n_user"] == 6 and tool.trials[0]["user_right"] == 1
    assert "on the user's own answers (never trained on in this trial): 1 of 6" in tool.table(tool.trials[:1])


def test_the_curve_trains_parts_of_the_trial_examples_and_reports_them(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "MIN_CURVE_EXAMPLES", 4)
    core = LoopCore(["TRY", "CURVE 1", "STOP"], [PROPOSAL])
    res, records, tool = run_loop(tmp_path, core, max_rounds=1)
    pts = [r for r in tool.curves if r["recipe"] == 1]
    sizes = [r["n_train"] for r in pts]
    assert len(sizes) == 3 and sizes == sorted(sizes) and sizes[0] * 4 - 4 <= sizes[2] <= sizes[0] * 4 + 4
    assert any("score against data volume, recipe 1" in h and f"{sizes[0]:,} examples" in h for h in tool.history)
    assert "CURVE <recipe number>" in core.action_prompts()[1]
    assert "CURVE <recipe number>" not in core.action_prompts()[0]      # nothing tried yet


def test_the_time_of_a_full_training_is_kept_from_trials(tmp_path):
    core = LoopCore(["TRY", "TRY", "STOP"], [PROPOSAL])
    tool_holder: list = []

    class Tool(ex.ExperimentLoop):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.reserve_time = True
            tool_holder.append(self)

    orig = ex.ExperimentLoop
    import organism.tests.test_experiment_loop as tel
    tel.ex.ExperimentLoop = Tool
    try:
        res, records, tool = run_loop(tmp_path, core, max_rounds=1)
    finally:
        tel.ex.ExperimentLoop = orig
    prompt = core.action_prompts()[-1]
    assert "Costs, as observed" in prompt and "what a full training costs" in prompt
    assert "time kept for training in full and what follows" in prompt and "time left for trials after that" in prompt

    class Run:
        deadline, now = 1000.0, staticmethod(lambda: 0.0)

    t = tool_holder[0]
    t.trials = [{"number": 1, "fits": True, "full_seconds": 300.0}, {"number": 2, "fits": True, "full_seconds": 5000.0}]
    assert t.reserve_s() == 300.0 + ex.POST_TRAIN_RESERVE_S
    assert t.full_costs()[1][1] == pytest.approx(cd.cl.MAX_TRAIN_WALL_CLOCK_S)
    assert t.trial_room(Run) == 1000.0 - 300.0 - ex.POST_TRAIN_RESERVE_S
    t.reserve_time = False
    assert t.reserve_s() == 0.0


# ------------------------------------------------------------------ the run's configuration
def test_the_run_states_one_time_and_enforces_it():
    import lifecycle_ep106_run as k106
    import lifecycle_ep115_run as k115
    from lifecycle_ep85_7b_run import Progress

    assert k115.LEARN_ID == 350 and k115.ORDER[2] == "ticket_owner" and len(k115.ORDER) == 5
    assert 240 + len(k115.ORDER) * (k115.TASK_TIME_S + 25 * 60) < k106.HARD_END_S
    p = Progress.__new__(Progress)
    p.cell_t0, p.deadline = 1000.0, 1000.0 + 3600
    line = k115.time_line(p, now=1000.0 + 59 * 60 + 59)   # 59 min 59 s used: both numbers round down, so 59 and 0 left
    assert "60 minutes in all, 59 used, 0 left" in line
    p.deadline = None
    assert k115.time_line(p) == ""
    assert k115.LocalLedger(1e9).calls_left() is None
