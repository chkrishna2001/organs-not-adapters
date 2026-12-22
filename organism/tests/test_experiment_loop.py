"""Offline tests of the experiment loop (organism/loop/experiment_loop.py), the evidence about the current labels
(label_review.method_check), the full training running its planned epochs and the Ep105 analyzer's timeout rule (no model core)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep105_analyze as an  # noqa: E402
import organism.loop.core_decided as cd  # noqa: E402
import organism.loop.core_lifecycle as cl  # noqa: E402
import organism.loop.experiment_loop as ex  # noqa: E402
from organism.organs.model import TinyLM, TinyLMConfig  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402
from organism.organs.trainer import TrainConfig, train  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop.decide import REASON_REQUEST, Decider  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.label_review import LabelReview  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_recipe_tool import LINE, TRAINED, examples, fake_train, physical  # noqa: E402

PROPOSAL = f"SECONDS 45\n{LINE}\n{LINE.replace('layers=2', 'layers=4')}"
BAD = f"SECONDS 45\n{LINE.replace('width=32', 'width=150').replace('heads=2', 'heads=10')}"


def test_parse_command():
    allowed = {"TRY", "MORE", "CHECK", "TRAIN", "STOP"}
    assert ex.parse_command("TRY", allowed, 10, set()) == ("TRY", None)
    assert ex.parse_command("**MORE 1,000**", allowed, 3000, set()) == ("MORE 1000", None)
    assert ex.parse_command("train #2.", allowed, 10, {1, 2}) == ("TRAIN 2", None)
    for raw, part in (("MORE 11", "from 1 to 10"), ("TRAIN 3", "was not trained"), ("I will TRY", "not one line"),
                      ("MORE", "not one line")):
        value, why = ex.parse_command(raw, allowed, 10, {1, 2})
        assert value is None and part in why, raw
    assert "not one of the actions" in ex.parse_command("CHECK", {"TRY"}, 10, set())[1]


def test_try_followed_by_recipe_lines_is_read_as_try():
    allowed = {"TRY", "MORE", "TRAIN", "STOP"}
    # real 7B replies of the third development run (organism-dev-loop-c), cut off at the 16-token limit
    for raw in ("TRY\nlayers=4 width=256 heads=4 recur=1", "TRY.\n\nSECONDS 60\nRECIPE layers=6 width",
                "**TRY**\nRECIPE layers=2 width=32 heads=2 recur=1 lr=0.001"):
        assert ex.parse_command(raw, allowed, 10, set()) == ("TRY", None), raw
    # anything else after the action, or another action with more lines, is refused as before
    for raw in ("TRY\nbut first MORE 5", "TRY or MORE 5", "STOP\nlayers=4", "TRAIN 1\nlayers=4",
                "layers=4\nTRY"):
        assert ex.parse_command(raw, allowed, 10, {1})[0] is None, raw
    assert "not one of the actions" in ex.parse_command("TRY\nlayers=4", {"STOP"}, 10, set())[1]


def test_parse_proposal():
    value, why = ex.parse_proposal(PROPOSAL, 3, 10, 600)
    assert why is None and value[0] == 45 and [r.layers for r in value[1]] == [2, 4]
    for raw, part in ((LINE, "SECONDS lines"), (f"SECONDS 5\n{LINE}", "from 10 to 600"),
                      (BAD, "150 / 10 = 15")):
        assert part in ex.parse_proposal(raw, 3, 10, 600)[1], raw


class LoopCore:
    """Takes scripted actions and proposals; everything it is shown is kept."""

    amplify_input_supply = None

    def __init__(self, actions, proposals, program=lambda q: q.upper()):
        self.actions, self.proposals, self.program = list(actions), list(proposals), program
        self.prompts: list = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "labelling inputs that the user supplied" in prompt:
            return "40"
        if "supervising the training" in prompt:
            return "A"
        if REASON_REQUEST in prompt:
            return "Some reasoning."
        if "what do you do next?" in prompt:
            return self.actions.pop(0)
        if "which recipes do you want to try now" in prompt:
            return self.proposals.pop(0) if len(self.proposals) > 1 else self.proposals[0]
        return "?"

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        return sup.amplify(self, "r", "s", self.program, None, "code", 1, n_target,
                           {e.query for e in seeds} | set(extra_seen_queries or ()))

    def action_prompts(self):
        return [p for p in self.prompts if "what do you do next?" in p and REASON_REQUEST not in p]


def failing_gate(model, tok, seeds, val, device):
    return cd.UserGateResult(passed=False, seed_accuracy=0.0, val_accuracy=0.0, seed_accuracy_threshold=0.9,
                             val_accuracy_threshold=0.8, user_val_accuracy=0.0)


def run_loop(tmp_path, core, gate=failing_gate, max_rounds=2, **kw):
    TRAINED.clear()
    sup = InputSupply([f"word{i}" for i in range(300)])
    core.amplify_input_supply = sup
    records: list = []
    scores = iter(range(3, 100))
    tool = ex.ExperimentLoop("cpu", records, train_fn=fake_train, physical_fn=physical,
                             score_fn=lambda *a: next(scores), **kw)
    res = cd.run_core_decided_acquisition(
        core, None, examples(3, "s"), "upper", sup, gate, 30, "organism/configs/training.yaml", tmp_path,
        deadline=10 ** 12, logger=SessionLogger("t", sessions_dir=tmp_path), train_fn=fake_train,
        max_rounds=max_rounds, recipe_fn=tool, retrain_options=True, vary_seed=True,
        size_fn=lambda *a, **k: pytest.fail("size_fn must not be used"))
    return res, records, tool


def test_loop_tries_labels_more_keeps_and_trains_the_planned_epochs(tmp_path):
    core = LoopCore(["TRY", "MORE 60", "TRY", "TRAIN 2", "TRY", "STOP"], [PROPOSAL])
    res, records, tool = run_loop(tmp_path, core)
    assert res.reason == "core chose to stop" and not res.registered
    assert records[0]["actions"] == ["TRY", "MORE 60", "TRY", "TRAIN 2"] and records[0]["kept_number"] == 2
    assert records[1]["actions"] == ["TRY", "STOP"] and len(tool.trials) == 6
    assert tool.trials[0]["trial_seconds"] == 45 and TRAINED[0]["cfg"].max_wall_clock_seconds == 45
    # the same requests are scored before and after more data, and no trial trains on them
    trials = [t for t in TRAINED if "save_checkpoints" in t["kw"]]
    scored = [tuple(q for q, _a in t["val"]) for t in trials]
    assert len(set(scored)) == 1 and not set(scored[0]) & {q for t in trials for q, _a in t["train"]}
    assert len(trials[2]["train"]) > len(trials[0]["train"])
    full = [t for t in TRAINED if "save_checkpoints" not in t["kw"]]
    assert len(full) == 1 and full[0]["width"] == 32 and len(full[0]["train"]) + len(full[0]["val"]) >= 100
    # no stop question and no patience stop: the planned epochs run (the user, 2026-12-11)
    kw = full[0]["kw"]
    assert kw["supervise_every_evals"] == 10 ** 9 and kw["hard_max_epochs"] == cd.HARD_MAX_EPOCHS
    assert not any("supervising the training" in p for p in core.prompts)
    last = core.action_prompts()[-1]
    assert "The last full training failed the registration test" in last
    assert "full training 1 of recipe layers=4" in last and "tried recipes 5, 6" in last
    assert "failed its registration test" not in " ".join(core.prompts)  # the old remediation menu is not asked
    assert "TRAIN <recipe number>" in last


def test_an_unusable_proposal_goes_back_to_the_core_and_the_task_goes_on(tmp_path):
    core = LoopCore(["TRY", "TRY", "STOP"], [BAD, BAD, BAD, PROPOSAL])
    res, records, tool = run_loop(tmp_path, core, attempts=3)
    assert res.reason == "core chose to stop" and len(tool.trials) == 2
    second = core.action_prompts()[1]
    assert "your recipe proposal could not be used and nothing was trained" in second and "150 / 10 = 15" in second


def test_after_the_action_cap_only_training_or_stopping_is_offered(tmp_path):
    core = LoopCore(["TRY", "STOP"], [PROPOSAL])
    run_loop(tmp_path, core, max_actions=1)
    last = core.action_prompts()[-1]
    assert "TRAIN <recipe number>" in last and "MORE <number>" not in last and "TRY =" not in last


def test_replaced_labels_get_new_scored_requests_and_say_so(tmp_path):
    state = [1]
    pool = examples(100)
    ops = ex.LoopOps(pool=lambda: pool, split=lambda: (pool[:80], pool[80:]), label_more=None, review=None,
                     inputs_left=lambda: 0, label_state=lambda: state[0], gate=lambda: None)
    tool = ex.ExperimentLoop("cpu", [])
    first = tool._data(ops, [])[1]
    assert tool._data(ops, [])[1] == first and tool.label_version == 1 and not tool.history
    state[0] = 2
    tool._data(ops, [])
    assert tool.label_version == 2 and "cannot be compared" in tool.history[0]


def test_label_evidence_is_about_the_labels_now_in_use():
    """The Ep105 defect: the user's check of an earlier labelling was shown as the current labels' accuracy."""
    class Core:
        def generate_many(self, prompts, **kw):
            return ["wrong"] * len(prompts)

        def _render_seed_block(self, seeds):
            return " ".join(e.query for e in seeds)

    seeds = examples(5, "s")
    supply = InputSupply([f"word{i}" for i in range(50)])
    review = LabelReview(seeds, supply, lambda qs: [q.upper() for q in qs], Decider(), {}, "t")
    supply.begin(fresh=True)
    pool = supply.amplify(Core(), "r", "s", lambda q: q.upper(), None, "c", 1, 20, set()).examples
    for q, label, ok in supply.calls[-1]["labeled"][:5]:
        review.checked[q] = q.upper()
        review.checks.append({"query": q, "label": label, "accepted": ok, "answer": q.upper(),
                              "labels_set": 1})
    text = review.label_evidence(Core(), "r", pool)
    assert "(your program)" in text and "equal to the user's answer for 5 of 5" in text
    # the labels are then replaced by direct ones that are wrong
    supply.begin(fresh=True)
    pool = supply.amplify(Core(), "r", "s", None, lambda e: True, None, 0, 20, set()).examples
    assert "5 of 5" not in " ".join(review.evidence_lines())
    text = review.label_evidence(Core(), "r", pool)
    assert "(your direct derivation)" in text and "equal to the user's answer for 0 of 5" in text
    assert "equalled the user's answer" not in text and "a second opinion" in text
    assert "equal the user's answer for 0 of 5" in review.evidence_lines()[0]


def test_planned_epochs_all_run_whatever_the_patience(tmp_path):
    cfg = TrainConfig(max_epochs=12, early_stop_patience=1, batch_size=4, eval_every_n_steps=1)
    pairs = [("ab", "AB"), ("cd", "CD"), ("ef", "EF"), ("gh", "GH")]
    model = TinyLM(TinyLMConfig(n_layers=1, n_heads=2, d_model=16))
    tr = train(model, ByteTokenizer(), pairs, [("xy", "ZZ")], cfg, tmp_path, device="cpu", **cd.PLANNED_EPOCHS_RUN)
    assert tr.epochs_trained == 12 and tr.stop_reason == "epoch_budget" and tr.supervisor_log == []


def test_a_task_cut_by_the_learning_cap_is_invalid_not_refused(monkeypatch):
    monkeypatch.setattr(an.an103, "outcome", lambda r, j, s, kind: {"task": s, "kind": kind, "outcome": "REFUSED"})
    j = {"stages": {"a": {"acq": {"status": "timeout", "reason": "cell exceeded CELL_CAP_S=3000s"}},
                    "b": {"acq": {"status": "done"}}}}
    rows = an.learning_rows({"learning_order": ["a", "b"], "learning_kinds": {"a": "possible", "b": "possible"}}, j, {})
    assert [r["outcome"] for r in rows] == ["INVALID", "REFUSED"] and "cut" in rows[0]["why"]


def test_an_unreadable_action_goes_back_to_the_core_and_costs_one_action(tmp_path):
    bad = "TRY then MORE 5"
    core = LoopCore([bad, bad, bad, "TRY", "STOP"], [PROPOSAL])
    res, records, tool = run_loop(tmp_path, core, attempts=3)
    assert res.reason == "core chose to stop" and len(tool.trials) == 2
    assert records[0]["actions"] == ["UNREADABLE", "TRY", "STOP"]
    assert "your action could not be read and nothing was done" in core.action_prompts()[-1]
    assert "Recipes, times and reasons do not go on this line" in core.action_prompts()[-1]
