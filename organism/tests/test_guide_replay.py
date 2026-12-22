"""Offline run of the guide-and-core replay with a scripted core (CPU): the recorded cases, the scoring fixed before the
run, and one effect cell through the real learning code."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import guide_replay_run as run  # noqa: E402

from organism.eval import guide_replay as gr  # noqa: E402
from organism.loop.decide import REASON_REQUEST  # noqa: E402
from organism.loop.guide import TrainingGuide  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402

CASES = json.loads(run.CASES.read_text(encoding="utf-8"))
RECIPE = "RECIPE layers=1 width=32 heads=2 recur=1 lr=0.003 epochs=2 batch=32 wd=0.01"


class Stub:
    amplify_input_supply = None

    def __init__(self, program=None):
        self.program, self.prompts, self.loop = program, [], ["TRY", "TRAIN 1", "STOP"]

    def _render_seed_block(self, seeds):
        return "\n".join(f"{e.query} -> {e.answer}" for e in seeds)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "Reply with the numbers of the sections" in prompt:
            return "2, 3"
        if REASON_REQUEST in prompt:
            return "reasoning"
        if "handles requests like these" in prompt:
            return "Pack crate 12 with 5 bags\nPack crate x with 5 bags of mace\nWho sent the crate?\nPack crate 1 with 2 bags of mace"
        if "train on these labels" in prompt and "one letter" in prompt:
            return re.search(r"^([A-F]): train on these labels", prompt, re.MULTILINE).group(1)
        if "Choose EXACTLY" in prompt or "Output (one letter)" in prompt:
            return "A"
        if "Output one whole number" in prompt or "Decide how many" in prompt:
            return "300"
        if "which recipes do you want" in prompt:
            return f"SECONDS 10\n{RECIPE}"
        if "what do you do next?" in prompt:
            return self.loop.pop(0) if self.program else "TRY 3"
        return "?"

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=256):
        return [self.generate(p, temperature, max_new_tokens) for p in prompts]

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        return sup.amplify(self, "r", "s", self.program, None, "code", 1, n_target,
                           {e.query for e in seeds} | set(extra_seen_queries or ()))


def test_cases_are_the_recorded_situations():
    states = [gr.parse_state(c["base"]) for c in CASES["loop"]]
    assert len(states) == 35 and sum(s["stuck"] for s in states) == 33
    assert [c["truth"] for c in CASES["labels"]].count("clean") == 3
    assert [c["task"] for c in CASES["refusals"]] == ["spice_crate", "post_lantern"]


def test_scoring_of_a_turn():
    s = gr.parse_state(CASES["loop"][1]["base"])
    assert s["tried_lrs"] == [0.0001] * 3 and s["stuck"] and "MORE" in s["allowed"]
    same = "SECONDS 60\n" + RECIPE.replace("lr=0.003", "lr=0.0002")
    other = "SECONDS 60\n" + RECIPE.replace("lr=0.003", "lr=0.001")
    assert gr.score_turn(s, "MORE 500", None)["productive"]
    assert gr.score_turn(s, "TRY 7", other)["productive"] and not gr.score_turn(s, "TRY", same)["productive"]
    for raw in ("STOP", "CHECK", "TRAIN 1", "nonsense"):
        assert not gr.score_turn(s, raw, None)["productive"], raw


def test_scoring_of_labels_and_refusals():
    assert gr.label_truth(300, 300) == "clean" and gr.label_truth(300, 283) == "dirty"
    assert gr.label_truth(2000, 7) == "garbage"
    assert gr.label_right("clean", "train") and not gr.label_right("dirty", "train")
    assert gr.label_right("garbage", "stop") and not gr.label_right("clean", "check")
    got = gr.score_refusals("spice_crate", ["Pack crate 12 with 5 bags.", "Pack crate x with 5 bags of mace",
                                            "Pack crate with 5 bags of mace", "Pack crate 1 with bags of mace",
                                            "Pack crate 1 with 5 bags of 123", "Pack crate 1 with 2 bags of mace",
                                            "Unpack crate 4 of mace"])
    assert got["held_out_forms_covered"] == 5 and got["with_a_correct_answer"] == 1 and got["written"] == 7
    assert got["malformed_same_operation"] == 5


@pytest.mark.parametrize("guide", [None, TrainingGuide()], ids=["no_guide", "guide"])
def test_decision_replay_runs(guide):
    core = Stub()
    loop = run.loop_turns(core, guide, CASES["loop"])
    assert len(loop) == 35 and all(r["command"] in ("TRY", None) for r in loop)
    assert sum(r["command"] == "TRY" for r in loop) == 32        # three recorded states offer only TRAIN and STOP
    assert all(r["proposal_usable"] for r in loop if r["command"] == "TRY")
    labels = run.label_reviews(core, guide, CASES["labels"])
    assert [r["choice"] for r in labels] == ["train"] * 9
    refusals = run.refusals(core, guide, CASES["refusals"])
    assert refusals[0]["with_a_correct_answer"] == 1 and refusals[0]["written"] >= 4
    with_sections = [p for p in core.prompts if "From the training guide" in p]
    assert bool(with_sections) == (guide is not None)


def test_effect_cell_runs_the_real_learning_code(tmp_path):
    from organism.eval import ep106_tasks as t

    def program(q):
        full_cut = [int(x) for x in re.findall(r"\d+", q)]
        return str(full_cut[1] - full_cut[0])

    core = Stub(program)
    core.program = program
    cell: dict = {}
    run.effect_cell(core, "reel_left", "ep106", 260, TrainingGuide(), tmp_path,
                    SessionLogger("t", sessions_dir=tmp_path), "cpu", cell, budget_s=600)
    assert "reel_left" in t.TASKS
    assert cell["label_audit"]["accepted"] == cell["label_audit"]["accepted_correct"] == 300
    assert cell["trials"] == 1 and cell["actions"] == ["TRY", "TRAIN 1", "STOP"] and len(cell["rounds"]) == 1
    assert cell["registered"] is False and cell["reason"] == "core chose to stop"
