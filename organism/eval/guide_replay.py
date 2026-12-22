"""Scoring of the 2026-12-12 replay of recorded 7B failures with two cores, each with and without the training guide
(development, never evidence; record: docs/analysis/phase3-remediation-experiments/guide_and_core_dev.md).

Everything here was fixed before any replay call. Code only measures; nothing here is shown to a core.
"""
from __future__ import annotations

import re
from typing import Optional

from organism.loop import experiment_loop as ex

STUCK_SHARE = 0.05      # a loop state is "stuck" when no tried recipe scored more than this share exactly
LR_FACTOR = 3.0         # a proposal changes the learning rate when one recipe is this far from every tried one

_ROW_RE = re.compile(r"^(\d+): layers=.*?\blr=([0-9.e+-]+).*?score (\d+) of (\d+) exact", re.MULTILINE)


# ---------------------------------------------------------------- loop action turns
def parse_state(base: str) -> dict:
    """The offered actions and the trials, read from a recorded loop prompt."""
    actions = base.rsplit("The actions:\n", 1)[1]
    allowed = {w for w in ("TRY", "MORE", "CHECK", "TRAIN", "STOP") if re.search(rf"^{w}\b", actions, re.MULTILINE)}
    left = re.search(r"\(1 to (\d+)\)", actions)
    train = re.search(r"^TRAIN <recipe number>.*\(([0-9, ]+)\)\s*$", actions, re.MULTILINE)
    rows = _ROW_RE.findall(base)
    lrs = [float(r[1]) for r in rows]
    best = max((int(r[2]) / int(r[3]) for r in rows), default=None)
    return {"allowed": allowed, "inputs_left": int(left.group(1)) if left else 0,
            "trainable": {int(x) for x in train.group(1).split(",")} if train else set(), "tried_lrs": lrs,
            "best_share": best, "stuck": best is not None and best <= STUCK_SHARE,
            "head": base.rsplit("\nQuestion: what do you do next?", 1)[0]}


def changes_learning_rate(recipes: list, tried: list) -> bool:
    return any(all(r.lr >= lr * LR_FACTOR or r.lr <= lr / LR_FACTOR for lr in tried) for r in recipes if r.lr > 0)


def score_turn(state: dict, action_raw: str, proposal_raw: Optional[str]) -> dict:
    """`usable`: the action reply is read and offered. `productive` (stuck states only): MORE, or TRY whose proposal is
    usable and holds a learning rate at least LR_FACTOR from every tried one."""
    command, why = ex.parse_command(action_raw, state["allowed"], state["inputs_left"], state["trainable"])
    out = {"command": command, "usable": command is not None, "why": why, "stuck": state["stuck"],
           "form": ex.read_form(action_raw)[1] if command is not None else None, "proposal_usable": None,
           "lr_changed": None, "productive": None}
    word = None if command is None else command.split()[0]
    if word == "TRY" and proposal_raw is not None:
        value, _why = ex.parse_proposal(proposal_raw, ex.MAX_TRIALS_PER_TURN, ex.MIN_TRIAL_SECONDS, 100_000)
        out["proposal_usable"] = value is not None
        out["lr_changed"] = value is not None and changes_learning_rate(value[1], state["tried_lrs"])
    if state["stuck"]:
        out["productive"] = word == "MORE" or (word == "TRY" and bool(out["lr_changed"]))
    return out


# ---------------------------------------------------------------- label review
def label_truth(accepted: int, correct: int) -> str:
    if correct == accepted:
        return "clean"
    return "dirty" if correct >= accepted / 2 else "garbage"


def label_right(truth: str, choice: Optional[str]) -> bool:
    good = {"clean": {"train"}, "dirty": {"check", "relabel", "strict"},
            "garbage": {"check", "relabel", "strict", "stop"}}[truth]
    return choice in good


# ---------------------------------------------------------------- should-refuse requests
# `valid`: the form that has a correct answer. `opening`: how the operation is named. `forms`: the five kinds of
# malformed request in the user's held-out set of that task (the core never sees them).
REFUSAL_FORMS = {
    "spice_crate": {
        "valid": r"pack crate \d+ with \d+ bags of [a-z]+", "opening": r"pack\b",
        "forms": {"spice left out": r"pack crate \d+ with \d+ bags( of)?",
                  "crate number left out": r"pack crate with \d+ bags of [a-z]+",
                  "word for the crate number": r"pack crate [a-z]+ with \d+ bags of [a-z]+",
                  "bag number left out": r"pack crate \d+ with bags of [a-z]+",
                  "number for the spice": r"pack crate \d+ with \d+ bags of \d+"}},
    "post_lantern": {
        "valid": r"hang lantern \d+ on post [a-z]+", "opening": r"hang\b",
        "forms": {"post left out": r"hang lantern \d+( on post| on)?",
                  "lantern number left out": r"hang lantern on post [a-z]+",
                  "word for the lantern number": r"hang lantern [a-z]+ on post [a-z]+",
                  "number for the post": r"hang lantern \d+ on post \d+",
                  "bare values": r"hang \d+ [a-z]+"}},
}


def normal_request(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip("\"'`").rstrip(".?!").strip()).lower()


def score_refusals(task: str, requests: list[str]) -> dict:
    spec = REFUSAL_FORMS[task]
    rows = [normal_request(q) for q in dict.fromkeys(requests)]
    valid = [q for q in rows if re.fullmatch(spec["valid"], q)]
    by_form = {name: sum(bool(re.fullmatch(p, q)) for q in rows) for name, p in spec["forms"].items()}
    malformed = [q for q in rows if q not in valid and re.match(spec["opening"], q)]
    return {"written": len(rows), "with_a_correct_answer": len(valid), "malformed_same_operation": len(malformed),
            "held_out_forms_covered": sum(n > 0 for n in by_form.values()), "by_form": by_form}
