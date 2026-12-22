"""The fixed numbers of the early episodes, lifted for the current path (StagedRun and the chat demo).

Those episodes' harnesses keep the values they ran with. On the current path a number here is either high enough that it
never decides the outcome, or it is gone: what really limits a run (GPU memory, the session's time, what the core can
read at once) is measured and shown to the core as a fact. The registration gate and the counts that bound how often a
candidate is scored against data kept from the core (core_decided.MAX_ROUNDS, served_loop.MAX_REVISIONS,
data_tool.MAX_LOOKS) are not here: raising them would make the gate easier to pass by trying again."""

from __future__ import annotations

import importlib

# name -> (new value, every module that reads it)
LIFTED = {
    "MAX_ASKS": (1_000, "case_stage"), "MAX_LATER_ASKS": (1_000, "case_stage"), "MAX_UNREAD": (100, "case_stage"),
    "MAX_WRITE_PER_ASK": (100_000, "case_stage"), "MAX_WRITTEN": (1_000_000, "case_stage"),
    "MAX_RELABELS": (1_000, "label_review"), "MAX_ACTIONS": (1_000, "label_review"),
    "MAX_LOOP_ACTIONS": (1_000, "experiment_loop"), "MAX_TRIALS_PER_TURN": (20, "experiment_loop"),
    "TRIAL_SECONDS": (900, "recipe_tool"), "MAX_SCORED": (100_000, "recipe_tool"),
    "MAX_TRIAL_BATCHES": (100, "recipe_tool"), "MAX_TRIALS": (8, "recipe_tool"),
    "HARD_MAX_EPOCHS": (100_000, "core_decided recipe_tool experiment_loop size_tool"),
    "MAX_REFUSAL_TRAININGS": (6, "core_decided"),
    "MAX_CORRECT_TESTS": (100_000, "data_tool"), "MAX_REFUSE_TESTS": (100_000, "data_tool"),
    "MAX_DATA_ACTIONS": (1_000, "data_tool"), "MAX_DATA_STAGES": (100, "data_tool"), "REFUSE_ROUNDS": (100, "data_tool"),
    "REFUSE_QUESTIONS": (100_000, "data_tool"), "ASK_TOKENS": (6_000, "data_tool"),
    "MAX_TABLE_RETURNS": (1_000, "data_tool path_tool"), "MAX_TRAIN_ASKS": (100, "path_tool"),
    "MAX_PROGRAMS": (100, "setting_tool path_tool"), "MAX_REFUSAL_BATCHES": (100, "setting_tool path_tool check_evidence"),
    "MAX_DECLINE_REQUESTS": (100_000, "setting_tool"),
    "MAX_CARD_VERSIONS": (100, "core_owned"), "MAX_CHECKS": (100, "core_owned"),
    "MAX_FLOOR_CHANGES": (100, "core_owned"), "MAX_STEPS": (100, "population"),
}


def lift() -> None:
    """Put the lifted values in force (from a run's configure(), before any run is built)."""
    for name, (value, modules) in LIFTED.items():
        for m in modules.split():
            module = importlib.import_module(f"organism.loop.{m}")
            if hasattr(module, name):
                setattr(module, name, value)
