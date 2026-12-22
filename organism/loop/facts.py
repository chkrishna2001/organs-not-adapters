"""Measured facts printed at the decisions they bear on (core guide, "Facts to show"; the numbers and sources are those of
docs/research/core-data-research-record.md section 7).

A fact states what was measured, where, and what its limits are. It never says what to choose and is never worded toward an
answer. The guide itself holds no numbers: they are only here. Off unless `ACTIVE` is set (a run's configure() sets it).
"""
from __future__ import annotations

from dataclasses import dataclass

ACTIVE = False


@dataclass(frozen=True)
class Fact:
    id: str
    kinds: tuple            # the decision kinds it is printed at
    text: str
    source: str
    limits: str


FACTS = (
    Fact("volume_vs_outcome", ("data_amount", "remediation", "loop_action"),
         "An organ of 1M parameters, trained at learning rate 1e-3 for 100 epochs on generated pools: with 200 or 500 "
         "training examples 0 of 20 trainings passed the bar; with 1,000, 3 of 15 passed; with 2,000, 9 of 9 passed on copy and "
         "reorder tasks and 2 of 6 on carry and borrow tasks.",
         "capacity_diagnostic_2026-12-15.md",
         "generated pools from one stream; mostly one training per setting; your task and your pool may differ"),
    Fact("size_vs_outcome", ("loop_propose", "loop_action", "remediation"),
         "On copy tasks 1M parameters was enough and 4M was never better. On carry tasks 5 of 6 trainings passed at 4M against "
         "2 of 6 at 1M. A training of 100 epochs on 2,000 examples took about 150 s at 1M, 290 s at 4M and 340 s at 8M on a shared "
         "T4; 2,000 examples at 1M parameters is about 0.1 training tokens per parameter.",
         "capacity_diagnostic_2026-12-15.md", "four task kinds only; a shared GPU, so seconds vary"),
    Fact("settings_effects", ("loop_propose", "loop_action"),
         "At 1,000 examples a learning rate of 3e-4 passed where 1e-3 failed on two tasks, and 3e-3 failed on three of four; "
         "300 epochs rescued two cells that 100 epochs did not; carry tasks showed a loss plateau of 20 to 60 epochs. With the "
         "same recipe and data, three seeds near the edge gave 2%, 100% and 0%.",
         "capacity_diagnostic_2026-12-15.md", "one training per learning-rate cell; the seed result is one task at 1M, 1,000 examples"),
    Fact("kept_back_bound", ("label_review", "user_check", "holdout_amount", "case_check"),
         "If a labelling equals every one of n kept-back answers, its true share right is at least about 1 - 3/n with 95% "
         "confidence; each miss lowers that. A labelling can equal every worked example it was written from and still be wrong "
         "on other inputs: in Ep114 a program reproduced its worked examples while 13 of 19 of its checked labels were wrong.",
         "Ep114 live_labelling_check.log; capacity record section 3", "kept-back answers must be a fair sample of the real inputs"),
    Fact("reading_vs_program", ("label_review", "user_check", "holdout_amount"),
         "On one throwaway draw the same core reading each input got 100 of 100 right where its program got 18 of 100; on "
         "another task a program that matched its worked examples scored 13 of 19 on checked labels while reading scored 25 of 25.",
         "Ep114 live_labelling_check.log", "two tasks; reading costs a model call per input, the observed costs are shown"),
    Fact("refusal_evidence", ("refusal_check",),
         "In earlier runs every refused hard or impossible task had at most 1 of its checked labels right; a program that matched "
         "its worked examples scored 13 of 19 on checked labels on another task where reading scored 25 of 25.",
         "Ep99-Ep114 records (core-data-research-record.md section 7)", "few impossible tasks; says nothing about tasks it has not seen"),
    Fact("singletons", ("case_check",),
         "The share of cases not yet seen can be estimated by the number of cases hit exactly once divided by the number of "
         "real inputs sorted (Good-Turing). It rises when the user's real inputs hold many cases that appear once.",
         "Good-Turing frequency estimation", "assumes the inputs are a fair draw of the user's real ones"),
)

_BY_KIND: dict = {}
for _f in FACTS:
    for _k in _f.kinds:
        _BY_KIND.setdefault(_k, []).append(_f)


def block(kind: str) -> str:
    """The facts of a decision kind, each with its source and limits ("" when off or none)."""
    if not ACTIVE or kind not in _BY_KIND:
        return ""
    rows = [f"- {f.text} (source: {f.source}; limits: {f.limits})" for f in _BY_KIND[kind]]
    return "\nMeasured facts (what was observed; the choice is yours):\n" + "\n".join(rows) + "\n"


def ids(kind: str) -> list[str]:
    return [f.id for f in _BY_KIND.get(kind, [])]
