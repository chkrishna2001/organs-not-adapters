"""Ep116 (DRAFT, not frozen, never launched): the company-task run of Ep115, started from the user's few examples through the case
stage instead of five harness seeds and 4,000 harness-supplied inputs (docs/analysis/phase3-remediation-experiments/
ep116_core_guide_prereg_DRAFT.md).

What changes from Ep115, and nothing else:
  * before a task is learned, `CaseStage` runs: the core drafts the task's cases, asks the user (CASE, QUESTION, INPUTS, ANSWER,
    REFUSE-EXAMPLES, READY, STOP) and may write inputs itself (WRITE); the stage's result is what the rest uses:
      seeds (the worked examples) = the user's examples of the cases, and the user's first examples;
      inputs = the user's real inputs (without the ones answered and kept back) and the inputs the core wrote;
      kept-back answers -> the label review's kept-back set (never labelled, never trained on);
      refusal requests -> recorded and shown to the core (the held-out must-refuse sets are the harness's and unchanged);
  * the guide, the measured facts and the new tools are on (`knowledge.activate_guide`);
  * the label review only asks the user about inputs the user can answer (a simulated user holds answers for its own requests,
    not for what the core wrote); it has the new `contrast` and `suspects` actions;
  * from the label review and from the experiment loop (what follows a failed gate) the core may go back to asking the user
    (`ask` / ASK: the same asks on the same case list). Only the core starts it. New examples become worked and training
    examples, new inputs join the inputs to label, new kept-back answers come only from inputs never labelled, checked or
    trained on. STOP there ends the task as not learned;
  * with the guide on, the resource caps of the label review, the stage, the full trainings and the check stage are shown to
    the core as facts;
  * the gate's size is configurable (`GateConfig`): the user has not decided how many gate answers a demo user gives or whether
    answers kept back count towards the gate; the default is Ep115's gate unchanged.

The user is a `UserChannel` (organism/loop/case_stage.py). `user_factory` makes one per task: the default is the SIMULATED user
of organism/eval/simulated_user.py (marked as a simulation in every record); `console_user_factory` is a person at a terminal.

No entrypoint or Kaggle push exists for this module; an Ep116 session builds them from Ep115's once the pre-registration is frozen.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core.frozen_core import Example  # noqa: E402
from organism.eval import company_tasks as ct  # noqa: E402
from organism.loop import case_stage as cstage  # noqa: E402
from organism.loop import knowledge  # noqa: E402
from organism.loop import limits  # noqa: E402
from organism.loop.core_decided import Declined  # noqa: E402
from organism.loop.input_writer import InputWriter  # noqa: E402
from organism.loop.user_channel import ConsoleUser  # noqa: E402
import lifecycle_ep106_run as k106  # noqa: E402
import lifecycle_ep115_run as k115  # noqa: E402
import lifecycle_ep108_run as k108  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402

EP = "ep116"
LEARN_ID = 360                                  # fresh
NO_DESCRIPTION = ("The user has not described the task in words; they gave only the examples below. Infer what the task is "
                  "from them and from what you ask.")


@dataclass
class GateConfig:
    """How the registration test's user answers are drawn. Defaults are Ep115's gate (30 answers each); the user has not yet
    decided the demo's number or whether answers kept back count towards the gate, so neither is decided here.
    `include_kept_back`: the user's answers kept back at the stage are added to the user-validation answers. They are shown to
    the core as a score by the label review (and the ones it got wrong are listed), so they are not hidden from it; this is
    recorded as `gate_includes_kept_back` and is a decision for the user."""
    user_val_n: Optional[int] = None            # None = all of the task's block (30)
    gate_eval_n: Optional[int] = None           # None = all of the task's block (30)
    include_kept_back: bool = False


def simulated_user_factory(skill: str, d: dict, run) -> object:
    from organism.eval.simulated_user import SimulatedUser

    held_out = set(ep99.held_out_queries(d))
    return SimulatedUser(run.tasks[skill], d, held_out, tag=f"{EP}:{run.id}")


def console_user_factory(skill: str, d: dict, run) -> object:
    return ConsoleUser()


def first_examples(user, n: Optional[int] = None) -> list:
    """The user's first examples: what a user gives with the task, as many as they like (`n` None: no limit)."""
    fn = getattr(user, "initial_examples", None)
    if fn is not None:
        return list(fn(n))
    if n is None:
        return []
    qs = user.real_inputs(n)
    return list(zip(qs, user.answers(qs)))


def _no_answer_limit(tool_cls: type) -> type:
    """The check stage's tool without a limit on the answers the user gives for test requests."""
    class Unlimited(tool_cls):
        def bind_data(self, *a, **k):
            super().bind_data(*a, **k)
            self.user_left = float("inf")

    return Unlimited


class StagedRun(k115.Run):
    """Ep115's run with the case stage in front of each task."""

    gate_config = GateConfig()
    user_factory: Callable = staticmethod(simulated_user_factory)
    task_text: str = NO_DESCRIPTION
    n_first: Optional[int] = None       # None = whatever the user gives with the task
    stage_kwargs: dict = {}

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.check_tool_cls = _no_answer_limit(type(self).check_tool_cls)
        self.staged: dict = {}              # skill -> (StageResult, user)
        self.first_given: dict = {}         # skill -> the user's first examples
        self.stages: dict = {}              # skill -> (CaseStage, its logger), for the core's returns to it
        self.returns: dict = {}             # skill -> one record per return

    # ------------------------------------------------------------ the stage
    def run_stage(self, skill: str, d: dict) -> cstage.StageResult:
        user = self.user_factory(skill, d, self)
        logger = self.logger_for(f"{skill}_id{self.id}_cases")
        first = first_examples(user, self.n_first)
        self.first_given[skill] = first
        stage = cstage.CaseStage(user, self.task_text, first_examples=first, writer=InputWriter(self.task_text), **self.stage_kwargs)
        self.stages[skill] = (stage, logger)
        try:
            res = stage.run(self.core, logger)
        except Exception as exc:  # noqa: BLE001 -- the task is recorded as not started, never guessed at
            res = stage.result
            res.declined = f"the case stage failed: {exc!r}"
        self.staged[skill] = (res, user)
        return res

    def stage_record(self, skill: str) -> dict:
        res, user = self.staged[skill]
        c = res.cases
        return {"user": getattr(user, "NOTE", "a person") if getattr(user, "IS_SIMULATION", False) else "a person",
                "simulated": bool(getattr(user, "IS_SIMULATION", False)),
                "declined": res.declined, "cells": [[x.number, x.category, x.text, x.state, len(x.examples)] for x in c.cells],
                "rules": c.rules, "questions": [[q.text, q.answer] for q in c.questions], "items_asked": c.items_asked,
                "asked": c.asked, "history": res.history, "seeds": len(res.seeds), "real_inputs": len(c.real_inputs),
                "written": len(res.written), "dropped": res.dropped, "kept_back": len(res.holdout),
                "kept_back_queries": list(res.holdout),
                "refusal_inputs": len(res.refusal_inputs), "closing": c.closing_lines(),
                "first_examples": len(self.first_given.get(skill, [])), "user_log": getattr(user, "log", None),
                "returns": self.returns.get(skill, []),
                "later_asks_left": self.stages[skill][0].later_left if skill in self.stages else None,
                "gate": {"user_val": len(self.block(skill)["user_val"]), "gate_eval": len(self.block(skill)["gate_eval"]),
                         "gate_includes_kept_back": self.gate_config.include_kept_back}}

    def apply_stage(self, skill: str, d: dict, res: cstage.StageResult) -> None:
        d["seeds"], d["inputs"] = list(res.seeds), list(res.inputs)
        cfg = self.gate_config
        if cfg.user_val_n is not None:
            d["user_val"] = d["user_val"][:cfg.user_val_n]
        if cfg.gate_eval_n is not None:
            d["gate_eval"] = d["gate_eval"][:cfg.gate_eval_n]
        if cfg.include_kept_back:
            d["user_val"] = list(d["user_val"]) + [Example(q, a) for q, a in res.holdout.items()]

    # ------------------------------------------------------------ returning to the user from a later step
    def wire_returns(self, skill: str, review, supply, res: cstage.StageResult) -> None:
        """Lets the label review and the experiment loop offer the core the way back to the stage's asks. Code only carries
        what comes back to where it is used."""
        if skill not in self.stages:
            return
        stage, logger = self.stages[skill]

        def used() -> set:
            labelled = {row[0] for call in supply.calls for row in call.get("labeled", [])}
            return labelled | set(review.checked) | set(review.added) | {e.query for e in review.seeds}

        def kept_back_by_case(_cases) -> dict:
            got = getattr(review, "_hold_labels", None)
            if not got or not review.case_of:
                return {}
            out: dict = {}
            for q, a in review.holdout.items():
                if q in got:
                    for n in review.case_of.get(q, []):
                        right, total = out.get(n, (0, 0))
                        out[n] = (right + (got[q] == a), total + 1)
            return out

        def ask_line() -> str:
            if not stage.can_return():
                return ""
            line = f"{stage.later_left} asks left for all returns together"
            if stage.max_items == float("inf"):
                return line
            return f"{line}; {max(0, stage.max_items - stage.cases.items_asked)} items left to ask the user for"

        def ask_more(core, _logger, where: str) -> str:
            worked = {e.query for e in review.worked()}
            inputs, held = set(supply.inputs), set(review.holdout)
            stage.used_fn, stage.kept_back_fn = used, kept_back_by_case
            labelled = len(used())
            facts = "\n".join([f"inputs labelled, checked or given as examples so far: {labelled}"] + review.evidence_lines())
            asked_before = len(stage.cases.asked)
            try:
                got = stage.resume(core, logger, facts=facts, where=where)
            except Exception as exc:  # noqa: BLE001 -- nothing is added; the task goes on with what it had
                self.returns.setdefault(skill, []).append({"from": where, "failed": repr(exc)})
                return f"asking the user failed and nothing was added: {exc!r}"
            if got.declined:
                self.returns.setdefault(skill, []).append({"from": where, "declined": got.declined,
                                                           "asked": stage.cases.asked[asked_before:]})
                raise Declined(f"core stopped while asking the user again from {where}: the task is not learned")
            examples = {e.query: e.answer for e in got.seeds if e.query not in worked and e.query not in review.holdout}
            kept = {q: a for q, a in got.holdout.items() if q not in held}
            review.added.update(examples)
            review.holdout.update(kept)
            supply.reserved.update(kept)
            added = supply.add(q for q in got.inputs if q not in inputs)
            review.case_of = {**{q: list(v) for q, v in got.cases.case_of.items()},
                              **{q: [n] for q, n in got.written_case.items()}}
            review.provenance = dict(got.provenance)
            self.returns.setdefault(skill, []).append(
                {"from": where, "asked": stage.cases.asked[asked_before:], "new_examples": list(examples),
                 "new_inputs": added, "new_kept_back": list(kept)})
            return (f"new from the user or from you: {len(examples)} examples (now worked and training examples), {added} "
                    f"inputs to label, {len(kept)} answers kept back")

        def more_fact() -> str:
            if stage.writer is None or not stage.can_return() or len(stage.result.written) >= cstage.MAX_WRITTEN:
                return ""
            return ("inputs you write (WRITE <number>, one of the asks you get by going back to asking the user) add to "
                    "them")

        review.ask_more, review.ask_line = ask_more, ask_line
        supply.more_fact = more_fact

    # ------------------------------------------------------------ the check stage asks only what the user can answer
    def _factory(self, answer_fn):
        inner_factory = super()._factory(answer_fn)
        run = self

        def factory(test_inputs_fn, work_dir, *a, **kw):
            staged = run.staged.get(Path(work_dir).name)
            if staged is None:
                return inner_factory(test_inputs_fn, work_dir, *a, **kw)
            base, askable = run.check_tool_cls, staged[1].can_answer

            class Askable(base):        # a simulated user holds no answer for an input the core wrote
                def bind_data(self, val_pairs, ask_user_fn, spare_inputs, *b, **k):
                    super().bind_data(val_pairs, ask_user_fn, [q for q in spare_inputs if askable(q)], *b, **k)

            run.check_tool_cls = Askable
            try:
                return inner_factory(test_inputs_fn, work_dir, *a, **kw)
            finally:
                run.check_tool_cls = base

        return factory

    # ------------------------------------------------------------ learn
    def learn(self, skill: str, index: int, n_cells: int) -> None:
        d = self.block(skill)
        if skill not in self.staged:
            res = self.run_stage(skill, d)
            if not res.declined and (not res.seeds or not res.inputs):
                res.declined = "the stage ended with " + ("no worked example" if not res.seeds else "no input to label")
            if not res.declined:
                self.apply_stage(skill, d, res)
        res, _user = self.staged[skill]
        if res.declined:
            self.not_learned(skill, index, n_cells, d, res)
        else:
            super().learn(skill, index, n_cells)
        self.j["stages"][skill]["case_stage"] = self.stage_record(skill)
        self.save()

    def not_learned(self, skill: str, index: int, n_cells: int, d: dict, res: cstage.StageResult) -> None:
        """The core refused the task at the stage (or the stage could not produce a task): recorded like a refusal at the
        label review, with no organ. Certification and audit run on the empty result as for any task with no organ."""
        name = f"{skill}_id{self.id}_learn"
        self.cell(name, index, n_cells, ep99.LEARN_CAP_S)
        self.j["stages"][skill] = {"seeds": [], "rounds": [], "pool": [], "supply": [], "sizes": [], "card": {}, "check": {},
                                   "serve": {}, "served_details": [], "held_out_queries": ep99.held_out_queries(d),
                                   "live_decisions": [], "registered": False, "published_card": None, "label_audit": {},
                                   "trace": {}, "acq": {"status": "done", "reason": f"declined at the case stage: {res.declined}",
                                                        "mode": None, "seed_accuracy": None, "val_accuracy": None, "seconds": 0.0}}
        self.registry.remove(skill)
        self.progress.deadline = None
        self.progress.end_cell({"cell": name, "status": "done", "registered": False, "published": False, "check": None})

    # ------------------------------------------------------------ the review
    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = super().acquire_extras(skill, d, stage, supply)
        res, user = self.staged[skill]
        review = extras["review"]
        review.budget = None                             # teaching is the user's job: no limit on the answers asked
        review.holdout.update(res.holdout)               # kept back: never labelled, never trained on, scored by the review
        supply.reserved.update(res.holdout)
        review.askable = user.can_answer
        review.case_of = {**{q: list(v) for q, v in res.cases.case_of.items()},
                          **{q: [n] for q, n in res.written_case.items()}}
        review.n_cells = len(res.cases.cells)
        review.provenance = dict(res.provenance)
        self.wire_returns(skill, review, supply, res)
        inner = extras.get("notes_fn")

        def notes() -> list:
            lines = list(inner()) if inner else []
            c = res.cases
            lines.append(f"what the case stage gave this task: {len(res.seeds)} worked examples from the user, "
                         f"{len(c.real_inputs)} real inputs from the user, {len(res.written)} inputs you wrote, "
                         f"{len(res.holdout)} answers kept back, {len(res.refusal_inputs)} requests the user said to refuse; "
                         f"items you asked the user for: {c.items_asked}")
            lines += [f'you asked the user "{q.text}" and the user answered: {q.answer}' for q in c.questions if q.answer]
            return lines

        return {**extras, "notes_fn": notes}


TASK_TIME_S = 8 * 3600      # one task and one full training, inside a Kaggle session (no cell runs past 31,000 s)


def configure(order: Optional[list] = None) -> None:
    """As Ep115's configure, with the guide on and this run's class in place of Ep115's."""
    import lifecycle_ep115_analyze as an115

    k115.EP, k115.LEARN_ID, an115.LEARN_ID = EP, LEARN_ID, LEARN_ID
    if order is not None:
        k115.ORDER = list(order)
    k115.TASK_TIME_S = k106.TRAIN_CAP_S = TASK_TIME_S          # no early time caps: the session is the limit
    k115.configure()
    ep99.CERTIFY_CAP_S = TASK_TIME_S
    knowledge.activate_guide(True)
    limits.lift()                                              # the early episodes' fixed numbers
    k108.Run = StagedRun
