"""A SIMULATED user for the sandboxed core: answers only from the task generator's own draws, never sees the core's work,
never judges. Every request it gives, and every held-out request the gate draws, goes into one `taken` set, so what the
core is given and what it is tested on never overlap.
"""
from __future__ import annotations

import random

from organism.eval.task_spec import Task, draw_correct, draw_refuse

MOST_PER_ASK = 5000
RESERVE_REFUSE = 120          # must-refuse requests kept from the core for the gate, should fresh ones run out


class SimulatedUser:
    IS_SIMULATION = True

    def __init__(self, task: Task, seed: str):
        self.task = task
        self.taken: set = set()
        self.truth: dict = {}
        self._rng = random.Random(f"{seed}:{task.name}:user")
        self.counts = {"examples": 0, "inputs": 0, "answers": 0, "refusals": 0, "questions": 0}
        # drawn before anything is given out, so the core can never receive one of these
        reserve = random.Random(f"{seed}:{task.name}:reserve")
        self._reserve = [q for _g, q in draw_refuse(task, RESERVE_REFUSE, reserve, self.taken)]

    def _correct(self, n: int) -> list:
        out = []
        for _ in range(min(max(n, 0), MOST_PER_ASK)):
            try:
                out += draw_correct(self.task, 1, self._rng, self.taken)
            except RuntimeError:        # the task has no further different request
                break
        self.truth.update(out)
        return out

    def examples(self, n: int) -> list:
        out = self._correct(n)
        self.counts["examples"] += len(out)
        return out

    def inputs(self, n: int) -> list:
        out = [q for q, _a in self._correct(n)]
        self.counts["inputs"] += len(out)
        return out

    def answers(self, inputs: list) -> list:
        """(input, answer) for the inputs the user knows: those it gave. It cannot answer a request someone else made up."""
        out = [(q, self.truth[q]) for q in inputs if q in self.truth][:MOST_PER_ASK]
        self.counts["answers"] += len(out)
        return out

    def refusals(self, n: int) -> list:
        out = []
        for _ in range(min(max(n, 0), MOST_PER_ASK)):
            try:
                out += [q for _g, q in draw_refuse(self.task, 1, self._rng, self.taken)] if len(out) % 3 == 0 else \
                    [self._one_refusal(len(out) % 3)]
            except RuntimeError:
                break
        self.counts["refusals"] += len(out)
        return out

    def _one_refusal(self, group: int) -> str:
        from organism.eval.task_spec import REFUSE_GROUPS

        for _ in range(200):
            q = self.task.refuse(self._rng, REFUSE_GROUPS[group])
            if q not in self.taken:
                self.taken.add(q)
                return q
        raise RuntimeError("no further different request")

    # ---- the gate's side: fresh held-out requests
    def held_out(self, seed: str, n_correct: int, n_refuse: int) -> tuple:
        rng = random.Random(f"{seed}:{self.task.name}:held-out")
        correct = draw_correct(self.task, n_correct, rng, self.taken)
        try:
            refuse = [q for _g, q in draw_refuse(self.task, n_refuse, rng, self.taken)]
        except RuntimeError:        # the task has no further different request to refuse: from the reserve the core never got
            refuse = rng.sample(self._reserve, n_refuse)
        return correct, refuse
