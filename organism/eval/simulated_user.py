"""A SIMULATION of the user for the case stage, for offline gates and measured runs. It is not a person and not a judge.

What it is. The company-task generators already stand in for the user (organism/eval/company_tasks.py): they produce requests
with the exact answer the user would give, and requests that must be refused. This class lets the case stage ask that
stand-in the stage's questions. It answers ONLY from the generator's own draws and answers:
  * `real_inputs(n)`: the next n of the generator's requests, without answers;
  * `answers(inputs)`: the generator's answer to a request it drew (it cannot answer a request it did not draw, so the core's
    own written inputs are never asked of it: `can_answer` says no);
  * `example_for(category, case)`: a request of the generator's whose answer or text shares words with the case the core
    wrote (see `match` below), with the generator's answer; None when nothing shares a word ("the user cannot give one");
  * refusal cases: a refusal request of the generator's group that the case's words name, no answer;
  * `answer_question`: always None (a generator has no opinion on a free-text question).
It never sees the core's reasoning, only what the core asks for. It never scores or checks anything. It never touches the
held-out sets (the registration test's blocks) or the certification and audit sets: every refusal request it draws is taken
from outside them.

How a case is matched (a harness choice, listed in the pre-registration): lower-case words of the case text without
stop words; for every candidate request, 2 points per word that is in its answer and 1 per word in its text; the best
score above 0 wins, ties go to the earliest in the generator's stream. A case that says "not X" or "non-X", where X is a word of
the generator's answers, is matched only with requests whose answer does not hold X (dev replay run 3: a case "not missed" was
given a "missed" request, so the core could not be shown any other answer). This matching is only the simulator's way of
"knowing" which request fits which words; a person does not need it.
"""
from __future__ import annotations

import random
import re

IS_SIMULATION = True
NOTE = ("simulated user: answers only from the task generator's own requests and answers; never sees the core's reasoning; "
        "does not judge")
STOP = {"a", "an", "the", "of", "for", "to", "in", "on", "and", "or", "with", "is", "are", "that", "this", "as", "by", "it",
        "its", "from", "at", "case", "input", "inputs", "request", "requests", "message", "messages", "cell", "label", "form",
        "kind", "when", "where", "no", "not", "any", "all", "one", "each", "every", "type", "types", "value", "values"}
GROUP_WORDS = {"scope": ("scope", "unrelated", "irrelevant", "off-topic", "topic", "outside"),
               "malformed": ("malformed", "invalid", "incomplete", "unclear", "vague", "missing", "garbled", "empty", "broken"),
               "operation": ("operation", "other", "different", "another", "status", "close", "cancel", "report", "thanks")}
CANDIDATES = 800          # requests of the stream considered for an example of a case
_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in STOP and len(w) > 1}


SIMULATED_FIRST = 3            # what this simulated user gives with a task
SIMULATED_MOST_REFUSALS = 200  # what it will write for one ask

class SimulatedUser:
    IS_SIMULATION = True
    NOTE = NOTE

    def __init__(self, task, d: dict, held_out: set, tag: str = "sim"):
        """`d["inputs"]` and `d["truth"]` are the generator's own stream and answers (disjoint from the held-out blocks);
        `held_out` holds every request of those blocks, which a refusal request must not equal."""
        self.task, self.truth = task, dict(d["truth"])
        self.stream = [q for q in d["inputs"]]
        self.used: set = set()
        self.held_out = set(held_out)
        self.rng = random.Random(f"{tag}:{task.name}:simulated-user")
        self.refused: list = []
        self.log: list = []

    # ---- the interface
    def real_inputs(self, n: int) -> list:
        out = [q for q in self.stream if q not in self.used][:n]
        self.used.update(out)
        self.log.append({"ask": "real_inputs", "n": n, "gave": len(out)})
        return out

    def initial_examples(self, n=None) -> list:
        """What a user gives with the task: n requests and their answers, from the generator's stream (None = the
        simulation's own number, SIMULATED_FIRST; a real user has no limit)."""
        qs = self.real_inputs(SIMULATED_FIRST if n is None else n)
        return [(q, self.truth[q]) for q in qs]

    def answers(self, inputs: list) -> list:
        return [self.truth[q] for q in inputs]

    def can_answer(self, query: str) -> bool:
        return query in self.truth

    def answer_question(self, text: str):
        self.log.append({"ask": "question", "text": text[:80], "gave": None})
        return None

    def _group(self, text: str):
        w = words(text)
        scored = [(len(w & set(ws)), g) for g, ws in GROUP_WORDS.items()]
        best = max(scored)
        return best[1] if best[0] else None

    def _refusal(self, group: str) -> str:
        for _ in range(200):
            q = self.task.refuse(self.rng, group)
            if q not in self.held_out and q not in self.refused:
                self.refused.append(q)
                return q
        return self.task.refuse(self.rng, group)

    def example_for(self, category: str, case_text: str):
        from organism.loop import cases as cs

        if any(w in category.lower() for w in cs.REFUSAL_WORDS):
            group = self._group(f"{category} {case_text}")
            if group is None:
                self.log.append({"ask": "example_for", "case": case_text, "gave": None})
                return None
            q = self._refusal(group)
            self.log.append({"ask": "example_for", "case": case_text, "gave": q, "group": group})
            return (q, "")
        w = words(case_text)
        pool = [x for x in self.stream[:CANDIDATES] if x not in self.used]
        negated = set(re.findall(r"\b(?:not|non)[\s-]+([a-z0-9']+)", case_text.lower()))
        negated &= set().union(*(words(self.truth[q]) for q in pool)) if pool else set()
        if negated:
            w -= negated
            pool = [q for q in pool if not negated & words(self.truth[q])]
        best, best_q = (-1, None) if negated else (0, None)
        for q in pool:
            score = 2 * len(w & words(self.truth[q])) + len(w & words(q))
            if score > best:
                best, best_q = score, q
        if best_q is None:
            self.log.append({"ask": "example_for", "case": case_text, "gave": None})
            return None
        self.used.add(best_q)
        self.log.append({"ask": "example_for", "case": case_text, "gave": best_q, "score": best})
        return (best_q, self.truth[best_q])

    def refusal_examples(self, n: int) -> list:
        groups = list(GROUP_WORDS)
        out = [self._refusal(groups[i % len(groups)]) for i in range(min(n, SIMULATED_MOST_REFUSALS))]
        self.log.append({"ask": "refusal_examples", "n": n, "gave": len(out)})
        return out
