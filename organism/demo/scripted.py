"""A scripted stand-in for the core, for trying the page and proving the plumbing on a CPU (never a claim about a model).

It sends the same steps for every task: look, ask the user for more examples and requests to refuse, build the training file,
train, check, submit. Everything else in the chat (the sandbox, the training, the gate, the organ's answers) is the real code.
Its card is the user's description and the example requests, and its routing says YES when the request shares a word of four letters with the card.
"""
from __future__ import annotations

import re

EXAMPLES, REFUSALS, EPOCHS, PARAMS = 1200, 300, 25, 1_000_000


def steps(examples: int = EXAMPLES, refusals: int = REFUSALS, epochs: int = EPOCHS, params: int = PARAMS) -> list:
    return [
        "Let me look at what I was given.\nRUN ls -R && head -3 data/task_examples.jsonl",
        f"I need more answered examples.\nASK EXAMPLES {examples}",
        f"And more requests that must be refused.\nASK REFUSALS {refusals}",
        "RUN python prep.py --answered data/task_examples.jsonl data/user_examples_*.jsonl --refuse data/task_refusals.jsonl "
        "data/user_refusals_*.jsonl --keep-back 100 --keep-back-refuse 50",
        f"RUN python train.py --data data/train.jsonl --out organ --params {params} --epochs {epochs} --minutes 30",
        "RUN python gatecheck.py organ --correct data/kept.jsonl --refuse data/kept_refuse.jsonl",
        "SUBMIT organ",
        "GIVEUP the scripted organ did not pass",
    ]


def words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())}


class ScriptedCore:
    def __init__(self, plan: list = None):
        self.plan = list(plan if plan is not None else steps())
        self._left = list(self.plan)

    def chat(self, messages, max_new_tokens, temperature):
        if len(messages) <= 2:                   # a new task starts: its script starts over
            self._left = list(self.plan)
        return self._left.pop(0) if self._left else "GIVEUP the script has no further step"

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=256):
        return [self._one(p) for p in prompts]

    def _one(self, prompt: str) -> str:
        if "Reply with one word: YES or NO." in prompt:
            card = prompt.split("registered with this card:\n", 1)[1].split("\n\nA new request arrives:", 1)[0]
            request = prompt.split("A new request arrives:\n", 1)[1].split("\n\nIs this request", 1)[0]
            return "YES" if words(card) & words(request) else "NO"
        if "Write the organ's card" in prompt:
            description, examples = prompt.split("The user described the task as:\n", 1)[1].split("\n\nSome requests", 1)
            return description + " Requests like: " + " | ".join(re.findall(r"^request: (.*)$", examples, re.M))
        return "ready"

    def count_tokens(self, text):
        return len(text) // 3
