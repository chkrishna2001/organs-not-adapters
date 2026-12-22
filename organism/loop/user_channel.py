"""The user side of the case stage: a real user at a terminal (the Phase 5 demo can implement the same five methods behind
its UI). `case_stage.UserChannel` is the interface; a simulated user for tests and measured runs is
`organism/eval/simulated_user.py` and says what it is.

The person types everything: code adds no example, no answer and no default.
"""
from __future__ import annotations

from typing import Callable, Optional

from organism.loop import cases as cs

IS_SIMULATION = False
SKIP_WORDS = ("", "skip")
NA_WORDS = ("n/a", "na", "not applicable")


class ConsoleUser:
    """Asks the person on the terminal. `input_fn` and `print_fn` are replaceable (a UI, a test)."""

    IS_SIMULATION = False

    def __init__(self, input_fn: Callable[[str], str] = input, print_fn: Callable[[str], None] = print):
        self.input_fn, self.print_fn = input_fn, print_fn
        self.log: list = []

    def _ask(self, text: str) -> str:
        self.print_fn(text)
        return self.input_fn("> ").strip()

    def example_for(self, category: str, case_text: str) -> object:
        refusal = any(w in category.lower() for w in cs.REFUSAL_WORDS)
        what = "a request the organ should refuse" if refusal else "an example (the input, then the exact output you want)"
        q = self._ask(f"The core asks for {what} for this case - [{category}] {case_text}\n"
                      "Type the input, or 'n/a' if this case does not apply, or press Enter to skip.")
        if q.lower() in NA_WORDS:
            return "NA"
        if q.lower() in SKIP_WORDS:
            return None
        pairs = []
        while q:                                    # as many as the person likes
            pairs.append((q, "" if refusal else self._ask("The exact output you want for that input:")))
            q = self._ask("Another input of this case (Enter to go on):")
        self.log.append(("example_for", case_text))
        return pairs[0] if len(pairs) == 1 else pairs

    def _lines(self, text: str, n: int) -> list:
        self.print_fn(f"{text} (the core asks for {n}; give as many as you like, one per line; an empty line ends)")
        out = []
        while True:
            line = self.input_fn("> ").strip()
            if not line:
                break
            out.append(line)
        return out

    def initial_examples(self, n: Optional[int] = None) -> list:
        """The examples the person gives with the task: pairs typed in, an empty input line ends."""
        out = []
        self.print_fn("Give examples of what you want, as many as you like: the input, then the exact output. An empty input ends.")
        while n is None or len(out) < n:
            q = self.input_fn("input> ").strip()
            if not q:
                break
            out.append((q, self.input_fn("output> ").strip()))
        return out

    def real_inputs(self, n: int) -> list:
        return self._lines("The core asks for real inputs from your own work, without answers", n)

    def refusal_examples(self, n: int) -> list:
        return self._lines("The core asks for requests the organ should refuse", n)

    def answers(self, inputs: list) -> list:
        return [self._ask(f"The exact answer you want for: {q}") for q in inputs]

    def answer_question(self, text: str) -> Optional[str]:
        a = self._ask(f"The core asks: {text}\nYour answer (Enter to skip):")
        return a or None

    def can_answer(self, query: str) -> bool:
        return True
