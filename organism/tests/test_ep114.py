"""Ep114: the labelling-method choice, a program not scored on the answers it was written from, resource facts on every
decision, riding out HTTP 429 and the run's configuration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from organism.core.frozen_core import Example, FrozenCore
from organism.loop.decide import Decider
from organism.loop.input_supply import InputSupply
from organism.loop.label_review import LabelReview, read_calls

SEEDS = [Example("call Ann", "who=Ann"), Example("call Bob", "who=Bob")]


class _Core(FrozenCore):
    """Real amplify() and validators; scripted text."""

    def __init__(self, supply):
        self.amplify_input_supply, self.parallel_batches, self.sent = supply, 1, []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.sent.append(prompt)
        if "def transform" in prompt or "Write the `transform`" in prompt:
            return "```python\ndef transform(q):\n    return 'who=' + q.split()[-1]\n```"
        return "rule"

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        self.sent += prompts_
        return ["who=Cy" for _ in prompts_]


def test_the_core_reading_each_input_writes_no_program():
    supply = InputSupply(["call Cy", "call Dee"])
    core = _Core(supply)
    by_program = core.amplify(SEEDS, n_target=2)
    assert by_program.mode == "code" and [e.answer for e in by_program.examples] == ["who=Cy", "who=Dee"]
    supply.method, core.sent = "direct", []
    read = core.amplify(SEEDS, n_target=2)
    assert read.mode == "direct" and supply.fn is None and not any("Write the `transform`" in p for p in core.sent)


def _review(supply, choose):
    r = LabelReview(SEEDS, supply, lambda qs: ["who=x" for _ in qs], Decider(), {}, tag="t")
    r.choose_method = choose
    return r


def test_the_menu_offers_both_methods_only_when_asked_to():
    supply = InputSupply(["call Cy"])
    supply.calls.append({"mode": "code", "fresh": True, "labeled": [["call Cy", "who=Cy", True]]})
    assert [a for a, _ in _review(supply, False).menu([])] == ["check", "relabel", "strict", "stop"]
    assert [a for a, _ in _review(supply, True).menu([])] == ["check", "relabel", "read", "strict", "stop"]
    assert read_calls(_Core(supply), SEEDS) in (1, 2)


def test_a_program_is_not_scored_on_the_answers_it_was_written_from():
    supply = InputSupply(["call Cy", "call Dee"])
    core = _Core(supply)
    r = _review(supply, True)
    supply.fn = lambda q: "right"
    supply.calls.append({"mode": "code", "fresh": True, "labeled": []})
    r.checks.append({"query": "call Cy", "label": "who=unknown", "accepted": True, "answer": "right", "labels_set": 0})
    text = "\n".join(r.method_check(core, "rule"))
    assert "no answer the user has given so far tests your current program" in text and "1 inputs the user" in text
    assert r.evidence_lines() == ["inputs the user has given the correct answer for: 1"]
    r.checks.append({"query": "call Dee", "label": "wrong", "accepted": True, "answer": "right", "labels_set": 1})
    text = "\n".join(r.method_check(core, "rule") if r._method is None else [])
    r._method = None
    text = "\n".join(r.method_check(core, "rule"))
    assert "equal to the user's answer for 0 of 1" in text and 'it gives "wrong"' in text


def test_every_decision_carries_the_facts():
    core = _Core(InputSupply([]))
    core.generate_many = lambda ps, temperature=0.0, max_new_tokens=4: (core.sent.extend(ps), ["A"] * len(ps))[1]
    d = Decider()
    d.facts_fn = lambda: "\nFACT 7\n"
    d.menu(core, "k", "pick:\n{options}\n", [("x", "do x")], None, 1, {})
    assert "FACT 7" in core.sent[-1]


def test_the_stated_time_is_the_enforced_time():
    import lifecycle_ep106_run as k106
    import lifecycle_ep114_run as k114
    from lifecycle_ep85_7b_run import Progress

    assert k114.TASK_TIME_S == 9000 and k114.LEARN_ID == 340
    assert 240 + 2 * (k114.TASK_TIME_S + 25 * 60 + 60 * 60) < k106.HARD_END_S
    p = Progress.__new__(Progress)
    p.cell_t0, p.deadline = 1000.0, 1000.0 + 9000
    assert k114.time_line(p, now=1600.0).startswith("time for this task: 150 minutes in all, 10 used, 140 left.")
    p.deadline = None
    assert k114.time_line(p) == ""
