from organism.core.frozen_core import AmplifyResult, Example
from organism.loop.amplifier import amplify_with_confirmation


class FakeCore:
    """Stub in place of FrozenCore -- amplifier.py should only ever call
    .amplify(), so this avoids loading the real 1.5B model in a unit test."""

    def __init__(self, results):
        self.results = list(results)
        self.calls: list[str | None] = []

    def amplify(self, seed_examples, n_target, batch_size=20, rule_override=None, field_schema=None):
        self.calls.append(rule_override)
        return self.results.pop(0)


def make_result(rule: str = "r") -> AmplifyResult:
    examples = [Example(query="a", answer="b")]
    return AmplifyResult(
        rule=rule, examples=examples, n_requested=1, n_generated=1, n_survived=1,
        survival_rate=1.0,
    )


def test_amplify_with_confirmation_accepts_first_try(monkeypatch):
    core = FakeCore([make_result(rule="first rule")])
    monkeypatch.setattr(
        "organism.loop.amplifier.elicitation.confirm_amplified_rule", lambda r: True
    )
    outcome = amplify_with_confirmation(core, seed_examples=[Example("q", "a")], n_target=5)
    assert outcome.confirmed is True
    assert outcome.attempts == 1
    assert outcome.result.rule == "first rule"
    assert core.calls == [None]


def test_amplify_with_confirmation_retries_with_correction(monkeypatch):
    core = FakeCore([make_result(rule="wrong rule"), make_result(rule="corrected rule")])
    confirms = iter([False, True])
    monkeypatch.setattr(
        "organism.loop.amplifier.elicitation.confirm_amplified_rule", lambda r: next(confirms)
    )
    monkeypatch.setattr(
        "organism.loop.amplifier.elicitation.collect_rule_correction", lambda: "the real rule"
    )
    outcome = amplify_with_confirmation(core, seed_examples=[Example("q", "a")], n_target=5)
    assert outcome.confirmed is True
    assert outcome.attempts == 2
    assert outcome.result.rule == "corrected rule"
    assert core.calls == [None, "the real rule"]


def test_amplify_with_confirmation_fails_gracefully_after_two_rejections(monkeypatch):
    core = FakeCore([make_result(), make_result()])
    monkeypatch.setattr(
        "organism.loop.amplifier.elicitation.confirm_amplified_rule", lambda r: False
    )
    monkeypatch.setattr(
        "organism.loop.amplifier.elicitation.collect_rule_correction", lambda: "still wrong"
    )
    outcome = amplify_with_confirmation(core, seed_examples=[Example("q", "a")], n_target=5)
    assert outcome.confirmed is False
    assert outcome.result is None
    assert outcome.attempts == 2
