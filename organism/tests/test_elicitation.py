import typer

from organism.core.frozen_core import AmplifyResult, Example
from organism.loop.elicitation import (
    collect_rule_correction,
    collect_seed_examples,
    collect_skill_name,
    confirm_amplified_rule,
)


def test_collect_seed_examples_stops_at_done(monkeypatch):
    inputs = iter(["hello", "HELLO", "world", "WORLD", "test", "TEST", "done"])
    monkeypatch.setattr(typer, "prompt", lambda *a, **k: next(inputs))
    examples = collect_seed_examples(min_k=3)
    assert examples == [
        Example(query="hello", answer="HELLO"),
        Example(query="world", answer="WORLD"),
        Example(query="test", answer="TEST"),
    ]


def test_collect_seed_examples_enforces_minimum(monkeypatch):
    inputs = iter(
        [
            "hello",
            "HELLO",
            "done",  # too few -- must be rejected and re-prompted
            "world",
            "WORLD",
            "test",
            "TEST",
            "done",
        ]
    )
    monkeypatch.setattr(typer, "prompt", lambda *a, **k: next(inputs))
    examples = collect_seed_examples(min_k=3)
    assert len(examples) == 3


def test_confirm_amplified_rule_shows_sample_and_returns_bool(monkeypatch, capsys):
    result = AmplifyResult(
        rule="uppercase the input",
        examples=[Example(query="a", answer="A"), Example(query="b", answer="B")],
        n_requested=2,
        n_generated=2,
        n_survived=2,
        survival_rate=1.0,
    )
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: True)
    assert confirm_amplified_rule(result) is True
    captured = capsys.readouterr()
    assert "uppercase the input" in captured.out


def test_confirm_amplified_rule_rejects_on_no(monkeypatch):
    result = AmplifyResult(
        rule="some rule",
        examples=[Example(query="a", answer="A")],
        n_requested=1,
        n_generated=1,
        n_survived=1,
        survival_rate=1.0,
    )
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: False)
    assert confirm_amplified_rule(result) is False


def test_collect_rule_correction_returns_input(monkeypatch):
    monkeypatch.setattr(
        typer, "prompt", lambda *a, **k: "actually it should uppercase only vowels"
    )
    assert collect_rule_correction() == "actually it should uppercase only vowels"


def test_collect_skill_name_returns_input(monkeypatch):
    monkeypatch.setattr(typer, "prompt", lambda *a, **k: "date_format")
    assert collect_skill_name() == "date_format"
