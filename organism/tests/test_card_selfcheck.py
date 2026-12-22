"""Offline tests for organism/loop/card_selfcheck.py and the default-off describe_fn hooks (no model, no GPU)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from organism.core.frozen_core import Example, FrozenCore
from organism.loop import card_selfcheck as sc
from organism.loop import orchestrator

SEEDS = [Example(f"Convert 2000-01-0{i} to the Krishna calendar format", f"0{i}-01-2000") for i in range(1, 6)]


class FakeCore:
    """describe_skill gives a bad description first; the match prompt says YES only if the description
    contains the word `Krishna`. generate() (the retry) returns a description with that word."""

    def __init__(self, retry_text="Converts a date to the Krishna calendar format.", first="Rearranges the date order."):
        self.first, self.retry_text = first, retry_text
        self.generate_prompts: list[str] = []
        self.matched: list[str] = []

    def describe_skill(self, seeds):
        return self.first

    _render_seed_block = staticmethod(FrozenCore._render_seed_block)

    def _card_matches(self, query, card):
        self.matched.append(query)
        return "Krishna" in card["description"]

    def generate(self, prompt, temperature=0.0, max_new_tokens=64):
        self.generate_prompts.append(prompt)
        return "  " + self.retry_text + "\n"


def test_accepts_first_attempt_without_regenerating():
    core = FakeCore(first="Converts a date to the Krishna calendar format.")
    desc, rep = sc.describe_with_selfcheck(core, "date_format", SEEDS)
    assert rep["accepted"] and rep["flag"] is None and len(rep["attempts"]) == 1
    assert core.generate_prompts == [] and desc.startswith("Converts")
    assert core.matched == [e.query for e in SEEDS]  # every seed query judged once


def test_regenerates_with_worked_examples_then_accepts():
    core = FakeCore()
    desc, rep = sc.describe_with_selfcheck(core, "date_format", SEEDS)
    assert rep["accepted"] and len(rep["attempts"]) == 2 and rep["attempts"][0]["yes"] == 0
    assert desc == "Converts a date to the Krishna calendar format."
    prompt = core.generate_prompts[0]
    assert "Rearranges the date order." in prompt and f"{SEEDS[0].query} -> {SEEDS[0].answer}" in prompt
    assert prompt.rstrip().endswith("One-sentence description:")


def test_failure_keeps_best_attempt_and_flags():
    core = FakeCore(retry_text="Still wrong.")
    desc, rep = sc.describe_with_selfcheck(core, "date_format", SEEDS, max_attempts=3)
    assert not rep["accepted"] and rep["flag"] == "description_selfcheck_failed"
    assert len(rep["attempts"]) == 3 and rep["kept_attempt"] == 1 and desc == "Rearranges the date order."
    assert len(core.generate_prompts) == 2


def test_make_describe_fn_collects_reports():
    sink: list = []
    fn = sc.make_describe_fn(sink)
    assert fn(FakeCore(), SEEDS, "date_format").startswith("Converts")
    assert sink[0]["skill"] == "date_format" and sink[0]["accepted"]


def test_register_new_organ_hook_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(orchestrator, "Organ", lambda *a, **k: object())
    monkeypatch.setattr(orchestrator, "calibrate_confidence", lambda organ, pairs: SimpleNamespace(to_dict=lambda: {}))

    class Reg:
        def __init__(self):
            self.cards = []

        def add(self, card):
            self.cards.append(card)

    def register(describe_fn):
        reg = Reg()
        core = SimpleNamespace(describe_skill=lambda seeds: "default description")
        gate = SimpleNamespace(seed_accuracy=1.0, val_accuracy=1.0)
        tr = SimpleNamespace(checkpoint_path=str(tmp_path / "c.pt"))
        orchestrator._register_new_organ(core, reg, "s", SEEDS, [], [], tr, gate, 1.0, "cpu", None,
                                         **({"describe_fn": describe_fn} if describe_fn else {}))
        return reg.cards[0].description

    assert register(None) == "default description"  # default: unchanged behaviour
    assert register(lambda core, seeds, name: f"hooked {name}") == "hooked s"
