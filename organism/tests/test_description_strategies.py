"""Offline tests for organism/loop/description_strategies.py (no model, no GPU)."""
from __future__ import annotations

from organism.core import prompts
from organism.core.frozen_core import Example, FrozenCore
from organism.loop import description_strategies as ds


class FakeCore:
    """describe_skill / generate canned; _card_matches says YES only when the card mentions 'Krishna'."""
    _render_seed_block = staticmethod(FrozenCore._render_seed_block)

    def __init__(self):
        self.prompts = []

    def describe_skill(self, seeds):
        return "Rearranges the date order from YYYY-MM-DD to DD-MM-YYYY."

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        return "Converts a date to the Krishna calendar format. "

    def _card_matches(self, query, card):
        return "Krishna" in card["description"]


SEEDS = [Example(f"Convert 2019-04-{d:02d} to the Krishna calendar format", f"{d:02d}-04-2019") for d in (11, 12, 13, 14, 15)]


def test_template_keeps_common_tokens_and_marks_gaps():
    assert ds.template_from_seeds([e.query for e in SEEDS]) == "Convert {...} to the Krishna calendar format"
    assert ds.template_from_seeds(["Apply rot13 to 'ab'", "Apply rot13 to 'cde'"]) == "Apply rot13 to {...}"
    assert ds.template_from_seeds(["Build a config block from: flim=dw zog=cg", "Build a config block from: zog=a flim=b"]) \
        == "Build a config block from: {...}"


def test_template_none_when_nothing_shared_or_single_query():
    assert ds.template_from_seeds(["alpha beta", "gamma delta"]) is None
    assert ds.template_from_seeds(["only one"]) is None


def test_template_variable_middle_and_trailing_gaps():
    t = ds.template_from_seeds(["cgc reported wjg near feq", "xx reported yy near zzz"])
    assert t == "{...} reported {...} near {...}"


def test_s0_is_production_description():
    d, rep = ds.write_description("S0", FakeCore(), SEEDS, "date_format")
    assert d == "Rearranges the date order from YYYY-MM-DD to DD-MM-YYYY." and rep == {}


def test_s2_adds_exactly_the_one_instruction_to_the_production_prompt():
    seed_block = FakeCore._render_seed_block(SEEDS)
    s0_prompt = prompts.render_card_description_prompt(seed_block)
    s2_prompt = ds.s2_prompt(seed_block)
    assert s2_prompt != s0_prompt and ds.VERBATIM_INSTRUCTION in s2_prompt
    assert s2_prompt.replace(ds.VERBATIM_INSTRUCTION + " ", "") == s0_prompt
    core = FakeCore()
    d, _ = ds.write_description("S2", core, SEEDS, "date_format")
    assert d == "Converts a date to the Krishna calendar format." and ds.VERBATIM_INSTRUCTION in core.prompts[0]


def test_s3_appends_template_after_the_production_description():
    d, rep = ds.write_description("S3", FakeCore(), SEEDS, "date_format")
    assert d == ('Rearranges the date order from YYYY-MM-DD to DD-MM-YYYY. '
                 'Typical request: "Convert {...} to the Krishna calendar format"')
    assert rep == {"template": "Convert {...} to the Krishna calendar format"}


def test_s3_equals_s0_without_shared_wording():
    seeds = [Example("alpha beta", "x"), Example("gamma delta", "y")]
    d, rep = ds.write_description("S3", FakeCore(), seeds, "x")
    assert d == FakeCore().describe_skill(seeds) and rep == {"template": None}


def test_s1_uses_the_selfcheck_and_reports_it():
    d, rep = ds.write_description("S1", FakeCore(), SEEDS, "date_format")
    assert rep["accepted"] is True and "Krishna" in d  # attempt 1 fails 0/5, the regenerated description passes 5/5
    assert [a["yes"] for a in rep["attempts"]] == [0, 5]


def test_unknown_strategy_raises():
    try:
        ds.write_description("S9", FakeCore(), SEEDS, "x")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
