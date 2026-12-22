"""Development phase before Ep105: the two Ep104 defects. (a) the data-amount prompt asked nothing before the reasoning;
(b) the leak scan counted a held-out request followed by a repeated word."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep100_analyze as an  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.eval.task_spec import leaked_request  # noqa: E402
from organism.loop import core_owned as co  # noqa: E402

HELD = "Log 150 litres from pump 6 to tank west"

# every way a request reaches a core prompt, a core reply or a log
REAL = [
    "{q}", "a\n{q}\nb", 'request: "{q}"', "Request: {q}", "Request: {q}.", "- {q}\n- other", "  - {q}", "1. {q}",
    "2) {q}", "**{q}**", '"{q}", "other"', "'{q}'", "[\"{q}\"]", '{{"query": "{q}"}}', "{q} -> EAST/P6/150L",
    '{q} => "x"', "{q} → x", 'Input: "{q}" Expected: "x" Got: "y"', 'Query: "{q}"\nOrgan answer: "x"', "input: {q}",
    "Examples of requests:\n{q}\n", "`{q}`", "“{q}”", "seen. {q}", "{q} (answered)", "{q} - refused", "a | {q} | b",
    "request '{q}' was refused", "{q}?", "{q},\nother", "({q})", "x = {q}",
]
# the core's own malformed near-copies: the request only occurs inside a longer text
NEAR = [
    "{q} west", "{q} please", "{q} 7", "{q}7", "{q}s", "{q} now.", "{q}, please", "{q}.5", "{q}-1", "{q}/", "{q}\\",
    "{q}^", "{q}_", "{q}@", "{q}#", "{q}+", "{q}&", "{q}$", "{q}%", "Please {q}", "Log {q}", "x{q}",
    '"{q} west"', '"Please {q}"', "Request: {q} west west", "- {q} and tank east", "{q}... maybe",
]


@pytest.mark.parametrize("form", REAL)
def test_a_real_leak_is_still_caught_in_every_format(form):
    assert leaked_request(form.format(q=HELD), HELD), form


@pytest.mark.parametrize("form", NEAR)
def test_a_near_copy_is_not_a_leak(form):
    assert not leaked_request(form.format(q=HELD), HELD), form


def test_a_real_occurrence_after_a_near_copy_is_still_found():
    assert leaked_request(f"{HELD} west\nand then \"{HELD}\"", HELD)


def test_the_scan_lists_near_copies_apart_from_hits(tmp_path):
    other = "Log 9 litres from pump 1 to tank east"
    j = {"id": 240, "stages": {"t": {"held_out_queries": [HELD, other]}}}
    (tmp_path / "t_id240_learn.jsonl").write_text(
        json.dumps({"written": [f"{HELD} west", f"Request: {other}"]}) + "\n", encoding="utf-8")
    scan = an.leak_scan(j, tmp_path, 240)
    assert scan["hits"] == [other] and scan["inside_longer_text"] == [HELD]


def test_the_amount_prompt_asks_how_many_before_any_output_rule():
    text = prompts.DATA104_AMOUNT_TEMPLATE.format(name="n", what="write more should-refuse test requests", low=1,
                                                  high=190, evidence="E")
    assert "how many: one whole number from 1 to 190" in text
    assert text.rstrip().endswith("How many? You chose to: write more should-refuse test requests. Decide the number, "
                                  "from 1 to 190.")


@pytest.mark.parametrize("line", ["Refuse request: Paint wall 3", "Should-refuse request: Paint wall 3",
                                  "**Refused request 4:** Paint wall 3", "2. Should be refused request: \"Paint wall 3\""])
def test_a_refusal_label_is_not_part_of_the_request(line):
    assert co.parse_negatives(line, set(), n=3) == ["Paint wall 3"]


def test_a_request_that_only_begins_with_the_word_refuse_is_kept_whole():
    assert co.parse_negatives("Refuse the parcel for flat 4", set(), n=3) == ["Refuse the parcel for flat 4"]


def test_the_judging_instructions_have_room_to_finish():
    assert co.INSTRUCTION_TOKENS >= 800
