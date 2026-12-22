"""Card-description self-check (Ep88 intervention I1; default off, nothing imports it unless a caller opts in).

Observed in Ep87: descriptions the frozen core wrote for a new organ's capability card can make the core's own
single-card match prompt answer NO to the card's own example queries (date_format: 0/12), so the organ is never
routed to. This module writes the description, then runs the SAME match prompt production routing uses
(`FrozenCore._card_matches`) on each of the user's own seed queries against the draft card. All seeds YES ->
accept. Otherwise regenerate (up to `max_attempts` in total) with feedback built from WORKED EXAMPLES (the failing
seed queries with their answers, not a restatement of a rule). If no attempt matches every seed, the attempt
with the most YES is kept and the report says so; no hand-written fallback sentence is inserted, so what is
measured is the core's own ability.

Inputs are only the user's seeds: no ground truth is used. No [LOCKED] component is changed: `describe_skill`,
`route()`, the match prompt, `amplify()` and `gate.py` are untouched.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from organism.core import prompts
from organism.core.frozen_core import Example
from organism.loop.session_log import maybe_log

DEFAULT_MAX_ATTEMPTS = 3
IO_FORMAT = "input: plain text instruction; output: transformed string only"  # as orchestrator._register_new_organ

_FEEDBACK = """
A routing check ran the card below against queries it MUST cover and rejected the description. Rejected \
description: "{previous}"
These queries (with the outputs the skill produces) were not recognised as matches:
{failures}
Write a new one-sentence description so that queries like these are clearly recognisable as matches. Output ONLY \
the one-sentence description, nothing else.
One-sentence description:
"""


def _card(skill_name: str, description: str, seeds: list[Example]) -> dict:
    return {"name": skill_name, "description": description,
            "example_queries": [e.query for e in seeds[:3]], "io_format": IO_FORMAT}


def check_description(core: Any, skill_name: str, description: str, seeds: list[Example]) -> list[bool]:
    """One production match-prompt judgment per seed query against the draft card."""
    card = _card(skill_name, description, seeds)
    return [bool(core._card_matches(e.query, card)) for e in seeds]


def _regenerate(core: Any, seeds: list[Example], previous: str, failed: list[Example]) -> str:
    seed_block = core._render_seed_block(seeds)
    base = prompts.render_card_description_prompt(seed_block)
    # render_card_description_prompt ends with "One-sentence description:\n"; the feedback goes after the examples
    cut = base.rindex("One-sentence description:")
    failures = "\n".join(f"- {e.query} -> {e.answer}" for e in failed)
    prompt = base[:cut].rstrip("\n") + "\n" + _FEEDBACK.format(previous=previous, failures=failures)
    return core.generate(prompt, temperature=0.0, max_new_tokens=64).strip()


def describe_with_selfcheck(core: Any, skill_name: str, seeds: list[Example],
                            max_attempts: int = DEFAULT_MAX_ATTEMPTS, logger=None) -> tuple[str, dict]:
    """Returns (description, report). report: attempts [{description, yes, n, failed_queries}], accepted, flag."""
    attempts: list[dict] = []
    description = core.describe_skill(seeds)
    for k in range(1, max_attempts + 1):
        verdicts = check_description(core, skill_name, description, seeds)
        failed = [e for e, ok in zip(seeds, verdicts) if not ok]
        attempts.append({"attempt": k, "description": description, "yes": sum(verdicts), "n": len(seeds),
                         "failed_queries": [e.query for e in failed]})
        maybe_log(logger, "card_selfcheck", skill_name=skill_name, attempt=k, yes=sum(verdicts), n=len(seeds),
                  description=description)
        if not failed:
            return description, {"attempts": attempts, "accepted": True, "flag": None}
        if k == max_attempts:
            break
        description = _regenerate(core, seeds, description, failed)
    best = max(attempts, key=lambda a: (a["yes"], -a["attempt"]))
    return best["description"], {"attempts": attempts, "accepted": False, "flag": "description_selfcheck_failed",
                                 "kept_attempt": best["attempt"]}


def make_describe_fn(sink: Optional[list] = None, max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                     logger=None) -> Callable[[Any, list[Example], str], str]:
    """The `describe_fn(core, seeds, skill_name)` the acquisition hooks call; each report is appended to `sink`."""
    def describe_fn(core, seeds, skill_name):
        description, report = describe_with_selfcheck(core, skill_name, seeds, max_attempts=max_attempts, logger=logger)
        if sink is not None:
            sink.append({"skill": skill_name, **report})
        return description
    return describe_fn
