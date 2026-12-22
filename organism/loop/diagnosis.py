"""Core-driven failure diagnosis (ORGANISM-SPEC.md section 7 step 7).

[LOCKED] division of labor: deterministic code (organs/gate.py) computes
pass/fail and failure evidence; the core decides remediation strategy and
drives retries; the core NEVER overrides or re-interprets the gate's verdict.

Diagnosis is constrained classification over concrete failure evidence (the
actual failed examples and what the organ produced instead), not free-form
verbal explanation -- see the note above prompts.DIAGNOSE_SYSTEM_PROMPT for
why: this project has repeatedly found the core's verbal restatements
unreliable even when its judgments over concrete evidence are not.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from organism.core import prompts
from organism.core.frozen_core import FrozenCore
from organism.loop.gate import GateResult

DEFAULT_MAX_EXAMPLES_SHOWN = 5


class Remediation(Enum):
    RULE_MISINFERRED = "rule_misinferred"
    DATA_INSUFFICIENT = "data_insufficient"
    CAPACITY_INSUFFICIENT = "capacity_insufficient"
    COMPOSITIONAL = "compositional"


_LETTER_TO_REMEDIATION = {
    "A": Remediation.RULE_MISINFERRED,
    "B": Remediation.DATA_INSUFFICIENT,
    "C": Remediation.CAPACITY_INSUFFICIENT,
    "D": Remediation.COMPOSITIONAL,
}


@dataclass
class Diagnosis:
    remediation: Optional[Remediation]  # None if the core's output was malformed
    raw_output: str
    # Set only when shuffle_options was on: the ORIGINAL option letter shown at each
    # displayed position (A..D), and the displayed letter the core answered.
    option_order: Optional[tuple[str, ...]] = None
    displayed_letter: Optional[str] = None


def shuffled_option_order(shuffle_seed: str, call_index: int) -> tuple[str, ...]:
    """Reproducible permutation of "ABCD" for one diagnosis call (seed string + call index)."""
    order = list("ABCD")
    random.Random(f"{shuffle_seed}:diagnosis:{call_index}").shuffle(order)
    return tuple(order)


def render_failure_block(gate_result: GateResult, max_examples_shown: int = DEFAULT_MAX_EXAMPLES_SHOWN) -> str:
    """Failed seed examples and failed held-out val examples, each labeled, with counts."""

    def rows(items) -> str:
        return "\n".join(
            f'Input: "{q}" Expected: "{e}" Got: "{a}"' for q, e, a in list(items)[:max_examples_shown]
        ) or "(none)"

    seeds = list(gate_result.failed_seed_examples)
    vals = list(gate_result.failed_val_examples or [])
    return (
        f"Seed examples failed ({len(seeds)}; seed accuracy {gate_result.seed_accuracy:.0%}):\n{rows(seeds)}\n\n"
        f"Held-out val examples failed ({len(vals)}; val accuracy {gate_result.val_accuracy:.0%}):\n{rows(vals)}"
    )


def diagnose_gate_failure(
    core: FrozenCore,
    rule: str,
    gate_result: GateResult,
    max_examples_shown: int = DEFAULT_MAX_EXAMPLES_SHOWN,
    shuffle_options: bool = False,
    shuffle_seed: Optional[str] = None,
    call_index: int = 0,
) -> Diagnosis:
    """Ask the core to classify WHY the gate failed among 4 fixed options,
    grounded in the actual failed (query, expected, actual) triples. Malformed
    output (anything other than exactly one of A/B/C/D) yields
    remediation=None -- fail-safe toward stopping the remediation loop rather
    than guessing a strategy.

    shuffle_options (default off: the menu and behavior are exactly as before)
    shows the four option texts in a permutation seeded by (shuffle_seed,
    call_index) and maps the answered letter back to the option it stands for.
    The permutation and the displayed letter are returned on the Diagnosis so
    the caller can log them.
    """
    if shuffle_options and shuffle_seed is None:
        raise ValueError("shuffle_options requires shuffle_seed")
    # Seed AND val failures. Fix: this used to show seed failures only, so a gate
    # failed purely on held-out val (Episode 78: seeds 5/5, val 0/10) was diagnosed
    # from an EMPTY evidence block.
    failure_block = render_failure_block(gate_result, max_examples_shown)
    order = shuffled_option_order(shuffle_seed, call_index) if shuffle_options else None
    prompt = prompts.render_diagnose_prompt(rule, failure_block, option_order=order)
    raw = core.generate(prompt, temperature=0.0, max_new_tokens=4)

    stripped = raw.strip().upper()
    valid = len(stripped) == 1 and stripped in "ABCD"
    if order is None:
        remediation = _LETTER_TO_REMEDIATION.get(stripped) if len(stripped) == 1 else None
        return Diagnosis(remediation=remediation, raw_output=raw)
    original = order["ABCD".index(stripped)] if valid else None
    remediation = _LETTER_TO_REMEDIATION[original] if original else None
    return Diagnosis(
        remediation=remediation, raw_output=raw, option_order=order,
        displayed_letter=stripped if valid else None,
    )
