"""The organ registration gate. [LOCKED] per ORGANISM-SPEC.md section 5 & 10:
deterministic code computes pass/fail, permanently, at every scale -- the core
never grades its own downstream training. See section 7 step 7 for how the
core is allowed to react to a gate failure (diagnose + remediate) without ever
overriding the verdict itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from organism.core.frozen_core import Example
from organism.organs.model import TinyLM
from organism.organs.tokenizer import ByteTokenizer
from organism.organs.trainer import generate_answer

DEFAULT_SEED_ACCURACY_THRESHOLD = 0.9
DEFAULT_VAL_ACCURACY_THRESHOLD = 0.8


@dataclass
class GateResult:
    passed: bool
    seed_accuracy: float
    val_accuracy: float
    seed_accuracy_threshold: float
    val_accuracy_threshold: float
    failed_seed_examples: list[tuple[str, str, str]] = field(default_factory=list)  # (query, expected, got)
    # Same shape as failed_seed_examples, for the held-out val split -- added
    # purely as extra diagnostic detail alongside the scalar val_accuracy
    # this module has always returned; the pass/fail verdict computation
    # itself (this file's [LOCKED] contract) is unchanged. Lets a caller
    # (organism/loop/remediation_dispatch.py's dispatch_remediation, via
    # organism/loop/orchestrator.py's run_acquisition_loop) diagnose WHICH
    # val examples failed and why, not just how many.
    failed_val_examples: list[tuple[str, str, str]] = field(default_factory=list)  # (query, expected, got)


def check_registration_gate(
    model: TinyLM,
    tokenizer: ByteTokenizer,
    seed_examples: list[Example],
    val_examples: list[Example],
    device: str,
    seed_accuracy_threshold: float = DEFAULT_SEED_ACCURACY_THRESHOLD,
    val_accuracy_threshold: float = DEFAULT_VAL_ACCURACY_THRESHOLD,
) -> GateResult:
    """Exact-match accuracy on the K original user seeds (never trained on) AND
    on held-out val data. Both must clear their threshold for the organ to be
    registered; this is what makes "learning happened" an honest claim rather
    than a claim about training-loss numbers.
    """
    failed = []
    correct_seed = 0
    for ex in seed_examples:
        pred = generate_answer(model, tokenizer, ex.query, device)
        if pred == ex.answer:
            correct_seed += 1
        else:
            failed.append((ex.query, ex.answer, pred))
    seed_accuracy = correct_seed / len(seed_examples) if seed_examples else 0.0

    # Inlined rather than calling the old exact_match_accuracy() helper, so
    # the exact same per-example predictions that decide val_accuracy are
    # also available to capture as failed_val_examples -- identical
    # generate_answer calls, identical exact-match comparison, so
    # val_accuracy's VALUE is unchanged; only this extra detail is new.
    failed_val = []
    correct_val = 0
    for ex in val_examples:
        pred = generate_answer(model, tokenizer, ex.query, device)
        if pred == ex.answer:
            correct_val += 1
        else:
            failed_val.append((ex.query, ex.answer, pred))
    val_accuracy = correct_val / len(val_examples) if val_examples else 0.0

    passed = seed_accuracy >= seed_accuracy_threshold and val_accuracy >= val_accuracy_threshold
    return GateResult(
        passed=passed,
        seed_accuracy=seed_accuracy,
        val_accuracy=val_accuracy,
        seed_accuracy_threshold=seed_accuracy_threshold,
        val_accuracy_threshold=val_accuracy_threshold,
        failed_seed_examples=failed,
        failed_val_examples=failed_val,
    )
