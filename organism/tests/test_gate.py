import random
from pathlib import Path

import pytest

from organism.core.frozen_core import Example
from organism.eval.skills import _ROT13_QUERY_TEMPLATES, generate_rot13_pairs
from organism.loop.gate import check_registration_gate
from organism.organs.organ import Organ

CHECKPOINT = "runs/organs/rot13_cipher/best.pt"


@pytest.fixture(scope="module")
def rot13_organ() -> Organ:
    if not Path(CHECKPOINT).exists():
        pytest.skip(
            f"{CHECKPOINT} not found -- run "
            "`python scripts/train_organ_demo.py --skill rot13_cipher` first"
        )
    return Organ(CHECKPOINT)


def _fresh_examples(n: int, seed: int) -> list[Example]:
    rng = random.Random(seed)
    pairs = generate_rot13_pairs(
        n, rng, seen=set(), min_len=3, max_len=8, templates=_ROT13_QUERY_TEMPLATES[:1]
    )
    return [Example(query=q, answer=a) for q, a in pairs]


def test_gate_passes_for_well_trained_organ(rot13_organ: Organ):
    seeds = _fresh_examples(10, seed=101)
    val = _fresh_examples(30, seed=202)
    result = check_registration_gate(
        rot13_organ.model, rot13_organ.tokenizer, seeds, val, device="cpu"
    )
    assert result.passed is True
    assert result.seed_accuracy >= 0.9
    assert result.val_accuracy >= 0.8
    assert result.seed_accuracy_threshold == 0.9
    assert result.val_accuracy_threshold == 0.8
    assert result.failed_seed_examples == []
    # val_accuracy and failed_val_examples must agree: exactly
    # (1 - val_accuracy) * len(val) failures recorded.
    expected_failures = round((1 - result.val_accuracy) * len(val))
    assert len(result.failed_val_examples) == expected_failures


def test_gate_fails_on_wrong_seed_answers(rot13_organ: Organ):
    real_seeds = _fresh_examples(10, seed=303)
    wrong_seeds = [Example(query=e.query, answer="definitely_wrong") for e in real_seeds]
    val = _fresh_examples(30, seed=404)
    result = check_registration_gate(
        rot13_organ.model, rot13_organ.tokenizer, wrong_seeds, val, device="cpu"
    )
    assert result.passed is False
    assert result.seed_accuracy == 0.0
    assert len(result.failed_seed_examples) == 10
    # The seeds are wrong, not the val examples -- a well-trained organ
    # should still mostly get its own val split right, independent of the
    # (unrelated) seed corruption above.
    assert result.val_accuracy >= 0.8
    expected_val_failures = round((1 - result.val_accuracy) * len(val))
    assert len(result.failed_val_examples) == expected_val_failures


def test_gate_failed_val_examples_shape_matches_failed_seed_examples(rot13_organ: Organ):
    """failed_val_examples is (query, expected, got) tuples, the exact same
    shape as the long-standing failed_seed_examples, on a val split forced
    to have real failures (a query the organ was never trained to expect,
    paired with a deliberately wrong expected answer)."""
    seeds = _fresh_examples(10, seed=505)
    val = [Example(query="Encode 'zzz'", answer="definitely_not_the_real_rot13_answer")]
    result = check_registration_gate(
        rot13_organ.model, rot13_organ.tokenizer, seeds, val, device="cpu"
    )
    assert len(result.failed_val_examples) == 1
    query, expected, got = result.failed_val_examples[0]
    assert query == "Encode 'zzz'"
    assert expected == "definitely_not_the_real_rot13_answer"
    assert isinstance(got, str)
    assert got != expected
