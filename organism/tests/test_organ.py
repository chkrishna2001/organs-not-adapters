import random
from pathlib import Path

import pytest

from organism.eval.skills import _ROT13_QUERY_TEMPLATES, generate_rot13_pairs
from organism.organs.organ import ConfidenceCalibration, Organ, calibrate_confidence

CHECKPOINT = "runs/organs/rot13_cipher/best.pt"


@pytest.fixture(scope="module")
def rot13_organ() -> Organ:
    if not Path(CHECKPOINT).exists():
        pytest.skip(
            f"{CHECKPOINT} not found -- run "
            "`python scripts/train_organ_demo.py --skill rot13_cipher` first"
        )
    return Organ(CHECKPOINT)


def _fresh_pairs(n: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    return generate_rot13_pairs(
        n, rng, seen=set(), min_len=3, max_len=8, templates=_ROT13_QUERY_TEMPLATES[:1]
    )


def test_generate_matches_phase1_acceptance_ballpark(rot13_organ: Organ):
    pairs = _fresh_pairs(30, seed=123)
    correct = sum(1 for q, a in pairs if rot13_organ.generate(q) == a)
    assert correct / len(pairs) >= 0.8  # Phase 1 measured 97.2% on 500 samples


def test_confidence_is_a_probability(rot13_organ: Organ):
    c = rot13_organ.confidence("Encode 'hello' in the cipher")
    assert 0.0 <= c <= 1.0


def test_calibrate_confidence_returns_valid_params(rot13_organ: Organ):
    val_pairs = _fresh_pairs(30, seed=7)
    calib = calibrate_confidence(rot13_organ, val_pairs)
    assert isinstance(calib, ConfidenceCalibration)

    rot13_organ.calibration = calib
    c = rot13_organ.confidence("Encode 'hello' in the cipher")
    assert 0.0 <= c <= 1.0


def test_confidence_calibration_roundtrip():
    calib = ConfidenceCalibration(a=1.5, b=-0.5)
    restored = ConfidenceCalibration.from_dict(calib.to_dict())
    assert restored == calib
