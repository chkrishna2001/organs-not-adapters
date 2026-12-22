"""Development phase before Ep105: the stronger-model comparison's tool (offline)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import dev105_compare as cmp  # noqa: E402
import dev105_replay as replay  # noqa: E402
from organism.loop.decide import REASON_REQUEST  # noqa: E402


class _Asked:
    core = None

    def __init__(self):
        self.calls = []

    def ask(self, prompt, temperature, max_new_tokens, seed):
        self.calls.append((temperature, seed))
        return "ok"


def test_a_reasoning_call_sent_as_a_batch_is_still_sampled_in_a_sampled_repeat():
    batcher, log = _Asked(), []
    replay.ChainCore(batcher, 2, log).generate_many([f"x\n{REASON_REQUEST}\n"], temperature=0.0, max_new_tokens=400)
    assert batcher.calls == [(replay.SAMPLE_TEMPERATURE, 2000)] and log[0]["reasoning_call"]


def test_the_chains_core_never_judges():
    core = cmp.NoJudgeCore(_Asked(), 0, [])
    with pytest.raises(RuntimeError):
        core.generate("You are a strict verifier. x")


@pytest.mark.parametrize("final,missing,unreadable,want", [
    (30, 0, 0, "the 7B is a main limit"), (30, 6, 0, "the 7B is a main limit"), (22, 0, 0, "our interface is a main limit"),
    (18, 4, 0, "our interface is a main limit"), (18, 5, 0, "unresolved"), (23, 0, 0, "unresolved"),
    (29, 0, 0, "unresolved"), (33, 0, 7, "unresolved: more than 6 chains ended unreadable")])
def test_the_pre_written_reading(final, missing, unreadable, want):
    assert cmp.reading({"final": final, "missing": missing, "unreadable": unreadable}) == want
