"""Core-managed lifecycle (organism/loop/core_lifecycle.py) with a scripted stub core:
the decisions are consumed, malformed output falls back and is logged as not consumed,
hard caps bind regardless of the core, and the gate stays the deterministic one."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from organism.core.frozen_core import AmplifyResult, Example
from organism.eval.skills import generate_date_format_pairs
from organism.loop import core_lifecycle as cl
from organism.loop.diagnosis import render_failure_block
from organism.loop.gate import GateResult
from organism.loop.session_log import SessionLogger
from organism.registry.registry import Registry

REPO = Path(__file__).resolve().parents[2]


class ScriptedCore:
    """generate() answers each decision kind from a script; amplify() returns real
    date_format pairs from the skill generator."""

    model_name = "stub"
    device = "cpu"

    def __init__(self, size="A", remediation="E", supervise="A"):
        self.size, self.remediation, self.supervise = size, remediation, supervise
        self.prompts: list[str] = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "choosing the size" in prompt:
            return self.size
        if "failed its registration test" in prompt:
            return self.remediation
        if "supervising the training" in prompt:
            return self.supervise
        return "x"

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        return [self.generate(p, temperature, max_new_tokens) for p in prompts_]

    def amplify(self, seeds, n_target=100, rule_override=None, extra_seen_queries=None, field_schema=None):
        pairs = generate_date_format_pairs(n_target, random.Random(len(self.prompts)))
        ex = [Example(q, a) for q, a in pairs]
        return AmplifyResult(rule="r", examples=ex, n_requested=n_target, n_generated=n_target,
                             n_survived=len(ex), survival_rate=1.0)

    def describe_skill(self, seeds):
        return "converts dates"


def _seeds():
    return [Example(q, a) for q, a in generate_date_format_pairs(5, random.Random(0))]


def _events(path):
    return [json.loads(line) for line in open(path)]


def test_parse_letter():
    assert cl._parse_letter(" b.\n", "ABC") == "B"
    assert cl._parse_letter("B because", "ABC") is None
    assert cl._parse_letter("Z", "ABC") is None


def test_size_choice_consumed_and_fallback(tmp_path):
    log = SessionLogger("t", sessions_dir=tmp_path)
    state = cl.CoreLifecycleState(seeds=_seeds(), pool=[])
    size, consumed = cl.choose_organ_size(ScriptedCore(size="C"), state, log, 1)
    assert (size, consumed) == (cl.SIZE_GRID[2], True)
    size, consumed = cl.choose_organ_size(ScriptedCore(size="maybe"), state, log, 1)
    assert (size, consumed) == (cl.BASELINE_SIZE, False)
    ev = _events(log.path)
    assert [e["consumed"] for e in ev if e["event"] == "core_decision"] == [True, False]
    assert any(e["event"] == "core_decision_fallback" for e in ev)
    assert "rule" not in [e for e in ev if e["event"] == "core_decision"][0]["prompt"].lower().split("evidence")[1]


def test_remediation_menu_respects_pool_cap(tmp_path):
    log = SessionLogger("t", sessions_dir=tmp_path)
    gate = GateResult(passed=False, seed_accuracy=1.0, val_accuracy=0.0, seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8,
                      failed_val_examples=[("q", "want", "got")])
    full = cl.CoreLifecycleState(seeds=_seeds(), pool=[Example(f"q{i}", "a") for i in range(cl.MAX_POOL_SIZE)])
    action, consumed = cl.choose_remediation(ScriptedCore(remediation="A"), full, gate, 2_000_000, log, 1)
    assert consumed and action == "reamplify"  # more-data options hidden at the cap, A is now re-amplify
    prompt = [e for e in _events(log.path) if e["event"] == "core_decision"][0]["prompt"]
    assert 'Expected: "want" Got: "got"' in prompt


def test_supervisor_extend_is_capped():
    sup = cl.make_training_supervisor(ScriptedCore(supervise="C"), None, 1, planned=290, hard_cap=300)
    rows = [{"step": 50, "epoch": 1, "train_loss": 1.0, "val_loss": 1.0, "best_val_loss": 1.0}]
    assert sup(rows) == "extend"
    assert sup(rows) == "extend"  # planned stays at the hard cap (checked in trainer too)


def test_failure_block_shows_val_failures():
    gate = GateResult(passed=False, seed_accuracy=1.0, val_accuracy=0.0, seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8,
                      failed_seed_examples=[], failed_val_examples=[("in", "exp", "got")])
    block = render_failure_block(gate)
    assert "Seed examples failed (0" in block and "(none)" in block
    assert 'Input: "in" Expected: "exp" Got: "got"' in block


def test_full_round_core_gives_up(tmp_path, monkeypatch):
    """One real (tiny) training round on CPU, gate fails, core picks give up."""
    monkeypatch.setattr(cl, "MAX_TRAIN_WALL_CLOCK_S", 30.0)
    cfg = tmp_path / "train.yaml"
    cfg.write_text("batch_size: 32\nlr: 1.0e-3\nmax_epochs: 5\neval_every_n_steps: 1\nseed: 0\n")
    log = SessionLogger("t", sessions_dir=tmp_path)
    core = ScriptedCore(size="A", remediation=None, supervise="A")
    # remediation menu without more-data room: E is give_up only if 5 options; pick by name instead
    core.remediation = "E"
    res = cl.run_core_managed_acquisition(core, Registry(cards_dir=tmp_path / "cards"), _seeds(), "date_format",
                                          str(cfg), checkpoints_root=tmp_path / "organs", logger=log,
                                          n_amplify_target=60)
    ev = _events(log.path)
    kinds = [e["kind"] for e in ev if e["event"] == "core_decision"]
    assert kinds[0] == "organ_size" and "train_supervise" in kinds
    assert any(e["event"] == "gate_result" for e in ev)
    if not res.registered:
        assert "remediation" in kinds and res.reason == "core chose to give up"


def _fake_amplifying_core(parallel: int):
    """FrozenCore without a model: generation returns JSON pairs (q_i -> Q_I, with
    occasional duplicates); the self-consistency check answers upper-case, except it
    gets every 5th query wrong, so some candidates must be rejected."""
    from organism.core.frozen_core import FrozenCore

    core = FrozenCore.__new__(FrozenCore)
    core.parallel_batches = parallel
    counter = {"n": 0}

    def generate(prompt, temperature=0.0, max_new_tokens=256):
        if temperature > 0:
            items = []
            for _ in range(4):
                counter["n"] += 1
                i = counter["n"] // 2 * 2  # pairs of identical queries -> duplicates
                items.append({"query": f"q{i}", "answer": f"Q{i}"})
            return json.dumps(items)
        q = prompt.rsplit("q", 1)[-1].split()[0].strip('"\n') if "q" in prompt else ""
        n = int("".join(ch for ch in q if ch.isdigit()) or 0)
        return f"Q{n}" if n % 5 else "wrong"

    core.generate = generate
    return core


@pytest.mark.parametrize("parallel", [1, 4])
def test_direct_amplify_sequential_and_batched_same_acceptance_rules(parallel, monkeypatch):
    from organism.core import prompts as P

    monkeypatch.setattr(P, "render_amplify_check_prompt", lambda rule, seed_block, query: f'check "{query}"')
    core = _fake_amplifying_core(parallel)
    seen = {"q0"}  # a seed query: must never be accepted
    res = core._amplify_direct_mode("r", "seeds", n_target=12, batch_size=4, tokens_per_pair=10,
                                    max_overgeneration_factor=10.0, seen_queries=seen, synthesis_attempts=0,
                                    last_code=None)
    qs = [e.query for e in res.examples]
    assert len(qs) == 12 and len(set(qs)) == 12 and "q0" not in qs
    assert all(int(q[1:]) % 5 for q in qs)  # every self-consistency failure rejected


def test_baseline_counterfactuals():
    rows = [{"val_loss": v} for v in [1.0, 0.5, 0.6, 0.7]]
    assert cl.baseline_supervise(rows, patience=2) == "stop"
    assert cl.baseline_supervise(rows[:3], patience=2) == "continue"
    small = cl.CoreLifecycleState(seeds=[], pool=[Example("q", "a")] * 10)
    assert cl.baseline_remediation(small) == "more_data_large"


@pytest.mark.parametrize("parallel", [1, 4])
def test_code_mode_amplify_sequential_and_batched(parallel, monkeypatch):
    """Code mode: generated queries are labeled by the validated program; batched and
    sequential paths reach the target with no duplicates/seed queries, and the progress
    hook fires (no silent long runs)."""
    import organism.core.frozen_core as fc

    core = _fake_amplifying_core(parallel)
    seen_events = []
    monkeypatch.setattr(fc, "AMPLIFY_PROGRESS_HOOK", seen_events.append)
    res = core._amplify_code_mode("r", "seeds", fn=lambda q: q.upper(), code="", attempts=1, n_target=10,
                                  batch_size=4, tokens_per_pair=10, max_overgeneration_factor=10.0,
                                  seen_queries={"q0"})
    qs = [e.query for e in res.examples]
    assert len(qs) == 10 and len(set(qs)) == 10 and "q0" not in qs
    assert all(e.answer == e.query.upper() for e in res.examples)
    assert seen_events and seen_events[-1]["mode"] == "code" and seen_events[-1]["kept"] == 10
