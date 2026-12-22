import json
from pathlib import Path

import pytest

from organism.core.frozen_core import AmplifyResult, Example
from organism.loop import orchestrator
from organism.loop.amplifier import AmplificationOutcome
from organism.loop.diagnosis import Diagnosis, Remediation
from organism.loop.gate import GateResult
from organism.loop.orchestrator import (
    AcquisitionResult,
    HandledQuery,
    OrganAnswer,
    RoutingResult,
    answer_with_organ,
    handle_query,
    run_acquisition_loop,
)
from organism.loop.pool_frequency_audit import FrequencyBiasMechanism, SynthesisResult, SynthesisVerification, ThinCell
from organism.loop.remediation_dispatch import CellDispatch, DispatchOutcome, DispatchReport, dispatch_remediation
from organism.registry.registry import CapabilityCard
from organism.tests.test_pool_frequency_audit import EPISODE40_METRIC_PRODUCT_FAILURES, _episode43_pre_fix_pool


def make_card(name: str = "rot13_cipher") -> CapabilityCard:
    return CapabilityCard(
        name=name,
        description="A test skill",
        example_queries=["q1", "q2"],
        io_format="input: text; output: text",
        checkpoint="unused/for/this/test.pt",
        confidence_calibration={"a": 1.0, "b": 0.0},
    )


class FakeOrgan:
    def __init__(self, answer: str, confidence: float):
        self._answer = answer
        self._confidence = confidence

    def generate(self, query: str) -> str:
        return self._answer

    def confidence(self, query: str) -> float:
        return self._confidence


class FakeCoreVerify:
    def __init__(self, verify_result: bool):
        self._verify_result = verify_result
        self.verify_calls = 0

    def verify(self, query, answer, card_dict):
        self.verify_calls += 1
        return self._verify_result


def test_answer_with_organ_accepts_when_confident_and_verified():
    card = make_card()
    cache = {card.name: FakeOrgan("uryyb", confidence=0.9)}
    core = FakeCoreVerify(verify_result=True)
    result = answer_with_organ("q", card, cache, core, confidence_threshold=0.5)
    assert result.verified is True
    assert result.answer == "uryyb"
    assert core.verify_calls == 1


def test_answer_with_organ_rejects_low_confidence_without_calling_verify():
    card = make_card()
    cache = {card.name: FakeOrgan("uryyb", confidence=0.1)}
    core = FakeCoreVerify(verify_result=True)
    result = answer_with_organ("q", card, cache, core, confidence_threshold=0.5)
    assert result.verified is False
    assert core.verify_calls == 0  # short-circuits before calling verify()


def test_answer_with_organ_rejects_failed_verify():
    card = make_card()
    cache = {card.name: FakeOrgan("uryyb", confidence=0.9)}
    core = FakeCoreVerify(verify_result=False)
    result = answer_with_organ("q", card, cache, core, confidence_threshold=0.5)
    assert result.verified is False


def test_handle_query_returns_organ_answer_when_verified(monkeypatch, tmp_path):
    routing = RoutingResult(organ="rot13_cipher", stage="core_decision", best_similarity=0.9)
    monkeypatch.setattr(orchestrator, "route_query", lambda *a, **k: routing)
    monkeypatch.setattr(orchestrator.Registry, "get", lambda self, name: make_card(name))
    monkeypatch.setattr(
        orchestrator,
        "answer_with_organ",
        lambda *a, **k: OrganAnswer(organ="rot13_cipher", answer="uryyb", confidence=0.9, verified=True),
    )

    result = handle_query(
        "Encode 'hello'",
        core=object(),
        registry=orchestrator.Registry(cards_dir=tmp_path),
        organ_cache={},
        organ_config_path="unused",
        train_config_path="unused",
    )
    assert isinstance(result, HandledQuery)
    assert result.answer == "uryyb"
    assert result.organ == "rot13_cipher"
    assert result.acquired_new_skill is False


def test_handle_query_gap_then_acquisition_failure_returns_no_answer(monkeypatch):
    routing = RoutingResult(organ=None, stage="core_decision", best_similarity=0.3)
    monkeypatch.setattr(orchestrator, "route_query", lambda *a, **k: routing)
    monkeypatch.setattr(
        orchestrator,
        "run_acquisition_loop",
        lambda *a, **k: AcquisitionResult(registered=False, reason="user rejected amplification"),
    )

    result = handle_query(
        "some novel query",
        core=object(),
        registry=object(),
        organ_cache={},
        organ_config_path="unused",
        train_config_path="unused",
    )
    assert result.answer is None
    assert result.acquired_new_skill is False
    assert result.acquisition.registered is False


def test_handle_query_gap_then_acquisition_success_reanswers(monkeypatch, tmp_path):
    # First call: gap (UNKNOWN). Recursive re-run call: routes to the newly
    # registered skill and answers successfully.
    routing_calls = [
        RoutingResult(organ=None, stage="core_decision", best_similarity=0.3),
        RoutingResult(organ="date_format", stage="core_decision", best_similarity=0.9),
    ]
    monkeypatch.setattr(orchestrator, "route_query", lambda *a, **k: routing_calls.pop(0))
    monkeypatch.setattr(orchestrator.Registry, "get", lambda self, name: make_card(name))
    monkeypatch.setattr(
        orchestrator,
        "answer_with_organ",
        lambda *a, **k: OrganAnswer(
            organ="date_format", answer="03.15.2029", confidence=0.9, verified=True
        ),
    )
    monkeypatch.setattr(
        orchestrator,
        "run_acquisition_loop",
        lambda *a, **k: AcquisitionResult(registered=True, skill_name="date_format"),
    )

    result = handle_query(
        "Convert 2024-03-15 to the Krishna calendar",
        core=object(),
        registry=orchestrator.Registry(cards_dir=tmp_path),
        organ_cache={},
        organ_config_path="unused",
        train_config_path="unused",
    )
    assert result.answer == "03.15.2029"
    assert result.organ == "date_format"
    assert result.acquired_new_skill is True
    assert result.acquisition.skill_name == "date_format"


# ---------------------------------------------------------------------------
# New tests for non-interactive handle_query paths
# ---------------------------------------------------------------------------


def test_handle_query_regression_interactive_path(monkeypatch):
    # Ensure that calling handle_query without new params still calls run_acquisition_loop
    # with seeds=None (today's interactive behavior).
    routing = RoutingResult(organ=None, stage="core_decision", best_similarity=0.3)
    monkeypatch.setattr(orchestrator, "route_query", lambda *a, **k: routing)
    
    call_args = {}
    def mock_acquisition(*a, **k):
        nonlocal call_args
        call_args = k
        return AcquisitionResult(registered=False, reason="stop")
    
    monkeypatch.setattr(orchestrator, "run_acquisition_loop", mock_acquisition)

    handle_query(
        "some novel query",
        core=object(),
        registry=object(),
        organ_cache={},
        organ_config_path="unused",
        train_config_path="unused",
    )
    assert call_args["seeds"] is None
    assert call_args["auto_confirm_amplify"] is False


def test_handle_query_non_interactive_gap_detected(monkeypatch):
    # Test: auto_confirm_amplify=True AND seeds=None -> returns needs_examples=True immediately
    routing = RoutingResult(organ=None, stage="core_decision", best_similarity=0.3)
    monkeypatch.setattr(orchestrator, "route_query", lambda *a, **k: routing)
    
    # Verify run_acquisition_loop is NEVER called
    monkeypatch.setattr(orchestrator, "run_acquisition_loop", lambda *a, **k: exec("raise Exception('Should not be called')"))

    result = handle_query(
        "some novel query",
        core=object(),
        registry=object(),
        organ_cache={},
        organ_config_path="unused",
        train_config_path="unused",
        auto_confirm_amplify=True,
        seeds=None,
    )
    assert result.needs_examples is True
    assert result.answer is None
    assert result.acquired_new_skill is False


def test_handle_query_non_interactive_acquisition_success(monkeypatch):
    # Test: auto_confirm_amplify=True AND seeds=[...] -> proceeds to acquisition
    routing = RoutingResult(organ=None, stage="core_decision", best_similarity=0.3)
    monkeypatch.setattr(orchestrator, "route_query", lambda *a, **k: routing)
    
    # Route query again for the re-answer phase
    routing_calls = [
        routing,
        RoutingResult(organ="new_skill", stage="core_decision", best_similarity=0.9),
    ]
    monkeypatch.setattr(orchestrator, "route_query", lambda *a, **k: routing_calls.pop(0))
    
    seeds = [Example(query="q1", answer="a1")]
    skill_name = "new_skill"
    
    call_args = {}
    def mock_acquisition(*a, **k):
        nonlocal call_args
        call_args = k
        return AcquisitionResult(registered=True, skill_name=skill_name)
    
    monkeypatch.setattr(orchestrator, "run_acquisition_loop", mock_acquisition)
    monkeypatch.setattr(orchestrator.Registry, "get", lambda self, name: make_card(name))
    monkeypatch.setattr(
        orchestrator,
        "answer_with_organ",
        lambda *a, **k: OrganAnswer(organ=skill_name, answer="final_ans", confidence=0.9, verified=True),
    )

    result = handle_query(
        "some novel query",
        core=object(),
        registry=orchestrator.Registry(cards_dir="unused"),
        organ_cache={},
        organ_config_path="unused",
        train_config_path="unused",
        seeds=seeds,
        skill_name=skill_name,
        auto_confirm_amplify=True,
    )
    
    assert result.answer == "final_ans"
    assert result.acquired_new_skill is True
    assert call_args["seeds"] == seeds
    assert call_args["skill_name"] == skill_name
    assert call_args["auto_confirm_amplify"] is True


# ---------------------------------------------------------------------------
# run_acquisition_loop -- section 7 step 7 (core-driven failure diagnosis)
# ---------------------------------------------------------------------------


def _make_examples(n: int) -> list[Example]:
    return [Example(query=f"q{i}", answer=f"a{i}") for i in range(n)]


def _make_amplify_result(rule: str = "rule v1", n: int = 10) -> AmplifyResult:
    examples = _make_examples(n)
    return AmplifyResult(
        rule=rule, examples=examples, n_requested=n, n_generated=n, n_survived=n,
        survival_rate=1.0,
    )


def make_gate(passed: bool, seed_accuracy: float = 0.0, val_accuracy: float = 0.5) -> GateResult:
    return GateResult(
        passed=passed,
        seed_accuracy=seed_accuracy,
        val_accuracy=val_accuracy,
        seed_accuracy_threshold=0.9,
        val_accuracy_threshold=0.8,
        failed_seed_examples=[] if passed else [("q0", "a0", "wrong")],
    )


class FakeCoreForAcquisition:
    def __init__(self, amplify_results=None, description="a description"):
        self.amplify_results = list(amplify_results or [])
        self.description = description
        self.amplify_calls: list = []
        self.amplify_n_targets: list = []
        self.amplify_field_schemas: list = []  # one entry per core.amplify() call
        self.amplify_extra_seen_queries: list = []  # one entry per core.amplify() call

    def amplify(
        self, seed_examples, n_target, batch_size=20, rule_override=None, field_schema=None,
        extra_seen_queries=None,
    ):
        self.amplify_calls.append(rule_override)
        self.amplify_n_targets.append(n_target)
        self.amplify_field_schemas.append(field_schema)
        self.amplify_extra_seen_queries.append(extra_seen_queries)
        return self.amplify_results.pop(0)

    def describe_skill(self, seed_examples):
        return self.description


class FakeRegistry:
    def __init__(self):
        self.added: list = []

    def add(self, card):
        self.added.append(card)


class FakeTrainResult:
    def __init__(self, checkpoint_path="runs/organs/test_skill/best.pt"):
        self.checkpoint_path = checkpoint_path
        self.epochs_trained = 10
        self.steps_trained = 100
        self.wall_clock_seconds = 1.0
        self.best_val_loss = 0.01
        self.stop_reason = "patience"
        self.supervisor_log = []


class FakeCalibration:
    def to_dict(self):
        return {"a": 1.0, "b": 0.0}


def _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results, diagnoses=None):
    """Patch every heavy dependency of run_acquisition_loop except the ones a
    given test wants to vary (amplify results, gate results, diagnoses)."""
    monkeypatch.setattr(orchestrator.elicitation, "collect_seed_examples", lambda min_k: seeds)
    monkeypatch.setattr(orchestrator.elicitation, "collect_skill_name", lambda: "test_skill")
    monkeypatch.setattr(orchestrator.elicitation, "collect_rule_correction", lambda: "corrected rule")
    notified = []
    monkeypatch.setattr(
        orchestrator.elicitation, "notify_compositional_diagnosis", lambda rule: notified.append(rule)
    )

    monkeypatch.setattr(orchestrator, "ByteTokenizer", lambda: "tokenizer")
    monkeypatch.setattr(orchestrator, "seed_everything", lambda seed: None)
    monkeypatch.setattr(orchestrator, "TinyLM", lambda config: "model")

    class FakeConfigCls:
        # A plain string return value used to work here (nothing inspected
        # its content beyond passing it through to mocked TinyLM()/train()
        # calls) until orchestrator.run_acquisition_loop started reading
        # train_config.seed to fix the pre-model-construction seeding bug
        # (see organism.organs.trainer.seed_everything) -- .seed must exist
        # even though its value is irrelevant here (seed_everything itself
        # is mocked to a no-op in this scaffolding).
        @staticmethod
        def from_yaml(path):
            fake = type("FakeConfig", (), {"seed": 0})()
            fake.path = path
            return fake

    monkeypatch.setattr(orchestrator, "TinyLMConfig", FakeConfigCls)
    monkeypatch.setattr(orchestrator, "TrainConfig", FakeConfigCls)
    monkeypatch.setattr(orchestrator, "train", lambda *a, **k: FakeTrainResult())
    monkeypatch.setattr(orchestrator, "Organ", lambda checkpoint_path, device="cpu": "organ_stub")
    monkeypatch.setattr(orchestrator, "calibrate_confidence", lambda organ, val_pairs: FakeCalibration())

    gate_queue = list(gate_results)
    monkeypatch.setattr(orchestrator, "check_registration_gate", lambda *a, **k: gate_queue.pop(0))

    diag_queue = list(diagnoses or [])
    monkeypatch.setattr(orchestrator, "diagnose_gate_failure", lambda *a, **k: diag_queue.pop(0))

    return notified


def test_run_acquisition_loop_registers_on_first_pass(monkeypatch):
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results=[make_gate(passed=True)])
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")
    assert result.registered is True


def test_run_acquisition_loop_uses_custom_gate_fn_instead_of_default(monkeypatch):
    """A custom `gate_fn` (e.g. a JSON-aware comparator for a JSON-answer
    skill like agent_scope) must be used INSTEAD of the default
    `check_registration_gate` when supplied -- verified here by NOT patching
    `check_registration_gate` at all (if the loop fell back to it despite a
    `gate_fn` being passed, this test would hang/error trying to call the
    real one with fake model/tokenizer stand-ins) and instead asserting the
    custom gate_fn was actually invoked with the expected arguments."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    # Patch everything EXCEPT check_registration_gate -- _patch_acquisition_scaffolding
    # always patches it, so call its pieces directly here minus that one line.
    monkeypatch.setattr(orchestrator.elicitation, "collect_seed_examples", lambda min_k: seeds)
    monkeypatch.setattr(orchestrator.elicitation, "collect_skill_name", lambda: "test_skill")
    monkeypatch.setattr(orchestrator, "ByteTokenizer", lambda: "tokenizer")
    monkeypatch.setattr(orchestrator, "seed_everything", lambda seed: None)
    monkeypatch.setattr(orchestrator, "TinyLM", lambda config: "model")

    class FakeConfigCls:
        # A plain string return value used to work here (nothing inspected
        # its content beyond passing it through to mocked TinyLM()/train()
        # calls) until orchestrator.run_acquisition_loop started reading
        # train_config.seed to fix the pre-model-construction seeding bug
        # (see organism.organs.trainer.seed_everything) -- .seed must exist
        # even though its value is irrelevant here (seed_everything itself
        # is mocked to a no-op in this scaffolding).
        @staticmethod
        def from_yaml(path):
            fake = type("FakeConfig", (), {"seed": 0})()
            fake.path = path
            return fake

    monkeypatch.setattr(orchestrator, "TinyLMConfig", FakeConfigCls)
    monkeypatch.setattr(orchestrator, "TrainConfig", FakeConfigCls)
    monkeypatch.setattr(orchestrator, "train", lambda *a, **k: FakeTrainResult())
    monkeypatch.setattr(orchestrator, "Organ", lambda checkpoint_path, device="cpu": "organ_stub")
    monkeypatch.setattr(orchestrator, "calibrate_confidence", lambda organ, val_pairs: FakeCalibration())

    gate_calls = []

    def custom_gate_fn(model, tokenizer, seed_examples, val_examples, device):
        gate_calls.append((model, tokenizer, seed_examples, val_examples, device))
        return make_gate(passed=True)

    registry = FakeRegistry()
    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", gate_fn=custom_gate_fn,
    )

    assert result.registered is True
    assert len(gate_calls) == 1
    assert gate_calls[0][2] == seeds  # seed_examples forwarded correctly


def test_run_acquisition_loop_default_gate_fn_still_uses_check_registration_gate(monkeypatch):
    """Behavior-preserving default: when `gate_fn` isn't supplied, the loop
    must still resolve to (a patched stand-in for) `check_registration_gate`
    -- confirms the None-default + in-body lookup doesn't silently break the
    existing monkeypatch pattern every other acquisition-loop test relies on."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results=[make_gate(passed=True)])
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")

    assert result.registered is True
    assert result.skill_name == "test_skill"
    assert len(result.remediation_rounds) == 0
    assert len(registry.added) == 1


def test_run_acquisition_loop_capacity_remediation_then_passes(monkeypatch):
    seeds = _make_examples(3)
    # n=DATA_INSUFFICIENT_RETRY_TARGET (not the default n=10) so this test
    # exercises genuine capacity escalation, not the low-data redirect that
    # now intercepts CAPACITY_INSUFFICIENT diagnoses when accumulated
    # examples are below that threshold (see
    # test_run_acquisition_loop_capacity_insufficient_low_data_redirects_to_reamplify).
    amplify_result = _make_amplify_result(n=orchestrator.DATA_INSUFFICIENT_RETRY_TARGET)
    core = FakeCoreForAcquisition(amplify_results=[amplify_result])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=amplify_result, confirmed=True, attempts=1
        ),
    )
    notified = _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.CAPACITY_INSUFFICIENT, raw_output="C")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, str(Path("organism/configs/organ_2m.yaml")), "training.yaml",
    )

    assert result.registered is True
    assert len(result.remediation_rounds) == 1
    assert result.remediation_rounds[0].remediation is Remediation.CAPACITY_INSUFFICIENT
    assert notified == []


def test_run_acquisition_loop_capacity_already_maxed_fails(monkeypatch):
    seeds = _make_examples(3)
    # n=DATA_INSUFFICIENT_RETRY_TARGET -- see comment in
    # test_run_acquisition_loop_capacity_remediation_then_passes.
    amplify_result = _make_amplify_result(n=orchestrator.DATA_INSUFFICIENT_RETRY_TARGET)
    core = FakeCoreForAcquisition(amplify_results=[amplify_result])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=amplify_result, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False)],
        diagnoses=[Diagnosis(remediation=Remediation.CAPACITY_INSUFFICIENT, raw_output="C")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry,
        str(Path("organism/configs/organ_5m.yaml")),  # already largest
        "training.yaml",
    )

    assert result.registered is False
    assert "already at the largest configured size" in result.reason
    assert len(registry.added) == 0


def test_run_acquisition_loop_capacity_insufficient_low_data_redirects_to_reamplify(monkeypatch):
    # Confirmed this session (docs/plans/phase4-amplify-grounding-investigation.md):
    # a copy-heavy skill's gate failure at ~19 accumulated examples was
    # diagnosed as CAPACITY_INSUFFICIENT (not DATA_INSUFFICIENT), and organ-size
    # escalation alone never resolved it -- the real fix was more data. When
    # accumulated examples are below DATA_INSUFFICIENT_RETRY_TARGET, a
    # CAPACITY_INSUFFICIENT diagnosis must redirect to re-amplifying with more
    # data (the same action as DATA_INSUFFICIENT) instead of escalating organ
    # size, regardless of the verbal label.
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="rule v1", n=10)  # well below the 1500 threshold
    more = AmplifyResult(
        rule="rule v1",
        examples=_make_examples(10) + [Example(query="extra", answer="extra_a")],
        n_requested=11, n_generated=11, n_survived=11, survival_rate=1.0,
    )
    core = FakeCoreForAcquisition(amplify_results=[more])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.CAPACITY_INSUFFICIENT, raw_output="C")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, str(Path("organism/configs/organ_2m.yaml")), "training.yaml")

    assert result.registered is True
    # Re-amplified with the escalated target, never notified the user of a
    # compositional diagnosis (that only happens on the genuine hard-stop path).
    assert core.amplify_n_targets == [orchestrator.DATA_INSUFFICIENT_RETRY_TARGET]
    assert result.remediation_rounds[0].remediation is Remediation.CAPACITY_INSUFFICIENT


def test_run_acquisition_loop_data_insufficient_merges_new_examples(monkeypatch):
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="rule v1", n=5)
    more = AmplifyResult(
        rule="rule v1",
        examples=_make_examples(5) + [Example(query="extra", answer="extra_a")],
        n_requested=6, n_generated=6, n_survived=6, survival_rate=1.0,
    )
    # `first` is returned directly by the mocked amplify_with_confirmation below
    # (not popped from amplify_results) -- only the DATA_INSUFFICIENT
    # remediation's direct core.amplify() call draws from this queue.
    core = FakeCoreForAcquisition(amplify_results=[more])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")

    assert result.registered is True
    # core.amplify called once more (for "more data"), with the SAME rule (not re-inferred)
    assert core.amplify_calls == ["rule v1"]
    # The DATA_INSUFFICIENT retry escalates to DATA_INSUFFICIENT_RETRY_TARGET
    # (1500), not the default n_amplify_target (100) -- see
    # docs/plans/phase4-amplify-grounding-investigation.md for why.
    assert core.amplify_n_targets == [orchestrator.DATA_INSUFFICIENT_RETRY_TARGET]


def test_run_acquisition_loop_rule_misinferred_uses_user_correction(monkeypatch):
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="wrong rule")
    corrected = _make_amplify_result(rule="corrected rule")
    # `first` is returned directly by the mocked amplify_with_confirmation below
    # (not popped from amplify_results) -- only the RULE_MISINFERRED
    # remediation's direct core.amplify() call draws from this queue.
    core = FakeCoreForAcquisition(amplify_results=[corrected])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.RULE_MISINFERRED, raw_output="A")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")

    assert result.registered is True
    # re-amplify used the user's plain-language correction as rule_override
    assert core.amplify_calls == ["corrected rule"]


def test_run_acquisition_loop_rule_misinferred_auto_confirm_reamplifies_without_override(monkeypatch):
    # In unattended (auto_confirm_amplify=True) runs there is no interactive
    # user to supply a corrected rule. Instead of failing immediately, the
    # loop must discard the diagnosed-as-wrong rule and re-amplify with NO
    # rule_override at all, letting the core infer a fresh rule itself, then
    # continue the remediation loop (train + gate-check again).
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="wrong rule")
    reamplified = _make_amplify_result(rule="freshly inferred rule")
    # With auto_confirm_amplify=True the loop calls core.amplify() directly
    # (bypassing amplify_with_confirmation entirely), so both the initial
    # amplify and the RULE_MISINFERRED remediation's re-amplify draw from
    # this same queue, in order.
    core = FakeCoreForAcquisition(amplify_results=[first, reamplified])
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.RULE_MISINFERRED, raw_output="A")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", auto_confirm_amplify=True,
    )

    assert result.registered is True
    # Both the initial amplify (auto_confirm_amplify path) and the
    # RULE_MISINFERRED re-amplify were called with NO rule_override
    # (purely example-grounded), never falling back to
    # elicitation.collect_rule_correction().
    assert core.amplify_calls == [None, None]
    assert len(result.remediation_rounds) == 1
    assert result.remediation_rounds[0].remediation is Remediation.RULE_MISINFERRED


def test_run_acquisition_loop_compositional_stops_immediately(monkeypatch):
    seeds = _make_examples(3)
    # n=DATA_INSUFFICIENT_RETRY_TARGET so this test exercises the genuine
    # hard-stop, not the low-data redirect that now intercepts COMPOSITIONAL
    # diagnoses when accumulated examples are below that threshold (see
    # test_run_acquisition_loop_compositional_low_data_redirects_to_reamplify).
    amplify_result = _make_amplify_result(rule="mixed rule", n=orchestrator.DATA_INSUFFICIENT_RETRY_TARGET)
    core = FakeCoreForAcquisition(amplify_results=[amplify_result])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=amplify_result, confirmed=True, attempts=1
        ),
    )
    notified = _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False)],
        diagnoses=[Diagnosis(remediation=Remediation.COMPOSITIONAL, raw_output="D")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")

    assert result.registered is False
    assert "compositional" in result.reason
    assert notified == ["mixed rule"]
    assert len(registry.added) == 0


def test_run_acquisition_loop_compositional_low_data_redirects_to_reamplify(monkeypatch):
    # Confirmed this session (docs/plans/phase4-amplify-grounding-investigation.md):
    # a real config_format run got diagnosed COMPOSITIONAL at round 1 with
    # only 6.9% survival_rate and genuinely malformed generated output --
    # not a real multi-rule signal, a low-data artifact. When accumulated
    # examples are below DATA_INSUFFICIENT_RETRY_TARGET, COMPOSITIONAL must
    # redirect to re-amplifying with more data instead of hard-stopping.
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="mixed rule", n=10)  # well below the 1500 threshold
    more = AmplifyResult(
        rule="mixed rule",
        examples=_make_examples(10) + [Example(query="extra", answer="extra_a")],
        n_requested=11, n_generated=11, n_survived=11, survival_rate=1.0,
    )
    core = FakeCoreForAcquisition(amplify_results=[more])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1
        ),
    )
    notified = _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.COMPOSITIONAL, raw_output="D")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")

    assert result.registered is True
    # Re-amplified with the escalated target, never notified the user of a
    # compositional diagnosis (that only happens on the genuine hard-stop path).
    assert core.amplify_n_targets == [orchestrator.DATA_INSUFFICIENT_RETRY_TARGET]
    assert notified == []
    assert result.remediation_rounds[0].remediation is Remediation.COMPOSITIONAL


def test_run_acquisition_loop_malformed_diagnosis_stops(monkeypatch):
    seeds = _make_examples(3)
    amplify_result = _make_amplify_result()
    core = FakeCoreForAcquisition(amplify_results=[amplify_result])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=amplify_result, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False)],
        diagnoses=[Diagnosis(remediation=None, raw_output="garbage")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")

    assert result.registered is False
    assert "malformed" in result.reason
    assert len(registry.added) == 0


def test_run_acquisition_loop_exhausts_remediation_rounds(monkeypatch):
    # 3 rounds, all gate failures. Diagnosis (and the resulting direct
    # core.amplify() call) happens on rounds 1 and 2 only -- the 3rd (last)
    # round breaks before diagnosing, since there's no remediation left to
    # apply.
    seeds = _make_examples(3)
    initial_result = _make_amplify_result(n=6)
    more1 = AmplifyResult(
        rule="rule v1", examples=_make_examples(6) + [Example("x1", "y1")],
        n_requested=7, n_generated=7, n_survived=7, survival_rate=1.0,
    )
    more2 = AmplifyResult(
        rule="rule v1", examples=_make_examples(6) + [Example("x1", "y1"), Example("x2", "y2")],
        n_requested=8, n_generated=8, n_survived=8, survival_rate=1.0,
    )
    core = FakeCoreForAcquisition(amplify_results=[more1, more2])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=initial_result, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=False), make_gate(passed=False)],
        diagnoses=[
            Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B"),
            Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B"),
        ],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", max_remediation_rounds=3,
    )

    assert result.registered is False
    assert "exhausted 3 remediation rounds" in result.reason
    assert len(result.remediation_rounds) == 2  # diagnosed on rounds 1 and 2; not round 3
    assert len(registry.added) == 0


# ---------------------------------------------------------------------------
# field_schema plumbing (A4 in docs/plans/agent-scope-demo-validation.md):
# the explicit-schema declaration must be forwarded to EVERY core.amplify()
# call the orchestrator (or its remediation helpers) makes, so the
# auto-confirm end-to-end agent_scope run doesn't silently fall back to the
# inference path and reproduce the copy-drift bugs (A2 motivation).
# ---------------------------------------------------------------------------

# A declared schema shape matching the agent_scope skill's
# AGENT_SCOPE_FIELD_SCHEMA (agent_scope_test.py) -- the real consumer of this
# plumbing. The dict's exact contents don't matter for these tests; the
# mocks only assert pass-through identity.
_SOME_FIELD_SCHEMA = {
    "action": {"kind": "enum", "values": {"grant_scope", "revoke_scope", "create_agent", "rotate_key", "set_ttl"}},
    "access": {"kind": "enum", "values": {"read", "write"}},
    "agent": {"kind": "copy"},
    "resource": {"kind": "copy"},
    "ttl": {"kind": "copy"},
}


def test_run_acquisition_loop_forwards_field_schema_to_initial_amplify(monkeypatch):
    # The auto_confirm_amplify=True branch hits core.amplify() directly
    # (bypassing amplify_with_confirmation). The declared schema must reach
    # that call as the field_schema kwarg, not be silently dropped.
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results=[make_gate(passed=True)])
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml",
        auto_confirm_amplify=True, field_schema=_SOME_FIELD_SCHEMA,
    )

    assert result.registered is True
    # Exactly one core.amplify() call (initial only); the schema was forwarded.
    assert core.amplify_field_schemas == [_SOME_FIELD_SCHEMA]


def test_run_acquisition_loop_forwards_field_schema_to_reamplify_and_merge(monkeypatch):
    # DATA_INSUFFICIENT remediation routes through _reamplify_and_merge,
    # which calls core.amplify() directly. The declared schema must reach
    # THAT call too, not just the initial one.
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="rule v1", n=5)
    more = AmplifyResult(
        rule="rule v1",
        examples=_make_examples(5) + [Example(query="extra", answer="extra_a")],
        n_requested=6, n_generated=6, n_survived=6, survival_rate=1.0,
    )
    # Two amplify calls expected when auto_confirm_amplify=True:
    # (1) the initial core.amplify() at the top of run_acquisition_loop,
    # (2) the DATA_INSUFFICIENT remediation's re-amplify via _reamplify_and_merge.
    # Provide BOTH results in order.
    core = FakeCoreForAcquisition(amplify_results=[first, more])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml",
        auto_confirm_amplify=True, field_schema=_SOME_FIELD_SCHEMA,
    )

    assert result.registered is True
    # BOTH calls received the schema: the initial auto-confirm amplify AND
    # the DATA_INSUFFICIENT remediation's re-amplify via _reamplify_and_merge.
    assert core.amplify_field_schemas == [_SOME_FIELD_SCHEMA, _SOME_FIELD_SCHEMA]

def test_run_acquisition_loop_forwards_field_schema_to_rule_misinferred_reamplify(monkeypatch):
    # The RULE_MISINFERRED auto-confirm path re-amplifies from scratch (no
    # rule_override). The schema must reach that call too.
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="wrong rule")
    reamplified = _make_amplify_result(rule="freshly inferred rule")
    core = FakeCoreForAcquisition(amplify_results=[first, reamplified])
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.RULE_MISINFERRED, raw_output="A")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml",
        auto_confirm_amplify=True, field_schema=_SOME_FIELD_SCHEMA,
    )

    assert result.registered is True
    # BOTH the initial amplify AND the RULE_MISINFERRED re-amplify received
    # the schema. Without this, the second call would silently fall back to
    # inference and re-misclassify the very fields A4 is trying to fix.
    assert core.amplify_field_schemas == [_SOME_FIELD_SCHEMA, _SOME_FIELD_SCHEMA]


def test_run_acquisition_loop_default_field_schema_none_is_passed_through(monkeypatch):
    # Backward-compat: when field_schema is omitted (default None), every
    # core.amplify() call must receive field_schema=None -- the FrozenCore
    # then falls back to its existing _detect_json_field_kinds inference
    # path, EXACTLY as before. Any caller not yet migrated to the new
    # keyword must continue to behave identically.
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="rule v1", n=5)
    more = AmplifyResult(
        rule="rule v1",
        examples=_make_examples(5) + [Example(query="extra", answer="extra_a")],
        n_requested=6, n_generated=6, n_survived=6, survival_rate=1.0,
    )
    core = FakeCoreForAcquisition(amplify_results=[first, more])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", auto_confirm_amplify=True,
    )

    assert result.registered is True
    # No schema declared -> field_schema=None reaches the underlying call(s),
    # so inference path is preserved end-to-end.
    assert core.amplify_field_schemas == [None, None]


class FakeCoreForReamplify:
    """Minimal fake exposing only what `_reamplify_and_merge` calls, so
    `extra_seen_queries` forwarding can be asserted directly without
    threading a whole `run_acquisition_loop` invocation."""

    def __init__(self, result: AmplifyResult):
        self.result = result
        self.received_extra_seen_queries = None

    def amplify(self, seed_examples, n_target, rule_override=None, field_schema=None,
                extra_seen_queries=None):
        self.received_extra_seen_queries = extra_seen_queries
        return self.result


class FakeLogger:
    def __init__(self):
        self.events: list = []

    def log(self, event: str, **fields):
        self.events.append((event, fields))


def test_reamplify_and_merge_forwards_accumulated_queries_as_extra_seen_queries():
    # Root-cause regression test for the bug documented in
    # docs/plans/agent-scope-demo-validation.md ("Open question for next
    # session"): a re-amplify call must not be able to burn its escalated
    # budget regenerating queries already present in the accumulated pool,
    # since those get silently dropped at the merge step below and a
    # narrow-vocabulary skill can end up starved of net-new training data
    # despite a large n_target.
    seeds = _make_examples(2)
    accumulated = _make_examples(5)  # the pool carried in from prior rounds
    more = AmplifyResult(
        rule="rule v1", examples=[Example(query="brand-new", answer="a")],
        n_requested=1500, n_generated=10, n_survived=1, survival_rate=0.1,
    )
    core = FakeCoreForReamplify(more)

    merged, survival_rate, mode, attempts = orchestrator._reamplify_and_merge(
        core, seeds, "rule v1", 100, accumulated,
    )

    assert core.received_extra_seen_queries == {e.query for e in accumulated}
    assert merged == accumulated + [Example(query="brand-new", answer="a")]


def test_reamplify_and_merge_unions_caller_supplied_extra_seen_queries():
    seeds = _make_examples(2)
    accumulated = _make_examples(3)
    more = AmplifyResult(
        rule="rule v1", examples=[], n_requested=100, n_generated=5, n_survived=0,
        survival_rate=0.0,
    )
    core = FakeCoreForReamplify(more)

    orchestrator._reamplify_and_merge(
        core, seeds, "rule v1", 100, accumulated, extra_seen_queries={"caller-supplied"},
    )

    assert core.received_extra_seen_queries == (
        {e.query for e in accumulated} | {"caller-supplied"}
    )


def test_reamplify_and_merge_logs_reamplify_merge_event_with_counts():
    seeds = _make_examples(2)
    accumulated = _make_examples(3)
    more = AmplifyResult(
        rule="rule v1",
        examples=[Example(query="new1", answer="a"), Example(query="new2", answer="b")],
        n_requested=100, n_generated=20, n_survived=2, survival_rate=0.1,
    )
    core = FakeCoreForReamplify(more)
    logger = FakeLogger()

    orchestrator._reamplify_and_merge(
        core, seeds, "rule v1", 100, accumulated, logger=logger,
    )

    assert len(logger.events) == 1
    event, fields = logger.events[0]
    assert event == "reamplify_merge"
    assert fields["n_before_merge"] == 3
    assert fields["n_new_survivors"] == 2
    assert fields["n_after_merge"] == 5
    assert fields["n_generated"] == 20


def test_reamplify_and_merge_logs_batch_failures_from_amplify_result():
    # batch_failures is a diagnostic FrozenCore.amplify() populates when a
    # generation batch parsed to zero examples (see
    # FrozenCore._classify_empty_batch_reason) -- confirm it flows through
    # to the reamplify_merge log event unmodified, so a stalled-growth run
    # can be distinguished from a persistent-generation-failure run without
    # re-running to capture raw output.
    seeds = _make_examples(2)
    accumulated = _make_examples(1)
    failures = [{"reason": "truncated_unrecoverable", "consecutive_count": 1}]
    more = AmplifyResult(
        rule="rule v1", examples=[], n_requested=100, n_generated=20, n_survived=0,
        survival_rate=0.0, batch_failures=failures,
    )
    core = FakeCoreForReamplify(more)
    logger = FakeLogger()

    orchestrator._reamplify_and_merge(core, seeds, "rule v1", 100, accumulated, logger=logger)

    event, fields = logger.events[0]
    assert event == "reamplify_merge"
    assert fields["batch_failures"] == failures


def test_reamplify_and_merge_no_logger_does_not_raise():
    seeds = _make_examples(2)
    accumulated = _make_examples(1)
    more = AmplifyResult(
        rule="rule v1", examples=[], n_requested=100, n_generated=1, n_survived=0,
        survival_rate=0.0,
    )
    core = FakeCoreForReamplify(more)

    # Default logger=None must not raise (maybe_log's whole point).
    orchestrator._reamplify_and_merge(core, seeds, "rule v1", 100, accumulated)


# ------------------------------------------------------------------
# Example-pool persistence + resume
#
# Regression coverage for a real incident: a Colab run's environment died
# mid-acquisition after building a 1413-example pool over ~5.5 hours: the
# session log had recorded n_before_merge/n_after_merge COUNTS at every
# step, but never the actual query/answer pairs, so nothing was resumable
# and a fresh run would have to re-amplify from zero at the same cost.
# ------------------------------------------------------------------

def test_snapshot_and_load_examples_roundtrip(tmp_path):
    examples = _make_examples(4)
    path = tmp_path / "pool.json"

    orchestrator._snapshot_examples(examples, path)
    loaded = orchestrator.load_examples_snapshot(path)

    assert loaded == examples


def test_snapshot_examples_no_path_does_not_raise():
    # Default examples_snapshot_path=None must not raise (mirrors maybe_log).
    orchestrator._snapshot_examples(_make_examples(2), None)


def test_run_acquisition_loop_resumes_from_initial_examples_skips_amplify(monkeypatch):
    seeds = _make_examples(3)
    resumed_pool = _make_examples(20)
    core = FakeCoreForAcquisition(amplify_results=[])  # would raise (pop from empty) if ever called

    def _fail_if_called(*a, **k):
        raise AssertionError("amplify_with_confirmation should not be called when resuming")

    monkeypatch.setattr(orchestrator.amplifier, "amplify_with_confirmation", _fail_if_called)
    _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results=[make_gate(passed=True)])
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", initial_examples=resumed_pool,
    )

    assert result.registered is True
    assert core.amplify_calls == []  # core.amplify() itself also never called
    assert len(registry.added) == 1
    # n_train now includes the merged-in seed examples (FINDINGS.md Episode
    # 18 / seed_accuracy structural fix) in addition to the amplified split.
    expected_split = int(len(resumed_pool) * (1 - orchestrator.DEFAULT_VAL_FRACTION))
    assert registry.added[0].n_train == expected_split + len(seeds)


def test_run_acquisition_loop_writes_examples_snapshot_after_initial_amplify(monkeypatch, tmp_path):
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result(n=10)])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results=[make_gate(passed=True)])
    registry = FakeRegistry()
    snapshot_path = tmp_path / "pool.json"

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", examples_snapshot_path=snapshot_path,
    )

    assert result.registered is True
    assert snapshot_path.exists()
    loaded = orchestrator.load_examples_snapshot(snapshot_path)
    assert len(loaded) == 10  # matches _make_amplify_result(n=10)'s example count


def test_run_acquisition_loop_updates_snapshot_after_reamplify(monkeypatch, tmp_path):
    seeds = _make_examples(3)
    first = _make_amplify_result(rule="rule v1", n=5)
    more = AmplifyResult(
        rule="rule v1",
        examples=_make_examples(5) + [Example(query="extra", answer="extra_a")],
        n_requested=6, n_generated=6, n_survived=6, survival_rate=1.0,
    )
    core = FakeCoreForAcquisition(amplify_results=[more])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )
    registry = FakeRegistry()
    snapshot_path = tmp_path / "pool.json"

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", examples_snapshot_path=snapshot_path,
    )

    assert result.registered is True
    loaded = orchestrator.load_examples_snapshot(snapshot_path)
    # Snapshot reflects the state AFTER the reamplify_merge (5 + 1 new =
    # 6), not the stale pre-merge count from the initial amplify (5) --
    # confirms the snapshot is updated at every examples-reassignment
    # point, not just the first one.
    assert len(loaded) == 6


def test_run_acquisition_loop_merges_real_seeds_into_train_not_val(monkeypatch):
    """Hand-verification of the seed_accuracy structural fix (FINDINGS.md
    Episode 18): FrozenCore.amplify()'s own dedup (`seen_queries` seeded
    with the literal seed queries) guarantees no amplified example ever
    reproduces a seed's query text, so without merging seeds back in at the
    train/val split, seeds get ZERO training exposure even though
    check_registration_gate's seed_accuracy is measured directly against
    them. This exercises the REAL orchestrator code path (not a
    reimplementation) against the REAL production pool and the REAL 31
    agent_scope seeds -- same discipline as the weight-identity check
    (test_trainer.py) and the loss-reweighting hand-test
    (test_loss_reweighting.py): verify the actual fix against real data
    before any training time is spent on it.

    Checks the three invariants required before any sweep may launch:
    (a) every seed query appears in train_pairs, (b) no seed query leaks
    into val_pairs, (c) the train set grew by exactly len(SEEDS) with no
    duplicate queries anywhere in it."""
    from agent_scope_test import SEEDS

    pool = json.loads(
        Path("docs/analysis/examples_pool_cleaned_snapshot_2026-08-15.json").read_text(encoding="utf-8")
    )
    real_pool_examples = [Example(query=e["query"], answer=e["answer"]) for e in pool]

    captured: dict = {}

    def _capture_train(model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device="cpu"):
        captured["train_pairs"] = train_pairs
        captured["val_pairs"] = val_pairs
        return FakeTrainResult()

    core = FakeCoreForAcquisition()
    _patch_acquisition_scaffolding(monkeypatch, SEEDS, gate_results=[make_gate(passed=True)])
    monkeypatch.setattr(orchestrator, "train", _capture_train)
    registry = FakeRegistry()

    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml",
        initial_examples=real_pool_examples, seeds=SEEDS,
    )

    assert result.registered is True
    train_pairs = captured["train_pairs"]
    val_pairs = captured["val_pairs"]
    train_queries = [q for q, _a in train_pairs]
    val_queries = {q for q, _a in val_pairs}
    seed_queries = [s.query for s in SEEDS]

    # (a) every seed query now appears in train_pairs
    missing = [q for q in seed_queries if q not in train_queries]
    assert missing == [], f"seeds missing from train_pairs: {missing}"

    # (b) no seed query leaks into val_pairs (would leak the gate's own eval set)
    leaked = [q for q in seed_queries if q in val_queries]
    assert leaked == [], f"seeds leaked into val_pairs: {leaked}"

    # (c) train set grew by exactly len(SEEDS), with no duplicate queries at all
    split_idx = max(1, int(len(real_pool_examples) * (1 - orchestrator.DEFAULT_VAL_FRACTION)))
    assert len(train_pairs) == split_idx + len(SEEDS)
    assert len(train_queries) == len(set(train_queries)), "duplicate query found in train_pairs"


# ---------------------------------------------------------------------------
# run_acquisition_loop -- frequency-dispatch wiring (Episode 50: dispatch_
# remediation wired in so a gate failure auto-remediates or stops, with no
# human step in between). Dispatch-logic only -- dispatch_remediation
# itself is monkeypatched here (already covered end-to-end against real
# captured data in test_remediation_dispatch.py); these tests are about
# run_acquisition_loop's OWN control flow: does it call dispatch at the
# right point, merge+continue-train+re-gate on auto-apply, stop cleanly on
# NEEDS_MANUAL_REVIEW, fall through to core-diagnosis when dispatch has
# nothing to say, and cap runaway auto-remediation.
# ---------------------------------------------------------------------------


def make_gate_with_val_failures(passed: bool, n_val_failures: int = 1) -> GateResult:
    return GateResult(
        passed=passed,
        seed_accuracy=1.0,
        val_accuracy=0.5,
        seed_accuracy_threshold=0.9,
        val_accuracy_threshold=0.8,
        failed_seed_examples=[],
        failed_val_examples=[
            (f"val query {i}", f"expected{i}", f"got{i}") for i in range(n_val_failures)
        ],
    )


def _fake_thin_cell(mechanism: FrequencyBiasMechanism) -> ThinCell:
    return ThinCell(
        field="agent",
        action="read|grant_scope",
        expected="monitor",
        got="monitoring",
        seeds=["0", "1"],
        expected_occurrences_under_action=2,
        expected_total_occurrences=32,
        got_occurrences_under_action=9,
        got_total_occurrences=46,
        frequency_direction="higher",
        mechanism=mechanism,
        example_query="add a monitoring agent with name 'monitor' to the logs repo",
    )


def _fake_auto_applied(new_query="grant the billing agent read access to the product repo for 5d"):
    cell = _fake_thin_cell(FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP)
    synthesis = SynthesisResult(
        field=cell.field, action=cell.action, value=cell.expected,
        examples=[{"query": new_query, "answer": '{"action": "grant_scope", "agent": "billing"}'}],
        verification=SynthesisVerification(
            duplicates_within_new=[], duplicates_vs_existing_pool=[], val_leakage=[],
            cell_count_before=0, cell_count_after=1, all_checks_pass=True,
        ),
    )
    return CellDispatch(
        cell=cell, mechanism=FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value,
        validated=True, validated_by="Episode 43",
        outcome=DispatchOutcome.AUTO_APPLIED, synthesis=synthesis,
    )


def _fake_needs_manual_review():
    cell = _fake_thin_cell(FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION)
    return CellDispatch(
        cell=cell, mechanism=FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value,
        validated=False, validated_by="Episodes 45, 47 -- both failed",
        outcome=DispatchOutcome.NEEDS_MANUAL_REVIEW, synthesis=None,
    )


def _fake_needs_manual_review_second_cell():
    """A SECOND, distinct manual-review cell (ttl_numeric_confusion, a
    different field/expected/got than `_fake_needs_manual_review`'s
    near_lexical_competition one) -- mirrors Episode 55's real seed 2 data,
    whose round 1 had THREE co-occurring cells at once (1 auto-applied +
    2 needs-manual-review), not just the 2-cell case Episode 53 first
    confirmed."""
    cell = ThinCell(
        field="ttl",
        action="write|grant_scope",
        expected="5min",
        got="5h",
        seeds=["2", "27"],
        expected_occurrences_under_action=1,
        expected_total_occurrences=11,
        got_occurrences_under_action=3,
        got_total_occurrences=5,
        frequency_direction="lower",
        mechanism=FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION,
        example_query="give the review agent write access to the secrets repo with ttl 6h",
    )
    return CellDispatch(
        cell=cell, mechanism=FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION.value,
        validated=False, validated_by="unpiloted",
        outcome=DispatchOutcome.NEEDS_MANUAL_REVIEW, synthesis=None,
    )


def test_run_acquisition_loop_dispatch_disabled_by_default_never_calls_dispatch(monkeypatch):
    """enable_frequency_dispatch defaults to False -- dispatch_remediation
    must never even be called, so every pre-existing caller (agent_scope's
    own run scripts, the eval harness, `organism chat`) is unaffected."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )

    def _boom(*a, **k):
        raise AssertionError("dispatch_remediation must not be called when enable_frequency_dispatch=False")

    monkeypatch.setattr(orchestrator, "dispatch_remediation", _boom)
    registry = FakeRegistry()

    result = run_acquisition_loop(core, registry, "organ_2m.yaml", "training.yaml")

    assert result.registered is True


def test_run_acquisition_loop_dispatch_auto_applies_merges_and_regates_then_passes(monkeypatch):
    """A validated (never_trained_value_gap) cell: dispatch merges its
    synthesized example into the pool, CONTINUES training from the
    just-trained checkpoint (never a fresh TinyLM init -- the sequential
    fine-tune pattern), re-gates, and registers -- no human step, no call
    to diagnose_gate_failure at all."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    # Two gate calls share the SAME queue-popping gate_fn (captured once by
    # run_acquisition_loop): the main round (fails, with val failures to
    # diagnose) and the dispatch loop's re-gate after merging (passes).
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate_with_val_failures(passed=False), make_gate(passed=True)],
    )

    def _boom_diagnose(*a, **k):
        raise AssertionError("diagnose_gate_failure must not be reached when dispatch auto-applies")

    monkeypatch.setattr(orchestrator, "diagnose_gate_failure", _boom_diagnose)

    dispatch_report = DispatchReport(skill_name="test_skill", audit=None, dispatched=[_fake_auto_applied()])
    dispatch_calls = []

    def _dispatch(skill_name, pool, failures):
        dispatch_calls.append((skill_name, list(pool), list(failures)))
        return dispatch_report

    monkeypatch.setattr(orchestrator, "dispatch_remediation", _dispatch)

    checkpoint_reload_calls = []

    def _fake_reload(checkpoint_path, device):
        checkpoint_reload_calls.append(checkpoint_path)
        return "reloaded_model"

    monkeypatch.setattr(orchestrator, "load_checkpoint_model", _fake_reload)

    train_calls = []

    def _fake_train(model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device="cpu"):
        train_calls.append((model, list(train_pairs)))
        return FakeTrainResult(checkpoint_path=f"fake/checkpoint/{len(train_calls)}.pt")

    monkeypatch.setattr(orchestrator, "train", _fake_train)

    registry = FakeRegistry()
    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", enable_frequency_dispatch=True, min_dispatch_pool_size=0,
    )

    assert result.registered is True
    assert len(dispatch_calls) == 1
    # dispatch called with the round's train pool and (query, expected, got, seed) failures,
    # tagged "r{dispatch_round}_{position}" so cross-round pooling (Episode 56) can
    # distinguish occurrences across rounds, not just within one
    _, _pool, failures = dispatch_calls[0]
    assert failures == [("val query 0", "expected0", "got0", "r0_0")]
    # checkpoint reload happened -- continuing training, not a fresh init
    assert len(checkpoint_reload_calls) == 1
    # the second train() call (the dispatch-driven one) trained on the
    # ORIGINAL pool PLUS the synthesized example, not just the new example alone
    assert len(train_calls) == 2
    dispatch_train_pairs = train_calls[1][1]
    assert ("grant the billing agent read access to the product repo for 5d",
            '{"action": "grant_scope", "agent": "billing"}') in dispatch_train_pairs
    assert len(registry.added) == 1


def test_run_acquisition_loop_dispatch_needs_manual_review_stops_and_surfaces_diagnosis(monkeypatch):
    """A near_lexical_competition-shaped diagnosis (unvalidated) must stop
    the acquisition loop immediately -- never falls back to
    diagnose_gate_failure, never auto-applies anything -- and the reported
    failure reason must name the mechanism and the cell (field/action/
    expected/got), not just say "failed"."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate_with_val_failures(passed=False)],
    )

    def _boom_diagnose(*a, **k):
        raise AssertionError("diagnose_gate_failure must not be reached after NEEDS_MANUAL_REVIEW")

    monkeypatch.setattr(orchestrator, "diagnose_gate_failure", _boom_diagnose)

    dispatch_report = DispatchReport(skill_name="test_skill", audit=None, dispatched=[_fake_needs_manual_review()])
    monkeypatch.setattr(orchestrator, "dispatch_remediation", lambda skill_name, pool, failures: dispatch_report)

    train_call_count = {"n": 0}

    def _train_once(model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device="cpu"):
        train_call_count["n"] += 1
        if train_call_count["n"] > 1:
            raise AssertionError("train() must not be called again -- nothing was auto-applied")
        return FakeTrainResult()

    monkeypatch.setattr(orchestrator, "train", _train_once)

    registry = FakeRegistry()
    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", enable_frequency_dispatch=True, min_dispatch_pool_size=0,
    )

    assert result.registered is False
    assert "NEEDS_MANUAL_REVIEW" in result.reason
    assert "near_lexical_competition" in result.reason
    assert "monitor" in result.reason and "monitoring" in result.reason
    assert len(registry.added) == 0


def test_run_acquisition_loop_dispatch_auto_applied_proceeds_despite_co_occurring_manual_review(monkeypatch):
    """Policy (changed 2026-09-18, Episode 52): a validated cell must merge
    and dispatch even when an UNVALIDATED cell is diagnosed in the SAME
    round -- the old policy let any manual-review cell block the whole
    round, including an already-validated fix, which Episode 52's real-data
    diagnosis (FINDINGS.md) confirmed was the actual reason a real seed
    (Episode 50's seed 0) never reached a second round at all. Both cells
    must still be logged (dispatch_decision for each, plus
    dispatch_manual_review_deferred for the one that didn't block) -- never
    silently dropped."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate_with_val_failures(passed=False), make_gate(passed=True)],
    )

    def _boom_diagnose(*a, **k):
        raise AssertionError("diagnose_gate_failure must not be reached when dispatch auto-applies")

    monkeypatch.setattr(orchestrator, "diagnose_gate_failure", _boom_diagnose)

    dispatch_report = DispatchReport(
        skill_name="test_skill", audit=None,
        dispatched=[_fake_auto_applied(), _fake_needs_manual_review()],
    )
    monkeypatch.setattr(orchestrator, "dispatch_remediation", lambda skill_name, pool, failures: dispatch_report)
    monkeypatch.setattr(orchestrator, "load_checkpoint_model", lambda checkpoint_path, device: "reloaded_model")

    train_calls = []

    def _fake_train(model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device="cpu"):
        train_calls.append(list(train_pairs))
        return FakeTrainResult(checkpoint_path=f"fake/checkpoint/{len(train_calls)}.pt")

    monkeypatch.setattr(orchestrator, "train", _fake_train)

    logger = FakeLogger()
    registry = FakeRegistry()
    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", enable_frequency_dispatch=True, min_dispatch_pool_size=0, logger=logger,
    )

    # merged and continued training -- did NOT stop on the co-occurring
    # manual-review cell.
    assert result.registered is True
    assert len(train_calls) == 2
    assert ("grant the billing agent read access to the product repo for 5d",
            '{"action": "grant_scope", "agent": "billing"}') in train_calls[1]

    events_by_name = {}
    for event, fields in logger.events:
        events_by_name.setdefault(event, []).append(fields)

    # both cells were still diagnosed and logged, never silently dropped
    assert len(events_by_name.get("dispatch_decision", [])) == 2
    decided_mechanisms = {f["mechanism"] for f in events_by_name["dispatch_decision"]}
    assert decided_mechanisms == {
        FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value,
        FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value,
    }
    # the manual-review cell is flagged as DEFERRED, not as a terminal stop
    assert "dispatch_stopped_manual_review" not in events_by_name
    deferred = events_by_name.get("dispatch_manual_review_deferred", [])
    assert len(deferred) == 1
    assert deferred[0]["mechanisms"] == [FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value]
    assert len(events_by_name.get("dispatch_merge", [])) == 1


def test_run_acquisition_loop_dispatch_three_cell_co_occurrence_merges_one_defers_two(monkeypatch):
    """Regression test for Episode 55's real seed 2 data: round 1 found
    THREE co-occurring cells at once (never_trained_value_gap, validated;
    semantic_confusion and ttl_numeric_confusion, both unvalidated) -- the
    corrected policy (Episode 53) must still merge the one validated cell
    and defer BOTH unvalidated ones in a single dispatch_manual_review_
    deferred event, not just the 2-cell case Episode 53's own test first
    covered."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate_with_val_failures(passed=False), make_gate(passed=True)],
    )

    def _boom_diagnose(*a, **k):
        raise AssertionError("diagnose_gate_failure must not be reached when dispatch auto-applies")

    monkeypatch.setattr(orchestrator, "diagnose_gate_failure", _boom_diagnose)

    manual_cell_1 = _fake_needs_manual_review()
    manual_cell_2 = _fake_needs_manual_review_second_cell()
    dispatch_report = DispatchReport(
        skill_name="test_skill", audit=None,
        dispatched=[_fake_auto_applied(), manual_cell_1, manual_cell_2],
    )
    monkeypatch.setattr(orchestrator, "dispatch_remediation", lambda skill_name, pool, failures: dispatch_report)
    monkeypatch.setattr(orchestrator, "load_checkpoint_model", lambda checkpoint_path, device: "reloaded_model")
    monkeypatch.setattr(
        orchestrator, "train",
        lambda model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device="cpu": FakeTrainResult(),
    )

    logger = FakeLogger()
    registry = FakeRegistry()
    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", enable_frequency_dispatch=True, min_dispatch_pool_size=0, logger=logger,
    )

    assert result.registered is True

    events_by_name = {}
    for event, fields in logger.events:
        events_by_name.setdefault(event, []).append(fields)

    # all THREE cells diagnosed and logged, never silently dropped
    assert len(events_by_name.get("dispatch_decision", [])) == 3
    decided_mechanisms = {f["mechanism"] for f in events_by_name["dispatch_decision"]}
    assert decided_mechanisms == {
        FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value,
        FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value,
        FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION.value,
    }
    # never stopped terminally -- both unvalidated cells were deferred, not blocking
    assert "dispatch_stopped_manual_review" not in events_by_name
    deferred = events_by_name.get("dispatch_manual_review_deferred", [])
    assert len(deferred) == 1
    assert set(deferred[0]["mechanisms"]) == {
        FrequencyBiasMechanism.NEAR_LEXICAL_COMPETITION.value,
        FrequencyBiasMechanism.TTL_NUMERIC_CONFUSION.value,
    }
    # exactly one cell (the validated one) actually merged
    assert len(events_by_name.get("dispatch_merge", [])) == 1
    assert events_by_name["dispatch_merge"][0]["mechanisms"] == [FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value]


def test_run_acquisition_loop_dispatch_cross_round_pooling_recovers_product_production(monkeypatch):
    """Regression test for Episode 56's real-GPU-validated finding,
    reproduced with the REAL dispatch_remediation/audit_pool_frequency
    (not mocked) over Episode 43's actual pre-fix pool + Episode 40's
    actual real failures: `resource` `product`->`production` occurs only
    ONCE within round 1 alone (silently dropped -- never clears
    RECURRENCE_THRESHOLD on its own) but recurs a second time in round 2,
    after `metric`/`metrics` (recurring twice within round 1 alone) merges
    and the model is retrained. Pooled across rounds (Episode 56's fix),
    the SECOND product/production occurrence now clears the bar and a real
    dispatcher auto-applies it -- exactly what Episodes 54/56 measured on
    all 4 real GPU seeds (0, 1, 2, 4)."""
    train_pool, _val_pool = _episode43_pre_fix_pool()
    train_examples = [Example(query=e["query"], answer=e["answer"]) for e in train_pool]

    # Round 1: metric recurs twice (clears the bar, auto-applies); product
    # occurs only ONCE (silently dropped -- audit_pool_frequency never even
    # reports a single-occurrence pattern as a thin cell).
    metric_a = EPISODE40_METRIC_PRODUCT_FAILURES[0][:3]  # metric, seed "0"
    metric_b = EPISODE40_METRIC_PRODUCT_FAILURES[2][:3]  # metric, seed "1"
    product_a = EPISODE40_METRIC_PRODUCT_FAILURES[1][:3]  # product, seed "1" -- alone, once
    round1_gate = GateResult(
        passed=False, seed_accuracy=1.0, val_accuracy=0.7,
        seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8,
        failed_seed_examples=[], failed_val_examples=[metric_a, metric_b, product_a],
    )
    # Round 2 (after the metric-only merge+retrain): the SAME real product
    # query fails again -- a genuine second real occurrence, not fabricated.
    round2_gate = GateResult(
        passed=False, seed_accuracy=1.0, val_accuracy=0.75,
        seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8,
        failed_seed_examples=[], failed_val_examples=[product_a],
    )
    round3_gate = GateResult(
        passed=True, seed_accuracy=1.0, val_accuracy=0.95,
        seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8,
        failed_seed_examples=[], failed_val_examples=[],
    )

    dispatch_calls = []

    def _tracking_dispatch_remediation(skill_name, pool, failures):
        dispatch_calls.append(list(failures))
        return dispatch_remediation(skill_name, pool, failures)  # the REAL function, not a stub

    monkeypatch.setattr(orchestrator, "dispatch_remediation", _tracking_dispatch_remediation)
    monkeypatch.setattr(orchestrator, "load_checkpoint_model", lambda checkpoint_path, device: "reloaded_model")
    monkeypatch.setattr(orchestrator, "Organ", lambda checkpoint_path, device="cpu": "organ_stub")
    monkeypatch.setattr(orchestrator, "calibrate_confidence", lambda organ, val_pairs: FakeCalibration())

    train_call_count = {"n": 0}

    def _fake_train(model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device="cpu"):
        train_call_count["n"] += 1
        return FakeTrainResult(checkpoint_path=f"fake/checkpoint/{train_call_count['n']}.pt")

    monkeypatch.setattr(orchestrator, "train", _fake_train)

    gate_queue = [round2_gate, round3_gate]

    def _fake_gate_fn(model, tokenizer, seeds, val_examples, device):
        return gate_queue.pop(0)

    logger = FakeLogger()
    core = FakeCoreForAcquisition()
    outcome = orchestrator._run_frequency_dispatch_remediation(
        core=core, registry=FakeRegistry(), skill_name="agent_scope",
        seeds=[], val_examples=[], val_pairs=[], tokenizer="tokenizer",
        train_config="train_config", checkpoint_dir=Path("fake/checkpoints"), device="cpu",
        gate_fn=_fake_gate_fn, gate_result=round1_gate, train_examples=train_examples,
        train_result=FakeTrainResult(checkpoint_path="fake/round1.pt"),
        survival_rate=None, amplify_mode=None, amplify_synthesis_attempts=0,
        remediation_rounds=[], round_number=1, max_dispatch_rounds=3, logger=logger,
    )

    # 2 real dispatch_remediation calls: round 1 (metric only recurs) and
    # round 2 (metric residual reclassified + product now recurring via
    # cross-round pooling).
    assert len(dispatch_calls) == 2
    round1_failures_seen, round2_failures_seen = dispatch_calls

    assert len(round1_failures_seen) == 3
    assert [f[3] for f in round1_failures_seen] == ["r0_0", "r0_1", "r0_2"]

    # round 2's call is POOLED -- round 1's 3 failures are still present,
    # uniquely tagged, plus round 2's 1 new failure, never overwriting or
    # losing a prior round's evidence.
    assert len(round2_failures_seen) == 4
    tags = [f[3] for f in round2_failures_seen]
    assert tags == ["r0_0", "r0_1", "r0_2", "r1_0"]
    assert len(set(tags)) == 4

    events_by_name = {}
    for event, fields in logger.events:
        events_by_name.setdefault(event, []).append(fields)
    product_decisions = [
        f for f in events_by_name.get("dispatch_decision", []) if f["cell_expected"] == "product"
    ]
    assert len(product_decisions) == 1
    assert product_decisions[0]["outcome"] == "auto_applied"
    assert product_decisions[0]["mechanism"] == FrequencyBiasMechanism.NEVER_TRAINED_VALUE_GAP.value

    # 2 real merges: the metric fix (round 1) and the product fix (round 2)
    assert len(events_by_name.get("dispatch_merge", [])) == 2

    assert outcome.result is not None
    assert outcome.result.registered is True


def test_run_acquisition_loop_dispatch_falls_through_to_core_diagnosis_when_nothing_recurs(monkeypatch):
    """dispatch_remediation returning an EMPTY dispatched list (nothing
    recurring this round) must fall through to the existing
    diagnose_gate_failure path, exactly as if enable_frequency_dispatch
    were False -- dispatch is silent, not wrong, when it has nothing to
    diagnose."""
    seeds = _make_examples(3)
    initial_result = _make_amplify_result(n=6)
    more1 = AmplifyResult(
        rule="rule v1", examples=_make_examples(6) + [Example("x1", "y1")],
        n_requested=7, n_generated=7, n_survived=7, survival_rate=1.0,
    )
    core = FakeCoreForAcquisition(amplify_results=[more1])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=initial_result, confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate_with_val_failures(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )

    empty_report = DispatchReport(skill_name="test_skill", audit=None, dispatched=[])
    dispatch_calls = []

    def _dispatch(skill_name, pool, failures):
        dispatch_calls.append(1)
        return empty_report

    monkeypatch.setattr(orchestrator, "dispatch_remediation", _dispatch)

    registry = FakeRegistry()
    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml", enable_frequency_dispatch=True, min_dispatch_pool_size=0,
    )

    assert len(dispatch_calls) == 1  # dispatch WAS tried
    assert result.registered is True  # ...but core-diagnosis's DATA_INSUFFICIENT path resolved it


def test_run_acquisition_loop_dispatch_cap_hit_stops_with_reason(monkeypatch):
    """A mechanism that keeps recurring after every validated auto-fix
    must not loop forever -- capped at max_dispatch_rounds real retrain
    attempts, then a terminal, clearly-labeled failure (never silently
    falls back to core-diagnosis after burning the cap)."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1
        ),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds,
        gate_results=[make_gate_with_val_failures(passed=False)],
    )

    def _boom_diagnose(*a, **k):
        raise AssertionError("diagnose_gate_failure must not be reached while the dispatch cap is still live")

    monkeypatch.setattr(orchestrator, "diagnose_gate_failure", _boom_diagnose)

    # Every dispatch call reports the SAME auto-applied cell -- simulates a
    # mechanism that keeps recurring even after its validated fix is applied.
    dispatch_report = DispatchReport(skill_name="test_skill", audit=None, dispatched=[_fake_auto_applied()])
    dispatch_call_count = {"n": 0}

    def _dispatch(skill_name, pool, failures):
        dispatch_call_count["n"] += 1
        return dispatch_report

    monkeypatch.setattr(orchestrator, "dispatch_remediation", _dispatch)
    monkeypatch.setattr(orchestrator, "load_checkpoint_model", lambda checkpoint_path, device: "reloaded_model")

    train_call_count = {"n": 0}

    def _fake_train(model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir, device="cpu"):
        train_call_count["n"] += 1
        return FakeTrainResult(checkpoint_path=f"fake/checkpoint/{train_call_count['n']}.pt")

    monkeypatch.setattr(orchestrator, "train", _fake_train)
    # Every re-gate still fails -- the recurring-mechanism scenario.
    monkeypatch.setattr(
        orchestrator, "check_registration_gate",
        lambda *a, **k: make_gate_with_val_failures(passed=False),
    )

    registry = FakeRegistry()
    result = run_acquisition_loop(
        core, registry, "organ_2m.yaml", "training.yaml",
        enable_frequency_dispatch=True, min_dispatch_pool_size=0, max_dispatch_rounds=2,
    )

    assert result.registered is False
    assert "exhausted 2 frequency-dispatch" in result.reason
    assert dispatch_call_count["n"] == 2  # diagnosed once per real retrain attempt, capped at 2
    # main round's train() (1) + 2 capped dispatch-driven retrains = 3;
    # _fake_train replaces the scaffolding's train() stub entirely, so it
    # counts every call, not just the dispatch-driven ones.
    assert train_call_count["n"] == 3
    assert len(registry.added) == 0


# --- frozen val split + per-round gate_failures logging (Episode 66 follow-up) ---

def _two_round_data_insufficient_run(monkeypatch, tmp_path, val_path, logger=None, pre_val=None):
    """Round 1 on a 20-example pool fails; DATA_INSUFFICIENT grows the pool to
    40; round 2 fails again (exhausts max_remediation_rounds=2). Returns the
    val_examples each round's gate saw."""
    seeds = _make_examples(3)
    first = _make_amplify_result(n=20)
    more_ex = [Example(query=f"q{i}", answer=f"a{i}") for i in range(20)] + [
        Example(query=f"new{i}", answer=f"n{i}") for i in range(20)
    ]
    more = AmplifyResult(rule="rule v1", examples=more_ex, n_requested=40, n_generated=40,
                         n_survived=40, survival_rate=1.0)
    core = FakeCoreForAcquisition(amplify_results=[more])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=first, confirmed=True, attempts=1),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds, gate_results=[],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )
    seen_val = []

    def gate_fn(model, tokenizer, seeds_, val_examples, device):
        seen_val.append([e.query for e in val_examples])
        return GateResult(
            passed=False, seed_accuracy=1.0, val_accuracy=0.5,
            seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8,
            failed_val_examples=[(val_examples[0].query, "gold", "got")],
        )

    result = run_acquisition_loop(
        core, FakeRegistry(), "organ_2m.yaml", "training.yaml",
        max_remediation_rounds=2, gate_fn=gate_fn, logger=logger,
        val_examples_path=val_path, val_fraction=0.25,
    )
    return result, seen_val


def test_frozen_val_identical_across_rounds_and_written_once(monkeypatch, tmp_path):
    val_path = tmp_path / "val.json"
    _, seen_val = _two_round_data_insufficient_run(monkeypatch, tmp_path, val_path)
    assert len(seen_val) == 2
    assert seen_val[0] == seen_val[1]  # pool grew 20 -> 40 yet val did not move
    assert [e.query for e in orchestrator.load_examples_snapshot(val_path)] == seen_val[0]


def test_frozen_val_loaded_from_existing_file_and_excluded_from_train(monkeypatch, tmp_path):
    val_path = tmp_path / "val.json"
    pinned = [Example(query="q3", answer="a3"), Example(query="q4", answer="a4")]
    orchestrator._snapshot_examples(pinned, val_path)
    _, seen_val = _two_round_data_insufficient_run(monkeypatch, tmp_path, val_path)
    assert seen_val == [["q3", "q4"], ["q3", "q4"]]


def test_without_val_path_split_is_still_positional(monkeypatch, tmp_path):
    _, seen_val = _two_round_data_insufficient_run(monkeypatch, tmp_path, None)
    assert seen_val[0] != seen_val[1]  # old behavior preserved (opt-in fix)


def test_gate_failures_logged_for_every_round(monkeypatch, tmp_path):
    logger = FakeLogger()
    _two_round_data_insufficient_run(monkeypatch, tmp_path, tmp_path / "v.json", logger=logger)
    rounds = [f["round"] for e, f in logger.events if e == "gate_failures"]
    assert rounds == [1, 2]
    assert all(f["failed_val_examples"] for e, f in logger.events if e == "gate_failures")
    assert [e for e, _ in logger.events].count("val_split") == 2


# --- min-pool-size gate on frequency dispatch (Episode 69 follow-up) ---

def _real_ep69_round1():
    """The ACTUAL Episode 69 round-1 evidence: the 100-example pool the
    kernel trained on and the 153 val failures its gate recorded (committed
    under docs/analysis/phase3-remediation-experiments/)."""
    import json as _json
    d = Path(__file__).resolve().parents[2] / "docs" / "analysis" / "phase3-remediation-experiments"
    pool = [Example(query=e["query"], answer=e["answer"])
            for e in _json.loads((d / "agent_scope_ep69_kaggle_pool.json").read_text(encoding="utf-8"))]
    events = [_json.loads(l) for l in (d / "agent_scope_ep69_kaggle_session.jsonl").read_text(encoding="utf-8").splitlines()]
    first = next(e for e in events if e["event"] == "gate_failures" and e["round"] == 1)
    return pool, [tuple(x) for x in first["failed_val_examples"]]


def test_real_ep69_round1_evidence_precondition_classifier_finds_actionable_cells():
    """Precondition for the next test: on the real 100-example pool, the REAL
    dispatch_remediation does find validated, auto-appliable cells -- i.e.
    without the gate, dispatch would act (as it did in Episode 69)."""
    from organism.loop.remediation_dispatch import dispatch_remediation
    pool, failures = _real_ep69_round1()
    assert len(pool) == 100 and len(failures) == 153
    tagged = [(q, e, g, f"r0_{i}") for i, (q, e, g) in enumerate(failures)]
    report = dispatch_remediation("agent_scope", pool, tagged)
    assert len(report.auto_applied()) >= 1


def test_dispatch_skipped_and_escalation_proceeds_on_real_100_example_pool(monkeypatch):
    pool, failures = _real_ep69_round1()
    seeds = _make_examples(3)
    reamp_examples = pool + [Example(query=f"new{i}", answer=f"n{i}") for i in range(1500)]
    core = FakeCoreForAcquisition(amplify_results=[AmplifyResult(
        rule="r", examples=reamp_examples, n_requested=1500, n_generated=1500, n_survived=1500,
        survival_rate=1.0)])
    _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results=[])

    def _boom(*a, **k):
        raise AssertionError("dispatch_remediation must NOT run below min_dispatch_pool_size")

    monkeypatch.setattr(orchestrator, "dispatch_remediation", _boom)
    monkeypatch.setattr(orchestrator, "diagnose_gate_failure", _boom)  # escalation is unconditional
    gates = []

    def gate_fn(model, tokenizer, seeds_, val_examples, device):
        gates.append(len(gates) + 1)
        if len(gates) == 1:
            return GateResult(passed=False, seed_accuracy=1.0, val_accuracy=0.04,
                              seed_accuracy_threshold=0.9, val_accuracy_threshold=0.8,
                              failed_val_examples=failures)
        return make_gate(passed=True, seed_accuracy=1.0, val_accuracy=0.9)

    logger = FakeLogger()
    result = run_acquisition_loop(
        core, FakeRegistry(), "organ_2m.yaml", "training.yaml", seeds=seeds, skill_name="test_skill",
        auto_confirm_amplify=True, initial_examples=pool, gate_fn=gate_fn,
        enable_frequency_dispatch=True, logger=logger,
    )

    assert result.registered is True and gates == [1, 2]
    # escalated straight to the 1500 target, with the pool's real evidence passed in
    assert core.amplify_n_targets == [orchestrator.DATA_INSUFFICIENT_RETRY_TARGET]
    names = [e for e, _ in logger.events]
    assert "dispatch_skipped_small_pool" in names and "dispatch_decision" not in names
    skip = next(f for e, f in logger.events if e == "dispatch_skipped_small_pool")
    assert skip["pool_size"] == 100 and skip["min_dispatch_pool_size"] == orchestrator.MIN_DISPATCH_POOL_SIZE
    assert result.remediation_rounds[0].remediation is Remediation.DATA_INSUFFICIENT


@pytest.mark.parametrize("pool_n,dispatch_expected", [(9, False), (10, True), (1339, True)])
def test_dispatch_gate_only_triggers_strictly_below_threshold(monkeypatch, pool_n, dispatch_expected):
    """Boundary behaviour with a small explicit threshold (10): pool 9 is
    skipped, pool >= 10 dispatches. 1339 (the recorded smart_home resume /
    Episode 50 pool scale) against the REAL default threshold also dispatches."""
    seeds = _make_examples(3)
    pool = _make_examples(pool_n)
    core = FakeCoreForAcquisition(amplify_results=[AmplifyResult(
        rule="r", examples=pool + _make_examples(pool_n + 5), n_requested=1, n_generated=1,
        n_survived=1, survival_rate=1.0)])
    _patch_acquisition_scaffolding(
        monkeypatch, seeds, gate_results=[make_gate_with_val_failures(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )
    calls = []
    monkeypatch.setattr(orchestrator, "dispatch_remediation",
                        lambda *a, **k: (calls.append(1), DispatchReport(skill_name="t", audit=None, dispatched=[]))[1])
    kwargs = {} if pool_n == 1339 else {"min_dispatch_pool_size": 10}
    run_acquisition_loop(
        core, FakeRegistry(), "organ_2m.yaml", "training.yaml", seeds=seeds, skill_name="test_skill",
        auto_confirm_amplify=True, initial_examples=pool, enable_frequency_dispatch=True, **kwargs,
    )
    assert bool(calls) is dispatch_expected


def test_gate_is_inert_when_dispatch_disabled(monkeypatch):
    """enable_frequency_dispatch=False (default, every non-dispatch caller):
    the small-pool branch never engages -- core diagnosis path is untouched."""
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result(n=5)])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=_make_amplify_result(n=5), confirmed=True, attempts=1),
    )
    _patch_acquisition_scaffolding(
        monkeypatch, seeds, gate_results=[make_gate(passed=False), make_gate(passed=True)],
        diagnoses=[Diagnosis(remediation=Remediation.DATA_INSUFFICIENT, raw_output="B")],
    )
    logger = FakeLogger()
    result = run_acquisition_loop(core, FakeRegistry(), "organ_2m.yaml", "training.yaml", logger=logger)
    assert result.registered is True
    assert "dispatch_skipped_small_pool" not in [e for e, _ in logger.events]
    assert result.remediation_rounds[0].raw_diagnosis_output == "B"


def test_run_acquisition_loop_passes_train_supervisor_only_when_factory_given(monkeypatch):
    seeds = _make_examples(3)
    core = FakeCoreForAcquisition(amplify_results=[_make_amplify_result()])
    monkeypatch.setattr(
        orchestrator.amplifier, "amplify_with_confirmation",
        lambda core, seed_examples, n_target, **k: AmplificationOutcome(
            result=core.amplify_results[0], confirmed=True, attempts=1),
    )
    _patch_acquisition_scaffolding(monkeypatch, seeds, gate_results=[make_gate(passed=True)] * 2)
    calls = []
    monkeypatch.setattr(orchestrator, "train", lambda *a, **k: calls.append(k) or FakeTrainResult())
    monkeypatch.setattr(orchestrator, "TrainConfig", type("TC", (), {
        "from_yaml": staticmethod(lambda path: type("C", (), {"seed": 0, "max_epochs": 150})())}))

    run_acquisition_loop(core, FakeRegistry(), "organ_2m.yaml", "training.yaml")
    assert "supervisor" not in calls[0]  # default path unchanged

    made = []
    sup = object()
    run_acquisition_loop(core, FakeRegistry(), "organ_2m.yaml", "training.yaml",
                         train_supervisor_factory=lambda rnd, planned: made.append((rnd, planned)) or sup,
                         supervisor_train_kwargs={"hard_max_epochs": 300})
    assert calls[1]["supervisor"] is sup and calls[1]["hard_max_epochs"] == 300
    assert made[0][0] == 1
