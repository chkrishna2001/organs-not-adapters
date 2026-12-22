from organism.core.frozen_core import FrozenCore
from organism.loop.diagnosis import Remediation, diagnose_gate_failure
from organism.loop.gate import GateResult


def make_gate_result(failed_examples) -> GateResult:
    return GateResult(
        passed=False,
        seed_accuracy=0.0,
        val_accuracy=0.5,
        seed_accuracy_threshold=0.9,
        val_accuracy_threshold=0.8,
        failed_seed_examples=failed_examples,
    )


class FakeCoreGenerate:
    def __init__(self, raw_output: str):
        self.raw_output = raw_output
        self.calls = 0

    def generate(self, prompt, temperature=0.0, max_new_tokens=4):
        self.calls += 1
        return self.raw_output


def test_diagnose_parses_each_valid_letter():
    gate = make_gate_result([("q", "expected", "actual")])
    for letter, remediation in [
        ("A", Remediation.RULE_MISINFERRED),
        ("B", Remediation.DATA_INSUFFICIENT),
        ("C", Remediation.CAPACITY_INSUFFICIENT),
        ("D", Remediation.COMPOSITIONAL),
    ]:
        core = FakeCoreGenerate(letter)
        diagnosis = diagnose_gate_failure(core, "some rule", gate)
        assert diagnosis.remediation == remediation
        assert core.calls == 1


def test_diagnose_accepts_lowercase_letter():
    gate = make_gate_result([("q", "expected", "actual")])
    core = FakeCoreGenerate("b")
    diagnosis = diagnose_gate_failure(core, "some rule", gate)
    assert diagnosis.remediation == Remediation.DATA_INSUFFICIENT


def test_diagnose_malformed_output_fails_safe_to_none():
    gate = make_gate_result([("q", "expected", "actual")])
    for bad_output in ["A.", "The answer is B", "AB", "", "E", "  "]:
        core = FakeCoreGenerate(bad_output)
        diagnosis = diagnose_gate_failure(core, "some rule", gate)
        assert diagnosis.remediation is None


def test_diagnose_limits_examples_shown_and_grounds_in_evidence(monkeypatch):
    many_failures = [(f"q{i}", f"exp{i}", f"act{i}") for i in range(10)]
    gate = make_gate_result(many_failures)

    captured = {}

    class CapturingCore:
        def generate(self, prompt, temperature=0.0, max_new_tokens=4):
            captured["prompt"] = prompt
            return "A"

    diagnose_gate_failure(CapturingCore(), "some rule", gate, max_examples_shown=3)
    # only the first 3 failures should be grounded in the prompt, not all 10
    assert "q0" in captured["prompt"]
    assert "q2" in captured["prompt"]
    assert "q3" not in captured["prompt"]


def test_diagnose_real_model_produces_valid_letter(frozen_core: FrozenCore):
    # Smoke test against the real core: obvious "partial learning" failure
    # pattern (organ gets the right length/shape but wrong digits) should at
    # least produce a syntactically valid single-letter output.
    gate = make_gate_result(
        [
            ("Convert 2020-01-15", "15-01-2020", "15-01-2021"),
            ("Convert 2018-07-24", "24-07-2018", "24-07-2019"),
        ]
    )
    diagnosis = diagnose_gate_failure(
        frozen_core, "Reorder the date fields to DD-MM-YYYY.", gate
    )
    assert diagnosis.remediation is not None
    assert isinstance(diagnosis.remediation, Remediation)
    frozen_core.assert_weights_unchanged()


# --- shuffle_options (Ep82 pilot position-bias control) -------------------------------

from organism.core import prompts  # noqa: E402
from organism.loop.diagnosis import shuffled_option_order  # noqa: E402


class RecordingCore:
    def __init__(self, raw_output: str):
        self.raw_output = raw_output
        self.prompts: list[str] = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=4):
        self.prompts.append(prompt)
        return self.raw_output


def test_flag_off_reproduces_old_menu_exactly():
    gate = make_gate_result([("q", "expected", "actual")])
    core = RecordingCore("B")
    diagnosis = diagnose_gate_failure(core, "some rule", gate)
    old = prompts.DIAGNOSE_PROMPT_TEMPLATE.format(
        system=prompts.DIAGNOSE_SYSTEM_PROMPT, rule="some rule",
        failure_block=__import__("organism.loop.diagnosis", fromlist=["x"]).render_failure_block(gate),
    )
    assert core.prompts == [old]
    assert diagnosis.remediation == Remediation.DATA_INSUFFICIENT
    assert diagnosis.option_order is None and diagnosis.displayed_letter is None
    # identity order is byte-identical to the legacy system prompt
    assert prompts.shuffled_diagnose_system_prompt(("A", "B", "C", "D")) == prompts.DIAGNOSE_SYSTEM_PROMPT


def test_flag_on_maps_displayed_letter_back_to_remediation():
    gate = make_gate_result([("q", "expected", "actual")])
    original = {"A": Remediation.RULE_MISINFERRED, "B": Remediation.DATA_INSUFFICIENT,
                "C": Remediation.CAPACITY_INSUFFICIENT, "D": Remediation.COMPOSITIONAL}
    marker = {"A": "mis-inferred", "B": "Not enough training data", "C": "lacks capacity", "D": "two or more"}
    for call_index in range(6):
        order = shuffled_option_order("rep20", call_index)
        for pos, displayed in enumerate("ABCD"):
            core = RecordingCore(displayed)
            d = diagnose_gate_failure(core, "r", gate, shuffle_options=True, shuffle_seed="rep20",
                                      call_index=call_index)
            assert d.option_order == order
            assert d.displayed_letter == displayed
            assert d.remediation == original[order[pos]]
            # the displayed line for this letter really carries that option's text
            line = next(ln for ln in core.prompts[0].splitlines() if ln.startswith(f"{displayed}: "))
            assert marker[order[pos]] in line


def test_shuffle_is_reproducible_and_varies_and_garbage_is_malformed():
    assert shuffled_option_order("rep20", 3) == shuffled_option_order("rep20", 3)
    assert len({shuffled_option_order("rep20", i) for i in range(20)}) > 1
    gate = make_gate_result([("q", "e", "a")])
    for raw in ("E", "AB", "", "a b"):
        d = diagnose_gate_failure(RecordingCore(raw), "r", gate, shuffle_options=True, shuffle_seed="s")
        assert d.remediation is None and d.displayed_letter is None


def test_shuffle_requires_seed():
    import pytest
    with pytest.raises(ValueError):
        diagnose_gate_failure(RecordingCore("A"), "r", make_gate_result([("q", "e", "a")]), shuffle_options=True)
