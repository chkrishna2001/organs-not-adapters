"""Episode 68: agent names are canonical BARE form ("qa", never "qa-agent").
Covers the generation-prompt constraint, the validator, the targeted
synthesizer, resumed-pool re-validation, and the committed frozen val set.
Also pins gate.py's val_accuracy to the trainer's exact_match_accuracy."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent_scope_test import AGENT_SCOPE_FIELD_SCHEMA, SEEDS  # noqa: E402
from organism.core.frozen_core import Example, FrozenCore  # noqa: E402
from organism.loop import gate as gate_mod  # noqa: E402
from organism.loop.pool_frequency_audit import (  # noqa: E402
    _DEFAULT_FILLERS,
    synthesize_targeted_examples,
)
from organism.organs import trainer  # noqa: E402

_spec = importlib.util.spec_from_file_location("acquire_cli", ROOT / "scripts" / "acquire_cli.py")
acquire_cli = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("acquire_cli", acquire_cli)
_spec.loader.exec_module(acquire_cli)

VAL_PATH = ROOT / "data" / "frozen_val" / "agent_scope_val_examples.json"


def _ex(query, **answer):
    return Example(query=query, answer=json.dumps(answer))


def _validator():
    return FrozenCore._build_json_field_validator(
        list(SEEDS), field_kinds=FrozenCore._normalize_field_schema(AGENT_SCOPE_FIELD_SCHEMA)
    )


# --- validator (defense in depth) ---

def test_validator_rejects_suffixed_agent_even_though_it_is_a_query_substring():
    v = _validator()
    q = "grant the qa-agent write access to the prod repo"
    assert not v(_ex(q, action="grant_scope", agent="qa-agent", resource="prod", access="write"))


def test_validator_accepts_bare_agent_for_same_query():
    v = _validator()
    q = "grant the qa-agent write access to the prod repo"
    assert v(_ex(q, action="grant_scope", agent="qa", resource="prod", access="write"))


def test_validator_still_rejects_non_substring_agent():
    v = _validator()
    assert not v(_ex("grant the qa agent read access to the prod repo",
                     action="grant_scope", agent="qax", resource="prod", access="read"))


def test_schema_forbid_suffix_is_preserved_and_validated():
    assert FrozenCore._normalize_field_schema(AGENT_SCOPE_FIELD_SCHEMA)["agent"]["forbid_suffix"] == "-agent"
    with pytest.raises(ValueError):
        FrozenCore._normalize_field_schema({"agent": {"kind": "copy", "forbid_suffix": ""}})


# --- generation prompt constraint ---

def test_generation_hint_tells_the_generator_never_to_emit_the_suffix():
    hint = FrozenCore._render_closed_field_hints(FrozenCore._normalize_field_schema(AGENT_SCOPE_FIELD_SCHEMA))
    assert hint is not None
    assert '"agent" must be the bare name' in hint and 'never end it with "-agent"' in hint


def test_hint_without_suffix_constraint_is_unchanged_enum_only_text():
    hint = FrozenCore._render_closed_field_hints(
        FrozenCore._normalize_field_schema({"access": {"kind": "enum", "values": {"read", "write"}}, "agent": {"kind": "copy"}})
    )
    assert hint.startswith("Some fields in these worked examples are a CLOSED set")
    assert "Canonical spelling" not in hint


# --- targeted synthesizer (the deterministic generator in this repo) ---

@pytest.mark.parametrize("action", ["grant_scope", "revoke_scope", "rotate_key", "set_ttl"])
def test_synthesizer_never_emits_suffixed_agent_across_many_samples(action):
    n = len(_DEFAULT_FILLERS["agent"])
    seen = 0
    for resource in ("repo", "logs", "billing", "secrets"):
        res = synthesize_targeted_examples(("resource", resource, action), [], n_examples=n)
        for e in res.examples:
            agent = json.loads(e["answer"])["agent"]
            assert not agent.endswith("-agent"), e
            seen += 1
    assert seen == 4 * n


def test_synthesizer_refuses_a_suffixed_agent_cell():
    with pytest.raises(ValueError, match="non-canonical"):
        synthesize_targeted_examples(("agent", "auditor-agent", "set_ttl"), [])


# --- resumed pool is re-validated ---

def test_resumed_pool_drops_suffixed_rows_and_keeps_bare_ones():
    good = _ex("update the qa-agent's repo grant to expire in 5d", action="set_ttl", agent="qa", resource="repo", ttl="5d")
    bad = _ex("update the qa-agent's repo grant to expire in 5d ", action="set_ttl", agent="qa-agent", resource="repo", ttl="5d")
    kept, dropped = acquire_cli.filter_pool_to_schema([good, bad], list(SEEDS), AGENT_SCOPE_FIELD_SCHEMA)
    assert kept == [good] and dropped == [bad]
    assert acquire_cli.filter_pool_to_schema([bad], list(SEEDS), None) == ([bad], [])


# --- committed frozen val set ---

def test_committed_frozen_val_set_is_canonical_disjoint_from_seeds_and_stable():
    data = json.loads(VAL_PATH.read_text(encoding="utf-8"))
    exs = [Example(query=d["query"], answer=d["answer"]) for d in data]
    assert len(exs) == 160 and len({e.query for e in exs}) == 160
    v = _validator()
    assert all(v(e) for e in exs)
    assert not {e.query for e in exs} & {s.query for s in SEEDS}
    assert not any(json.loads(e.answer)["agent"].endswith("-agent") for e in exs)


def test_orchestrator_reuses_the_committed_val_file_verbatim(tmp_path, monkeypatch):
    from organism.loop.orchestrator import load_examples_snapshot
    loaded = load_examples_snapshot(VAL_PATH)
    assert [e.query for e in loaded] == [d["query"] for d in json.loads(VAL_PATH.read_text(encoding="utf-8"))]


# --- gate.py: val_accuracy is exactly trainer.exact_match_accuracy (locked-file exception check) ---

@pytest.mark.parametrize("n_val", [0, 1, 7])
def test_gate_val_accuracy_equals_trainer_exact_match_accuracy(monkeypatch, n_val):
    def fake_generate(model, tokenizer, query, device):
        return query.upper() if hash(query) % 2 else query  # deterministic-per-process mix of right/wrong

    monkeypatch.setattr(gate_mod, "generate_answer", fake_generate)
    monkeypatch.setattr(trainer, "generate_answer", fake_generate)
    val = [Example(query=f"q{i}", answer=(f"q{i}" if i % 3 else f"Q{i}")) for i in range(n_val)]
    seeds = [Example(query="s", answer="s")]
    res = gate_mod.check_registration_gate(None, None, seeds, val, "cpu")
    expected = trainer.exact_match_accuracy(None, None, [(e.query, e.answer) for e in val], "cpu")
    assert res.val_accuracy == expected
    assert len(res.failed_val_examples) == n_val - round(expected * n_val) if n_val else res.failed_val_examples == []
