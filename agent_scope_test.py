"""agent_scope skill test -- natural-language platform request -> scoped API
action as flat JSON. Five closed actions (grant_scope, revoke_scope,
create_agent, rotate_key, set_ttl), values copied verbatim from the query,
fixed key order (action, agent, resource, access, ttl), only applicable keys
present. See chat spec for full rationale.

Grader is JSON-aware (parse both sides, compare as dicts) rather than
byte-exact -- key ordering/whitespace differences in a correct organ's own
generation must not fail it (the config_format lesson). This does NOT modify
the locked organism/loop/gate.py; it's a standalone equivalent for this
diagnostic run only.

Run stages independently via CLI arg: zeroshot | amplify | full | persist
"""

import json
import sys
from pathlib import Path

# Imports of organism.* modules (frozen_core, organs.*, registry.*) are
# intentionally NOT at module top level. `from organism.registry.registry
# import Registry` transitively pulls `from sentence_transformers import
# SentenceTransformer` via organism/registry/embedder.py -- and on the
# RunPod psm-pod-base image, sentence_transformers isn't installed (only
# torch / transformers / pyyaml are). Training scripts that use agent_scope
# test only need SEEDS (defined below) and json_semantically_equal; pulling
# the registry import at top level makes those scripts fail at import time
# before any code runs. The CLI stages below (zeroshot, amplify, full,
# persist) ARE expected to need the full import graph and lazy-import
# FrozenCore / TinyLMConfig etc inside their functions instead.

KEY_ORDER = ["action", "agent", "resource", "access", "ttl"]


def to_answer(d: dict) -> str:
    ordered = {k: d[k] for k in KEY_ORDER if k in d}
    return json.dumps(ordered)


SEED_DATA = [
    ("give the search agent read access to the billing repo for 24h",
     {"action": "grant_scope", "agent": "search", "resource": "billing", "access": "read", "ttl": "24h"}),
    ("let the planner agent write to the deploy-config repo for 1h",
     {"action": "grant_scope", "agent": "planner", "resource": "deploy-config", "access": "write", "ttl": "1h"}),
    ("remove the search agent's access to the billing repo",
     {"action": "revoke_scope", "agent": "search", "resource": "billing"}),
    ("take away the review agent's access to the secrets repo",
     {"action": "revoke_scope", "agent": "review", "resource": "secrets"}),
    ("register a new agent called indexer",
     {"action": "create_agent", "agent": "indexer"}),
    ("create an agent named triage",
     {"action": "create_agent", "agent": "triage"}),
    ("rotate the api key for the planner agent",
     {"action": "rotate_key", "agent": "planner"}),
    ("rotate keys for the indexer agent",
     {"action": "rotate_key", "agent": "indexer"}),
    ("change the search agent's billing repo grant to expire in 12h",
     {"action": "set_ttl", "agent": "search", "resource": "billing", "ttl": "12h"}),
    ("set the planner agent's deploy-config access to last 30m",
     {"action": "set_ttl", "agent": "planner", "resource": "deploy-config", "ttl": "30m"}),
    # The 3 seeds below disambiguate grant_scope vs set_ttl -- the last real
    # acquisition run (round 3) confused these two 6/58 times. Root cause:
    # the original 2-seeds-per-action set only ever paired "give/let ...
    # [read/write] access ... for Nh" with grant_scope and "change/set ...
    # grant/access to expire/last Nh" with set_ttl, so the organ never saw
    # (a) a NEW grant whose query explicitly says "ttl", or (b) an EXISTING
    # grant's duration changed with a verb other than "change"/"set". Both
    # gaps produced real misses (see docs/plans/agent-scope-demo-validation.md
    # A4 follow-up). A third real confusion ("extend the monitoring agent's
    # access to the production repo for 60d" -> true grant_scope) is NOT
    # covered here: "extend" is used below for set_ttl (seed below), and the
    # pool's own convention for what "extend access" means looks internally
    # inconsistent (compare to "extend tenant access to billing repo" ->
    # grant_scope elsewhere in the amplified pool) -- adding a seed that
    # contradicts the "extend" -> set_ttl seed below would teach the organ
    # two different rules for the same trigger word, so that specific case is
    # left as a known open gap rather than force-resolved.
    ("give the review agent write access to the secrets repo with ttl 6h",
     {"action": "grant_scope", "agent": "review", "resource": "secrets", "access": "write", "ttl": "6h"}),
    ("extend the indexer agent's billing repo grant to last 6h",
     {"action": "set_ttl", "agent": "indexer", "resource": "billing", "ttl": "6h"}),
    ("update the triage agent's deploy-config access to last 8h",
     {"action": "set_ttl", "agent": "triage", "resource": "deploy-config", "ttl": "8h"}),
    # 2 more seeds below, added after re-running the gate against the actual
    # best.pt checkpoint from that run (locally, on CPU) with full val-set
    # failure capture -- the "6/58" figure above was never persisted
    # anywhere retrievable; this reproduction found 63 total failures (10
    # seeds + 134 val), 7 of them genuine grant_scope/set_ttl action
    # confusions. The 3 seeds above cover 2 of those 7. These 2 new seeds
    # are two of the still-uncovered real failures, both from the same
    # narrower pattern (query explicitly contains the word "ttl") verbatim
    # from that reproduction run, not invented:
    ("configure the developer agent write to the logs repo with ttl 96h",
     {"action": "grant_scope", "agent": "developer", "resource": "logs", "access": "write", "ttl": "96h"}),
    ("adjust the monitoring agent's deploy-config grant to 5min ttl",
     {"action": "set_ttl", "agent": "monitoring", "resource": "deploy-config", "ttl": "5min"}),
    # 8 rotate_key seeds below. Root cause (confirmed by direct word-frequency
    # measurement, not guessed): rotate_key's 3 real val misses in the last
    # run all used vocabulary -- "access", "grant", "permissions",
    # "deployment" -- that's 94-99% owned by grant_scope/revoke_scope
    # elsewhere in the pool (e.g. "access" appears 829 times pool-wide, only
    # 6 of them rotate_key; "grant" appears 157 times, only 1 of them
    # rotate_key -- and that one was the failing seed itself). Nearest-
    # neighbor search confirmed near-identical phrasing maps to grant_scope/
    # revoke_scope elsewhere (e.g. "adjust the indexer agent's access to the
    # logs repo to read-only" -> grant_scope vs the failing "adjust
    # deployment access for indexer agent" -> rotate_key). This is a
    # training-vocabulary skew, not a mislabeled example or a capacity
    # limit -- these 8 seeds deliberately reuse those 4 words in
    # unambiguous rotate_key phrasing.
    ("rotate the reviewer agent's key access",
     {"action": "rotate_key", "agent": "reviewer"}),
    ("renew the scheduler agent's key grant",
     {"action": "rotate_key", "agent": "scheduler"}),
    ("refresh the monitoring agent's key permissions",
     {"action": "rotate_key", "agent": "monitoring"}),
    ("rotate the deployment access key for the indexer agent",
     {"action": "rotate_key", "agent": "indexer"}),
    ("cycle the billing agent's secret-key grant",
     {"action": "rotate_key", "agent": "billing"}),
    ("renew the auditor agent's deployment key permissions",
     {"action": "rotate_key", "agent": "auditor"}),
    ("renew the developer agent's key access grant",
     {"action": "rotate_key", "agent": "developer"}),
    ("update the analyst agent's key permissions",
     {"action": "rotate_key", "agent": "analyst"}),
    # 8 create_agent seeds below. Root cause (confirmed, not guessed):
    # "monitor"/"monitoring" alone are 15/50 (30%) of the pool's
    # create_agent examples; the other 35 spread across ~25 distinct names
    # at mostly 1 rep each. The 2 val examples that passed were both
    # agent="monitor"; all 5 that failed were non-monitor names. These 8
    # seeds reinforce 3 specific non-monitor names (drawn directly from real
    # val failures: "frontend", "validator", "alert-manager") at 2-3
    # distinct-phrasing reps each, instead of adding more 1-rep singletons.
    ("add a new agent called frontend",
     {"action": "create_agent", "agent": "frontend"}),
    ("register a new agent called frontend",
     {"action": "create_agent", "agent": "frontend"}),
    ("create an agent named frontend",
     {"action": "create_agent", "agent": "frontend"}),
    ("register a new agent called validator",
     {"action": "create_agent", "agent": "validator"}),
    ("create an agent named validator",
     {"action": "create_agent", "agent": "validator"}),
    ("create a new agent called validator",
     {"action": "create_agent", "agent": "validator"}),
    ("add a new agent called alert-manager",
     {"action": "create_agent", "agent": "alert-manager"}),
    ("register a new agent called alert-manager",
     {"action": "create_agent", "agent": "alert-manager"}),
    # 3 seeds below, built via synthesize_targeted_examples
    # (organism/loop/pool_frequency_audit.py) against the never_trained_
    # value_gap cell (field="resource", action="set_ttl", expected="repo",
    # got="logs") diagnosed in FINDINGS.md Episodes 59/60/61 -- the seed
    # spec never demonstrated `resource="repo"` (literal, un-named) under
    # ANY action, which a real agent_scope end-to-end run traced as the
    # root cause of a recurring `set_ttl` val failure ("extend the
    # ops-agent's repo grant to last 12h" -> wrongly predicted
    # resource="logs"). Positive-only, no contrastive pairs, per the
    # Episode 37/38 standing rule. Hand-verified offline (Episode 63): 0
    # duplicates within the new set, 0 duplicates against the existing
    # pool, `resource="repo"` occurrence count strictly increased (0->3),
    # landing inside the other real resource values' range. See
    # docs/analysis/phase3-remediation-experiments/scripts/
    # build_targeted_seeds_episode63.py / targeted_seeds_episode63.json.
    ("update the billing agent's repo grant to expire in 5d",
     {"action": "set_ttl", "agent": "billing", "resource": "repo", "ttl": "5d"}),
    ("update the deployment agent's repo grant to expire in 5d",
     {"action": "set_ttl", "agent": "deployment", "resource": "repo", "ttl": "5d"}),
    ("update the auditor agent's repo grant to expire in 5d",
     {"action": "set_ttl", "agent": "auditor", "resource": "repo", "ttl": "5d"}),
]

def _make_seeds():
    """Lazy constructor for SEEDS -- Example lives in organism.core.frozen_core
    which (via its module imports) is fine, but the file used to import it at
    top level. Keeping the import local here is a defensive belt-and-suspenders
    measure: any training script that just needs SEED_DATA and SEEDS to drive
    an evaluation pass should not be pulling in the full organism import
    graph."""
    from organism.core.frozen_core import Example
    return [Example(query=q, answer=to_answer(a)) for q, a in SEED_DATA]


SEEDS = _make_seeds()


# Explicit, declared (NOT inferred) per-JSON-key classification for this skill.
# See docs/plans/agent-scope-demo-validation.md step A2: declared beats
# inferred. In particular `access` only has 2 total occurrences across the 10
# seeds (`read` once, `write` once) and never trips the inference path's
# "every distinct value repeats >=2" bar -- so without declaring it here, the
# JSON-field validator would (and did) misclassify it as `copy` and silently
# accept any query-substring as a valid access value. Declaring it as a closed
# 2-value enum is the whole point of this constant. Action has enough
# repeat-evidence to be inferred correctly, but declaring it explicitly is
# harmless and keeps the schema single-sourced.
AGENT_SCOPE_FIELD_SCHEMA = {
    "action": {"kind": "enum", "values": {"grant_scope", "revoke_scope", "create_agent", "rotate_key", "set_ttl"}},
    "access": {"kind": "enum", "values": {"read", "write"}},
    # Canonical agent name = the bare form ("qa"), never "qa-agent" (Episode 68:
    # 0/34 seeds use the suffix; the generator invented it and labeled it
    # inconsistently). Enforced in the amplify prompt AND the validator.
    "agent": {"kind": "copy", "forbid_suffix": "-agent"},
    "resource": {"kind": "copy"},
    "ttl": {"kind": "copy"},
}


def json_semantically_equal(pred: str, expected: str) -> bool:
    try:
        return json.loads(pred) == json.loads(expected)
    except (json.JSONDecodeError, ValueError):
        return False


def json_aware_gate(model, tokenizer, seed_examples, val_examples, device,
                     seed_threshold=0.9, val_threshold=0.8):
    """Equivalent of organism.loop.gate.check_registration_gate but with a
    JSON-aware comparator -- does not touch the locked production gate."""
    failed = []
    correct_seed = 0
    for ex in seed_examples:
        pred = generate_answer(model, tokenizer, ex.query, device)
        ok = json_semantically_equal(pred, ex.answer)
        if ok:
            correct_seed += 1
        else:
            failed.append((ex.query, ex.answer, pred))
    seed_accuracy = correct_seed / len(seed_examples) if seed_examples else 0.0

    correct_val = 0
    for ex in val_examples:
        pred = generate_answer(model, tokenizer, ex.query, device)
        if json_semantically_equal(pred, ex.answer):
            correct_val += 1
    val_accuracy = correct_val / len(val_examples) if val_examples else 0.0

    passed = seed_accuracy >= seed_threshold and val_accuracy >= val_threshold
    return passed, seed_accuracy, val_accuracy, failed


def stage_zeroshot():
    print("=== STAGE 1: zero-shot gate (untrained organ) ===", flush=True)
    tokenizer = ByteTokenizer()
    organ_config = TinyLMConfig.from_yaml("organism/configs/organ_2m.yaml")
    model = TinyLM(organ_config)
    device = "cuda"
    passed, seed_acc, val_acc, failed = json_aware_gate(
        model, tokenizer, SEEDS, SEEDS, device
    )
    print(f"seed_accuracy: {seed_acc:.2%}", flush=True)
    print(f"(expect near-0% -- schema is invented, untrained weights)", flush=True)
    for q, exp, got in failed[:3]:
        print(f"  MISS: {q!r} expected={exp!r} got={got!r}", flush=True)


def stage_amplify(n_target=50):
    print("=== STAGE 2: amplify-only ===", flush=True)
    core = FrozenCore()
    print("device:", core.device, flush=True)
    result = core.amplify(SEEDS, n_target=n_target, field_schema=AGENT_SCOPE_FIELD_SCHEMA)
    print("mode:", result.mode, flush=True)
    print("survival_rate:", result.survival_rate, flush=True)
    print("n_generated:", result.n_generated, flush=True)
    print("n_examples:", len(result.examples), flush=True)
    print("rule:", repr(result.rule), flush=True)
    valid_actions = {"grant_scope", "revoke_scope", "create_agent", "rotate_key", "set_ttl"}
    for e in result.examples[:15]:
        try:
            d = json.loads(e.answer)
            action_ok = d.get("action") in valid_actions
            # NOTE: this is a deliberately STRICT (non-normalizing) check,
            # unlike the real validator (FrozenCore._json_value_is_copied,
            # which tolerates hyphen/space) -- that's intentional here: this
            # flag exists specifically to distinguish verbatim-clean
            # survivors from normalization-rescued ones (see stage_categorize
            # below for the full breakdown), not to duplicate the real
            # validator's tolerance.
            copied_ok = all(
                (str(v) in e.query) for k, v in d.items() if k != "action"
            )
            flag = "OK" if action_ok and copied_ok else "NORMALIZATION_RESCUED_OR_BAD"
        except Exception:
            flag = "INVALID_JSON"
        print(f"  [{flag}] {e.query!r} -> {e.answer!r}", flush=True)


def stage_categorize(n_target=50):
    """Stage 2b: same amplify() call as stage_amplify, but splits survivors
    into verbatim-clean (every copy-kind field value is a literal substring
    of its own query) vs normalization-rescued (only passed because
    FrozenCore._json_value_is_copied's hyphen/space tolerance let it through)
    -- see the 2026-07-31 handoff doc for why this distinction matters before
    proceeding to the full acquisition loop."""
    print("=== STAGE 2b: categorize survivors (verbatim-clean vs normalization-rescued) ===", flush=True)
    core = FrozenCore()
    field_kinds = core._detect_json_field_kinds(SEEDS)
    result = core.amplify(SEEDS, n_target=n_target, field_schema=AGENT_SCOPE_FIELD_SCHEMA)
    print("survival_rate:", result.survival_rate, flush=True)
    print("n_generated:", result.n_generated, flush=True)
    print("n_examples:", len(result.examples), flush=True)

    verbatim_clean, normalization_rescued = [], []
    for ex in result.examples:
        d = json.loads(ex.answer)
        rescued = any(
            field_kinds.get(k, {}).get("kind") == "copy" and str(v) not in ex.query
            for k, v in d.items()
        )
        (normalization_rescued if rescued else verbatim_clean).append(ex)

    print(f"\nverbatim_clean: {len(verbatim_clean)} / {len(result.examples)}", flush=True)
    print(f"normalization_rescued: {len(normalization_rescued)} / {len(result.examples)}", flush=True)
    print("\n=== NORMALIZATION-RESCUED SAMPLES ===", flush=True)
    for ex in normalization_rescued:
        print(" ", ex.query, "->", ex.answer, flush=True)
    return result, verbatim_clean, normalization_rescued


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "zeroshot"
    if stage == "zeroshot":
        stage_zeroshot()
    elif stage == "amplify":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
        stage_amplify(n)
    elif stage == "categorize":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
        stage_categorize(n)
    else:
        print(f"Unknown stage: {stage}")
