"""Runs ON the RunPod GPU pod, from /workspace after the repo is staged
there. Drives the real, non-interactive end-to-end acquisition loop for the
agent_scope skill (elicit-seeds is skipped -- seeds are already known and
supplied directly -- amplify -> train -> gate -> hot-register), using the
declared AGENT_SCOPE_FIELD_SCHEMA (docs/plans/agent-scope-demo-validation.md
step A4) so the JSON-field validator enforces the closed-enum `action`/
`access` fields instead of falling back to seed-repeat-count inference.

Also passes a JSON-aware `gate_fn` (see `json_aware_gate` below) instead of
letting `run_acquisition_loop` fall back to its default
`check_registration_gate` -- that default is [LOCKED] byte-exact
`pred == answer` comparison, which would spuriously fail agent_scope's flat-
JSON answers on trivial formatting differences (key order, incidental
whitespace) even when an organ's answer is semantically correct. This
mirrors agent_scope_test.py's own `json_aware_gate` standalone diagnostic,
now wired into the real production loop via the general `gate_fn` parameter
added to `run_acquisition_loop` for exactly this purpose -- gate.py itself
is never modified.

Writes a compact JSON summary to /workspace/agent_scope_acquisition_result.json
and exits 0 if the organ registered, 1 otherwise -- the caller (the local
launcher script) uses the exit code to decide whether to pull back the
trained checkpoint/registry card.
"""
import json
import os
import sys

from organism.core.frozen_core import FrozenCore
from organism.loop.gate import (
    DEFAULT_SEED_ACCURACY_THRESHOLD,
    DEFAULT_VAL_ACCURACY_THRESHOLD,
    GateResult,
)
from organism.loop.orchestrator import (
    DEFAULT_MAX_REMEDIATION_ROUNDS,
    load_examples_snapshot,
    run_acquisition_loop,
)
from organism.loop.session_log import SessionLogger
from organism.organs.trainer import generate_answer
from organism.registry.registry import Registry

from agent_scope_test import SEEDS, AGENT_SCOPE_FIELD_SCHEMA


def _json_semantically_equal(pred: str, expected: str) -> bool:
    try:
        return json.loads(pred) == json.loads(expected)
    except (json.JSONDecodeError, ValueError):
        return False


def json_aware_gate(
    model,
    tokenizer,
    seed_examples,
    val_examples,
    device,
    seed_accuracy_threshold: float = DEFAULT_SEED_ACCURACY_THRESHOLD,
    val_accuracy_threshold: float = DEFAULT_VAL_ACCURACY_THRESHOLD,
) -> GateResult:
    """Drop-in equivalent of organism.loop.gate.check_registration_gate, but
    compares answers by parsing both sides as JSON and comparing as dicts
    instead of exact string equality -- key ordering/whitespace differences
    in a correct organ's own generation must not fail it. Same signature and
    return type (a real GateResult) as the locked original, so it plugs
    straight into run_acquisition_loop's `gate_fn` parameter and everything
    downstream (hot-registration, diagnosis.py's failed_seed_examples
    inspection) keeps working unmodified.

    Also captures `failed_val_examples` (query, expected, got), the same
    (query, expected, got) shape gate.check_registration_gate's own
    failed_val_examples now carries (Episode 50) -- required for
    run_acquisition_loop's `enable_frequency_dispatch` path, which reads
    failed_val_examples to build dispatch_remediation's `failures`
    argument. Without this, agent_scope's own gate_fn (this one) would
    silently give dispatch nothing to diagnose on every real run, since
    json_aware_gate predates that field."""
    failed = []
    correct_seed = 0
    for ex in seed_examples:
        pred = generate_answer(model, tokenizer, ex.query, device)
        if _json_semantically_equal(pred, ex.answer):
            correct_seed += 1
        else:
            failed.append((ex.query, ex.answer, pred))
    seed_accuracy = correct_seed / len(seed_examples) if seed_examples else 0.0

    failed_val = []
    correct_val = 0
    for ex in val_examples:
        pred = generate_answer(model, tokenizer, ex.query, device)
        if _json_semantically_equal(pred, ex.answer):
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


def main() -> int:
    print("Loading frozen core (Qwen2.5-1.5B-Instruct)...", flush=True)
    core = FrozenCore()
    print(f"Core device: {core.device}", flush=True)
    registry = Registry()

    # A session logger records every round's train_result (epochs_trained,
    # steps_trained, wall_clock_seconds, best_val_loss) and gate_result to
    # /workspace/runs/sessions/<id>.jsonl -- run_acquisition_loop already
    # supports this via its `logger` param, it just wasn't being used
    # before. Without it, there is no way to tell "the organ never really
    # trained" (a bug) apart from "training converged smoothly to a bad
    # optimum" (a real data/capacity problem) after the fact -- the raw
    # per-round loss numbers are the only thing that can distinguish those,
    # and once the pod is torn down there's no getting them back.
    # Relative paths (not the previous hardcoded /workspace/...) so this
    # script works unmodified from any cwd-is-repo-root environment --
    # RunPod's bootstrap already `cd /workspace` first so this resolves
    # identically there; Colab's cwd is wherever the repo was cloned.
    sessions_dir = os.environ.get("AGENT_SCOPE_SESSIONS_DIR", "runs/sessions")
    logger = SessionLogger("agent_scope_acquire", sessions_dir=sessions_dir)
    print(f"Session log: {logger.path}", flush=True)

    # Escalated target can be requested directly (AGENT_SCOPE_N_TARGET=1500)
    # instead of starting at DEFAULT_AMPLIFY_N_TARGET=100 and waiting for a
    # remediation round to escalate -- three real runs already confirmed
    # this skill needs the full 1500-example pool (see
    # docs/plans/agent-scope-demo-validation.md), so starting small and
    # discovering that again wastes a whole round.
    n_amplify_target = int(os.environ.get("AGENT_SCOPE_N_TARGET", "100"))

    # Cap the remediation loop. Default is unset -> orchestrator's own default
    # (DEFAULT_MAX_REMEDIATION_ROUNDS, currently 3) -- preserves prior behavior.
    # Set to 1 for a one-off retrain-and-report on a pre-cleaned example pool
    # (initial_examples supplied): exactly one train+gate round, no re-amplify.
    max_remediation_rounds = int(
        os.environ.get("AGENT_SCOPE_MAX_REMEDIATION_ROUNDS", str(DEFAULT_MAX_REMEDIATION_ROUNDS))
    )

    # Resume from a previously-persisted example pool instead of
    # re-amplifying from scratch, if one is available (e.g. pulled down from
    # HF after a prior run's environment died mid-run -- a real incident,
    # not hypothetical: a 1413-example pool that took ~5.5 hours to build
    # was unrecoverable the first time because only its size, never its
    # contents, had been persisted anywhere).
    initial_examples = None
    resume_path = os.environ.get("AGENT_SCOPE_RESUME_EXAMPLES", "")
    if resume_path and os.path.exists(resume_path):
        initial_examples = load_examples_snapshot(resume_path)
        print(
            f"Resuming from {len(initial_examples)} previously-persisted examples "
            f"({resume_path}) -- skipping the initial amplify call.",
            flush=True,
        )

    examples_snapshot_path = os.environ.get(
        "AGENT_SCOPE_EXAMPLES_SNAPSHOT", "agent_scope_examples_pool.json"
    )

    # Override lets a caller point at an alternate train config (e.g. a
    # copy with a different `seed:` value) for a one-off variance-check
    # run, without touching the default every other caller gets. Training
    # is fully deterministic (trainer.py calls torch.manual_seed(config.seed)
    # and training.yaml pins seed: 0), so re-running with the SAME config
    # path would produce a byte-identical checkpoint -- useless for telling
    # real signal apart from run-to-run training variance.
    train_config_path = os.environ.get(
        "AGENT_SCOPE_TRAIN_CONFIG", "organism/configs/training.yaml"
    )

    # Opt-in, defaults False -- preserves every existing caller of this
    # script exactly as before. Episode 50's real end-to-end validation of
    # organism.loop.orchestrator's frequency-dispatch wiring sets
    # AGENT_SCOPE_ENABLE_FREQUENCY_DISPATCH=1 explicitly; nothing else does.
    enable_frequency_dispatch = os.environ.get("AGENT_SCOPE_ENABLE_FREQUENCY_DISPATCH", "0") == "1"
    max_dispatch_rounds = int(os.environ.get("AGENT_SCOPE_MAX_DISPATCH_ROUNDS", "3"))

    print(
        f"Starting acquisition loop for 'agent_scope' with {len(SEEDS)} seeds, "
        f"n_amplify_target={n_amplify_target}, "
        f"max_remediation_rounds={max_remediation_rounds}, "
        f"enable_frequency_dispatch={enable_frequency_dispatch}, "
        f"max_dispatch_rounds={max_dispatch_rounds}, "
        f"train_config_path={train_config_path}...",
        flush=True,
    )
    result = run_acquisition_loop(
        core,
        registry,
        organ_config_path="organism/configs/organ_2m.yaml",
        train_config_path=train_config_path,
        device=core.device,
        seeds=SEEDS,
        skill_name="agent_scope",
        auto_confirm_amplify=True,
        initial_examples=initial_examples,
        examples_snapshot_path=examples_snapshot_path,
        n_amplify_target=n_amplify_target,
        field_schema=AGENT_SCOPE_FIELD_SCHEMA,
        gate_fn=json_aware_gate,
        logger=logger,
        max_remediation_rounds=max_remediation_rounds,
        enable_frequency_dispatch=enable_frequency_dispatch,
        max_dispatch_rounds=max_dispatch_rounds,
    )

    summary = {
        "registered": result.registered,
        "skill_name": result.skill_name,
        "reason": result.reason,
        "amplify_survival_rate": result.amplify_survival_rate,
        "amplify_mode": result.amplify_mode,
        "amplify_synthesis_attempts": result.amplify_synthesis_attempts,
        "gate_passed": result.gate.passed if result.gate else None,
        "gate_seed_accuracy": result.gate.seed_accuracy if result.gate else None,
        "gate_val_accuracy": result.gate.val_accuracy if result.gate else None,
        # Raw (query, expected, got) triples for every failed seed on the
        # LAST gate check -- per the project's "read the raw bytes before
        # concluding" rule, this is what actually lets a failure be
        # diagnosed instead of just reported as a number.
        "gate_failed_seed_examples": (
            list(result.gate.failed_seed_examples) if result.gate else []
        ),
        # Same, for the held-out val split -- this is what
        # enable_frequency_dispatch's dispatch_remediation call actually
        # diagnosed against on the LAST gate check; every dispatch decision
        # itself (mechanism/cell/auto-applied-vs-manual-review) is in the
        # session log's "dispatch_decision" events, not duplicated here.
        "gate_failed_val_examples": (
            list(result.gate.failed_val_examples) if result.gate else []
        ),
        "n_remediation_rounds": len(result.remediation_rounds),
        "remediation_labels": [
            (r.remediation.value if r.remediation else None) for r in result.remediation_rounds
        ],
        # Raw evidence for every remediation round too, not just the final
        # one -- a round that got fixed by re-amplifying is still useful
        # diagnostic history if the loop fails overall.
        "remediation_round_gate_failures": [
            {
                "round": r.round_number,
                "remediation": r.remediation.value if r.remediation else None,
                "seed_accuracy": r.gate.seed_accuracy,
                "val_accuracy": r.gate.val_accuracy,
                "failed_seed_examples": list(r.gate.failed_seed_examples),
            }
            for r in result.remediation_rounds
        ],
        "n_train_examples": len(result.train_examples),
        "n_val_examples": len(result.val_examples),
    }
    print("ACQUISITION_RESULT_JSON:" + json.dumps(summary), flush=True)
    result_json_path = os.environ.get(
        "AGENT_SCOPE_RESULT_JSON", "agent_scope_acquisition_result.json"
    )
    with open(result_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    if result.registered:
        print(f"REGISTERED: agent_scope organ registered. "
              f"seed_acc={summary['gate_seed_accuracy']:.2%} "
              f"val_acc={summary['gate_val_accuracy']:.2%}", flush=True)
    else:
        print(f"NOT REGISTERED: {result.reason}", flush=True)

    return 0 if result.registered else 1


if __name__ == "__main__":
    sys.exit(main())
