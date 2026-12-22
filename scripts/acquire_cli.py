"""General-purpose CLI wrapper around organism.loop.orchestrator.
run_acquisition_loop -- one stable, parameterized entrypoint for any
registered skill, instead of a bespoke one-off script per training episode.

Built in response to a cross-session question (this session, 2026-09-28,
while wiring up Kaggle GPU training) about whether Organism's per-episode
script shape (e.g. scripts/agent_scope_organ2m_ep59_real_e2e_retry_gpu.py)
was necessary given what run_acquisition_loop actually does. It isn't:
every episode script was just parameter assembly (organ_config_path,
train_config_path, seeds, field_schema, gate_fn) plus RunPod SSH/staging
glue plus a copy-pasted results-JSON dict -- none of that requires direct
Python invocation. The two params that look like callbacks turn out to be
small closed sets, not open-ended plugins:

- seeds/field_schema: skill-specific DATA. The 9 eval-harness skills
  already dispatch this by name via organism.eval.skills.SKILL_GENERATORS
  (organism/eval/harness.py:375's run_sequential_protocol does exactly
  this). agent_scope was the one skill never migrated into that registry
  -- its seeds/schema live standalone in agent_scope_test.py. `--skill`
  below dispatches through the SAME registry, extended with an
  agent_scope adapter, so both shapes share one CLI.
- gate_fn: exactly 2 real implementations exist in the whole codebase --
  the default byte-exact `check_registration_gate` (organism/loop/gate.py,
  [LOCKED], correct for any skill whose answer is a fixed-template
  string) and `json_aware_gate` (agent_scope_acquire_remote.py, needed
  only because agent_scope's answers are JSON where key-order/whitespace
  must not fail a correct generation). `--gate` below is a 2-value enum,
  not a plugin system.

Usable directly (`python scripts/acquire_cli.py --skill smart_home ...`)
or imported (`run_one(...)`) by another driver, e.g. scripts/
kaggle_entrypoint.py, which needs to call this in-process (no subprocess)
so a background thread can poll examples_snapshot_path for progress while
the blocking call runs on the main thread.

Per-episode PERSISTED scripts (this project's own standing rule: every
training-run script committed to scripts/ + a FINDINGS.md episode, for
reproducibility) can still exist -- they just become thin, pinned
invocations of this CLI instead of duplicating the orchestration call.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organism.core.frozen_core import Example, FrozenCore  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.loop.orchestrator import (  # noqa: E402
    DEFAULT_AMPLIFY_N_TARGET,
    DEFAULT_MAX_DISPATCH_ROUNDS,
    DEFAULT_MAX_REMEDIATION_ROUNDS,
    AcquisitionResult,
    load_examples_snapshot,
    run_acquisition_loop,
)
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402

# agent_scope's seeds/schema/gate are standalone (agent_scope_test.py,
# agent_scope_acquire_remote.py), not part of SKILL_GENERATORS -- this
# adapter is the one piece of glue that lets `--skill agent_scope` share
# the same dispatch path as the 9 registry skills, without moving
# agent_scope's own files (out of scope, not needed for this CLI to work).
from agent_scope_test import AGENT_SCOPE_FIELD_SCHEMA, SEEDS as AGENT_SCOPE_SEEDS  # noqa: E402
from agent_scope_acquire_remote import json_aware_gate  # noqa: E402


def _agent_scope_seeds(k: int, rng: random.Random, seen: Optional[set] = None) -> list[Example]:
    """Ignores k/rng/seen -- agent_scope's 34 seeds (31 original + 3 Episode
    63 targeted) are hand-curated, not procedurally generated, so there is
    no "first k" subset to take; the full fixed set is always used."""
    return list(AGENT_SCOPE_SEEDS)


_SKILL_SEED_BUILDERS = {
    **SKILL_GENERATORS,
    "agent_scope": _agent_scope_seeds,
}

_SKILL_FIELD_SCHEMAS = {
    "agent_scope": AGENT_SCOPE_FIELD_SCHEMA,
}

_GATES = {
    "byte_exact": None,  # None -> run_acquisition_loop's own [LOCKED] default
    "json_aware": json_aware_gate,
}


def build_seeds(skill: str, k: int, seed: int) -> list[Example]:
    if skill not in _SKILL_SEED_BUILDERS:
        raise ValueError(
            f"unknown skill {skill!r} -- known skills: {sorted(_SKILL_SEED_BUILDERS)}"
        )
    builder = _SKILL_SEED_BUILDERS[skill]
    if skill == "agent_scope":
        pairs_or_examples = builder(k, random.Random(f"{seed}:{skill}:{k}"))
        return list(pairs_or_examples)
    rng = random.Random(f"{seed}:{skill}:{k}")
    pairs = builder(k, rng)
    return [Example(query=q, answer=a) for q, a in pairs]


def filter_pool_to_schema(
    examples: list[Example], seeds: list[Example], field_schema: Optional[dict]
) -> tuple[list[Example], list[Example]]:
    """Re-validate a resumed pool against the CURRENT field_schema (same
    validator amplify() applies to fresh candidates). A pool snapshot written
    before a schema tightening (e.g. Episode 66's, which carries `-agent`
    suffixed agent values) would otherwise silently re-enter training via
    kaggle_entrypoint's automatic resume. Returns (kept, dropped)."""
    if not field_schema:
        return list(examples), []
    validate = FrozenCore._build_json_field_validator(
        seeds, field_kinds=FrozenCore._normalize_field_schema(field_schema)
    )
    kept = [e for e in examples if validate(e)]
    kept_ids = {id(e) for e in kept}
    return kept, [e for e in examples if id(e) not in kept_ids]


def run_one(
    *,
    skill: str,
    gate: str = "byte_exact",
    # CORE-DECISION: organ sizing: fixed 2M starting size (inventory D2)
    organ_config_path: str = "organism/configs/organ_2m.yaml",
    train_config_path: str = "organism/configs/training.yaml",
    device: str = "cpu",
    k: int = 20,
    seed: int = 0,
    n_amplify_target: int = DEFAULT_AMPLIFY_N_TARGET,
    max_remediation_rounds: int = DEFAULT_MAX_REMEDIATION_ROUNDS,
    enable_frequency_dispatch: bool = False,
    max_dispatch_rounds: int = DEFAULT_MAX_DISPATCH_ROUNDS,
    examples_snapshot_path: Optional[str] = None,
    resume_examples_path: Optional[str] = None,
    val_examples_path: Optional[str] = None,
    cards_dir: Optional[str] = None,
    sessions_dir: str = "runs/sessions",
    core: Optional[FrozenCore] = None,
) -> AcquisitionResult:
    """Importable entrypoint -- same call every CLI invocation below makes,
    exposed directly for a caller (e.g. kaggle_entrypoint.py) that needs to
    run this in-process rather than as a subprocess. Accepts an already-
    constructed `core` so a caller doesn't pay FrozenCore's load cost twice
    if it needs the core for anything else."""
    if gate not in _GATES:
        raise ValueError(f"unknown gate {gate!r} -- choices: {sorted(_GATES)}")

    if core is None:
        core = FrozenCore()

    registry = Registry(cards_dir=cards_dir) if cards_dir else Registry()
    logger = SessionLogger(f"acquire_{skill}", sessions_dir=sessions_dir)

    initial_examples = None
    if resume_examples_path and Path(resume_examples_path).exists():
        initial_examples = load_examples_snapshot(resume_examples_path)
        print(
            f"[acquire_cli] resuming from {len(initial_examples)} previously-persisted "
            f"examples ({resume_examples_path}) -- skipping the initial amplify call.",
            flush=True,
        )

    seeds = build_seeds(skill, k, seed)
    field_schema = _SKILL_FIELD_SCHEMAS.get(skill)
    if initial_examples is not None:
        initial_examples, dropped = filter_pool_to_schema(initial_examples, seeds, field_schema)
        if dropped:
            print(
                f"[acquire_cli] dropped {len(dropped)} resumed examples that fail the current "
                f"field_schema (kept {len(initial_examples)}).",
                flush=True,
            )
    gate_fn = _GATES[gate]

    print(
        f"[acquire_cli] skill={skill!r} gate={gate!r} n_seeds={len(seeds)} "
        f"n_amplify_target={n_amplify_target} max_remediation_rounds={max_remediation_rounds} "
        f"enable_frequency_dispatch={enable_frequency_dispatch}",
        flush=True,
    )

    return run_acquisition_loop(
        core,
        registry,
        organ_config_path,
        train_config_path,
        device=device,
        seeds=seeds,
        skill_name=skill,
        auto_confirm_amplify=True,
        initial_examples=initial_examples,
        examples_snapshot_path=examples_snapshot_path,
        val_examples_path=val_examples_path,
        n_amplify_target=n_amplify_target,
        field_schema=field_schema,
        gate_fn=gate_fn,
        logger=logger,
        max_remediation_rounds=max_remediation_rounds,
        enable_frequency_dispatch=enable_frequency_dispatch,
        max_dispatch_rounds=max_dispatch_rounds,
    )


def result_to_summary(result: AcquisitionResult) -> dict:
    """Same shape agent_scope_acquire_remote.py's own summary dict already
    used -- kept identical so existing analysis scripts/FINDINGS.md
    conventions for reading a result JSON don't need to change."""
    return {
        "registered": result.registered,
        "skill_name": result.skill_name,
        "reason": result.reason,
        "amplify_survival_rate": result.amplify_survival_rate,
        "amplify_mode": result.amplify_mode,
        "amplify_synthesis_attempts": result.amplify_synthesis_attempts,
        "gate_passed": result.gate.passed if result.gate else None,
        "gate_seed_accuracy": result.gate.seed_accuracy if result.gate else None,
        "gate_val_accuracy": result.gate.val_accuracy if result.gate else None,
        "gate_failed_seed_examples": (
            list(result.gate.failed_seed_examples) if result.gate else []
        ),
        "gate_failed_val_examples": (
            list(result.gate.failed_val_examples) if result.gate else []
        ),
        "n_remediation_rounds": len(result.remediation_rounds),
        "remediation_labels": [
            (r.remediation.value if r.remediation else None) for r in result.remediation_rounds
        ],
        "remediation_round_gate_failures": [
            {
                "round": r.round_number,
                "remediation": r.remediation.value if r.remediation else None,
                "seed_accuracy": r.gate.seed_accuracy,
                "val_accuracy": r.gate.val_accuracy,
                "failed_seed_examples": list(r.gate.failed_seed_examples),
                "failed_val_examples": list(r.gate.failed_val_examples),
            }
            for r in result.remediation_rounds
        ],
        "n_train_examples": len(result.train_examples),
        "n_val_examples": len(result.val_examples),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True, choices=sorted(_SKILL_SEED_BUILDERS))
    parser.add_argument("--gate", default="byte_exact", choices=sorted(_GATES))
    parser.add_argument("--organ-config", default="organism/configs/organ_2m.yaml")
    parser.add_argument("--train-config", default="organism/configs/training.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--k", type=int, default=20, help="seed count for a SKILL_GENERATORS-based skill (ignored for agent_scope)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-amplify-target", type=int, default=DEFAULT_AMPLIFY_N_TARGET)
    parser.add_argument("--max-remediation-rounds", type=int, default=DEFAULT_MAX_REMEDIATION_ROUNDS)
    parser.add_argument("--enable-frequency-dispatch", action="store_true")
    parser.add_argument("--max-dispatch-rounds", type=int, default=DEFAULT_MAX_DISPATCH_ROUNDS)
    parser.add_argument("--examples-snapshot", default=None)
    parser.add_argument("--resume-examples", default=None)
    parser.add_argument("--val-examples", default=None, help="frozen val-set file: reused if it exists, else written from round 1's split")
    parser.add_argument("--cards-dir", default=None)
    parser.add_argument("--sessions-dir", default="runs/sessions")
    parser.add_argument("--result-json", default=None, help="defaults to <skill>_acquisition_result.json")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    result = run_one(
        skill=args.skill,
        gate=args.gate,
        organ_config_path=args.organ_config,
        train_config_path=args.train_config,
        device=args.device,
        k=args.k,
        seed=args.seed,
        n_amplify_target=args.n_amplify_target,
        max_remediation_rounds=args.max_remediation_rounds,
        enable_frequency_dispatch=args.enable_frequency_dispatch,
        max_dispatch_rounds=args.max_dispatch_rounds,
        examples_snapshot_path=args.examples_snapshot,
        resume_examples_path=args.resume_examples,
        val_examples_path=args.val_examples,
        cards_dir=args.cards_dir,
        sessions_dir=args.sessions_dir,
    )

    summary = result_to_summary(result)
    print("ACQUISITION_RESULT_JSON:" + json.dumps(summary), flush=True)
    result_json_path = args.result_json or f"{args.skill}_acquisition_result.json"
    Path(result_json_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if result.registered:
        print(
            f"REGISTERED: {args.skill} organ registered. "
            f"seed_acc={summary['gate_seed_accuracy']:.2%} "
            f"val_acc={summary['gate_val_accuracy']:.2%}",
            flush=True,
        )
    else:
        print(f"NOT REGISTERED: {result.reason}", flush=True)

    # 0 = ran to completion (registered OR not -- "gate wasn't cleared" is a
    # valid, informative result, not an error; the caller reads `registered`
    # from the result JSON). Any nonzero code (1, from an uncaught exception)
    # means an actual crash. Episode 66 hit the original exit-1-is-fatal
    # version of this and got a clean run reported as a Kaggle kernel ERROR.
    return 0


if __name__ == "__main__":
    sys.exit(main())
