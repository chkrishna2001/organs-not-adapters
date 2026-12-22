"""ORGANISM CLI: `organism status`, `organism chat`, `organism eval`, `organism train-skill`."""

from __future__ import annotations

import uuid
from pathlib import Path

import typer

from organism.core.frozen_core import FrozenCore
from organism.loop.orchestrator import DEFAULT_CHECKPOINTS_ROOT, handle_query
from organism.loop.session_log import DEFAULT_SESSIONS_DIR, SessionLogger
from organism.registry.registry import Registry

app = typer.Typer(help="ORGANISM: Frozen-Core LLM with Runtime-Trainable Organ Models")

REPO_ROOT = Path(__file__).resolve().parents[1]
# CORE-DECISION: organ sizing: every new organ starts at the fixed 2M config (inventory D2)
DEFAULT_ORGAN_CONFIG = str(REPO_ROOT / "organism/configs/organ_2m.yaml")
DEFAULT_TRAIN_CONFIG = str(REPO_ROOT / "organism/configs/training.yaml")


@app.command()
def status():
    """Print the frozen core's weight hash and a summary of registered organs."""
    core = FrozenCore()
    registry = Registry()

    typer.echo(f"Core model:       {core.model_name}")
    typer.echo(f"Core device:      {core.device}")
    typer.echo(f"Core weight hash: {core.weight_hash}")

    cards = registry.list()
    typer.echo(f"Registered organs: {len(cards)}")
    for card in cards:
        typer.echo(f"  - {card.name}: {card.description}")


@app.command()
def chat():
    """Interactive chat loop: route -> answer/abstain -> elicit -> train -> re-answer.

    Structured JSONL of every loop step is logged to runs/sessions/<id>.jsonl
    (ORGANISM-SPEC.md section 7) so a session can be replayed programmatically.
    """
    core = FrozenCore()
    registry = Registry()
    organ_cache: dict = {}

    session_id = uuid.uuid4().hex[:12]
    logger = SessionLogger(session_id, sessions_dir=REPO_ROOT / DEFAULT_SESSIONS_DIR)

    typer.echo(f"organism chat -- session {session_id}")
    typer.echo(f"Core: {core.model_name} ({core.device})")
    typer.echo(f"Registered organs: {len(registry)}")
    typer.echo("Type 'exit' or 'quit' to stop.\n")

    while True:
        query = typer.prompt("You")
        if query.strip().lower() in ("exit", "quit"):
            break

        result = handle_query(
            query,
            core,
            registry,
            organ_cache,
            organ_config_path=DEFAULT_ORGAN_CONFIG,
            train_config_path=DEFAULT_TRAIN_CONFIG,
            checkpoints_root=REPO_ROOT / DEFAULT_CHECKPOINTS_ROOT,
            device=core.device,
            logger=logger,
        )

        if result.answer is not None:
            tag = result.organ
            if result.acquired_new_skill:
                tag += " -- just learned this!"
            typer.echo(f"organism [{tag}]: {result.answer}\n")
        elif result.acquired_new_skill:
            # Registration succeeded (gate passed), but re-routing to the
            # brand-new organ still failed on the very query that taught it --
            # a distinct, worse failure mode than "couldn't learn the skill at
            # all", so it gets its own message rather than reusing
            # acquisition.reason (which describes a successful registration).
            typer.echo(
                f"organism: I learned '{result.acquisition.skill_name}' (seed accuracy "
                f"{result.acquisition.gate.seed_accuracy:.0%}) but couldn't route your "
                "original query to it just now -- try asking again.\n"
            )
        else:
            reason = result.acquisition.reason if result.acquisition else "routing failed"
            typer.echo(f"organism: I couldn't learn this skill ({reason}).\n")


@app.command(name="eval")
def eval_cmd():
    """Run the full evaluation protocol over all 8 skills (Phase 4)."""
    typer.echo("organism eval: not implemented yet (lands in Phase 4).")
    raise typer.Exit(code=1)


@app.command(name="train-skill")
def train_skill(
    skill: str = typer.Argument(..., help="Skill name to train an organ for directly."),
):
    """Train an organ for a single skill directly, bypassing the elicitation loop."""
    typer.echo(f"organism train-skill {skill}: not implemented yet.")
    raise typer.Exit(code=1)


def main():
    app()


if __name__ == "__main__":
    main()
