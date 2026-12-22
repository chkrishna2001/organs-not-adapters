"""CLI prompts for collecting user examples and confirming amplified data.

See ORGANISM-SPEC.md section 7 steps 4-5.
"""

from __future__ import annotations

import random

import typer

from organism.core.frozen_core import AmplifyResult, Example


def collect_seed_examples(min_k: int = 3) -> list[Example]:
    """Interactively collect query -> answer pairs from the user until they've
    given at least min_k and choose to stop (by typing 'done' at a query prompt)."""
    typer.echo(
        "I don't know how to do this yet. Give me a few examples (query -> answer) "
        f"and I'll learn it. (At least {min_k}; type 'done' at a query prompt to stop.)"
    )
    examples: list[Example] = []
    while True:
        query = typer.prompt(f"Example {len(examples) + 1} query (or 'done')")
        if query.strip().lower() == "done":
            if len(examples) >= min_k:
                break
            typer.echo(f"Need at least {min_k} examples -- keep going.")
            continue
        answer = typer.prompt(f"Example {len(examples) + 1} answer")
        examples.append(Example(query=query, answer=answer))
    return examples


def confirm_amplified_rule(result: AmplifyResult, n_show: int = 5) -> bool:
    """Show the user the inferred rule and a random sample of amplified pairs,
    then ask them to confirm the rule was understood correctly."""
    typer.echo(f"\nInferred rule: {result.rule}")
    sample = random.sample(result.examples, min(n_show, len(result.examples)))
    typer.echo(f"Here are {len(sample)} example pairs the rule generated:")
    for ex in sample:
        typer.echo(f"  {ex.query!r} -> {ex.answer!r}")
    return typer.confirm("Does this look right?")


def collect_rule_correction() -> str:
    """Ask the user to correct the rule in plain language, for a single re-amplify
    attempt (ORGANISM-SPEC.md section 7 step 5)."""
    typer.echo("Please describe the correct rule in plain language:")
    return typer.prompt("Corrected rule")


def collect_skill_name() -> str:
    """Ask the user for a short identifier for the new skill, used as the
    capability card's registry name."""
    return typer.prompt("What should I call this new skill? (short name, e.g. 'date_format')")


def notify_compositional_diagnosis(rule: str) -> None:
    """Inform the user that the core diagnosed the gate failure as the skill
    actually being two or more different rules combined (ORGANISM-SPEC.md
    section 7 step 7, remediation D). Automated splitting isn't built --
    this is a graceful stop, not a silent one."""
    typer.echo(
        "\nThe core thinks this might actually be two or more different rules "
        f"combined (current best guess at the rule: {rule!r}). Splitting a skill "
        "into separate organs automatically isn't supported yet -- try teaching "
        "each sub-pattern as its own skill in a separate session.\n"
    )
