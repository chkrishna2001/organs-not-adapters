"""Runs one answer check on one organ answer (Ep96). A check is chosen by the core (organism/loop/core_owned.py) and
stored on the capability card; this module only executes it. Every failure to produce an explicit acceptance rejects.
"""
from __future__ import annotations

from typing import Any

from organism.core import prompts, sandbox

STANDARD = "standard"          # the core's verify() with its fixed instructions
ACCEPT_ALL = "accept_all"      # no judgement: the confidence floor alone
INSTRUCTIONS = "instructions"  # the core judges with instructions it wrote
PROGRAM = "program"            # a Python check(query, answer) -> bool the core wrote
REFUSE_ALL = "refuse_all"      # nothing is returned (no check was adopted)

JUDGE_TOKENS = 8

# Ep102: what an organ trained with should-refuse requests answers to them. The served path never returns it.
DECLINED = "<refused>"
# Dev test (2026-12-04): what an organ trained with incomplete requests answers to them, followed by the part's name.
MISSING_PREFIX = "MISSING:"


def declines(answer: str) -> bool:
    """The organ itself gave no answer (a refusal, or naming what the request lacks). Such a reply is never returned."""
    return answer == DECLINED or answer.startswith(MISSING_PREFIX)


def program_verdict(code: str, query: str, answer: str) -> tuple[bool, str | None]:
    """(accepted, error). A program that fails to compile, raises, times out or returns a non-bool rejects."""
    try:
        fn = sandbox.compile_sandboxed_function(code, "check", extra_modules=sandbox.HARMLESS_MODULES)

        def call(q: str) -> str:
            verdict = fn(q, answer)
            if not isinstance(verdict, bool):
                raise sandbox.SandboxError(f"check must return bool, got {type(verdict).__name__}")
            return "1" if verdict else "0"

        return sandbox.call_with_timeout(call, query, timeout_s=1.0) == "1", None
    except Exception as exc:  # noqa: BLE001 -- synthesized code: any failure is a rejection, reported to the core
        return False, f"{type(exc).__name__}: {exc}"


def run_check(core: Any, check: dict, query: str, answer: str, card: dict) -> bool:
    """The judgement part only; the caller applies the confidence floor."""
    kind = check.get("kind")
    if kind == STANDARD:
        return bool(core.verify(query, answer, card))
    if kind == ACCEPT_ALL:
        return True
    if kind == INSTRUCTIONS:
        prompt = prompts.CHECK_JUDGE_PROMPT_TEMPLATE.format(
            instructions=check.get("text", ""), card_block=core._render_card(card), query=query, answer=answer)
        return core.generate(prompt, temperature=0.0, max_new_tokens=JUDGE_TOKENS).strip().upper() == "YES"
    if kind == PROGRAM:
        return program_verdict(check.get("text", ""), query, answer)[0]
    return False
