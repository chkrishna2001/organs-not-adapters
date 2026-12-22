"""Ep100: a reply that cannot be read is returned to the core with the reason, a bounded number of times, instead of ending
the task at once. Code never repairs, substitutes or picks a value: if every reply is unreadable the caller gets none.

`attempts=1` is the earlier behaviour (one call, nothing added).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

# Ep100 setting: the first reply and up to two more
ATTEMPTS = 3
SHOWN_REPLY_CHARS = 200
REJECTED_TEMPLATE = ("{prompt}\nYour previous reply {raw!r} could not be used: {why}. Nothing was done. Reply again, in "
                     "exactly the required form.\nOutput:\n")


def ask_until(core, prompt: str, parse: Callable[[str], tuple[Any, Optional[str]]], max_new_tokens: int,
              attempts: int = 1, first_raw: Optional[str] = None) -> tuple[Any, str, str, list[dict]]:
    """`parse(raw)` returns (value, None) or (None, why it cannot be used). Returns (value or None, last raw reply, the
    prompt that reply answered, the rejected replies). `first_raw` is a reply to `prompt` already received."""
    sent, rejected = prompt, []
    for k in range(attempts):
        raw = first_raw if k == 0 and first_raw is not None else core.generate(
            sent, temperature=0.0, max_new_tokens=max_new_tokens)
        value, why = parse(raw)
        if value is not None:
            return value, raw, sent, rejected
        rejected.append({"raw": raw, "why": why})
        if k + 1 < attempts:
            sent = REJECTED_TEMPLATE.format(prompt=prompt, raw=raw[:SHOWN_REPLY_CHARS], why=why)
    return None, raw, sent, rejected
