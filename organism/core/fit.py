"""How many of the user's examples fit into one prompt. The user may give any number; the core reads a limited context.
All examples are still trained on and tested against; only what is listed in a prompt is cut, and the prompt says so."""
from __future__ import annotations

EXAMPLE_CHARS = 12_000      # of one list in one prompt (about 3,500 tokens of the 7B's 16,384, beside the rest of a prompt)


def fit(lines: list[str], budget: int = EXAMPLE_CHARS) -> list[str]:
    """`lines` unchanged when they fit; otherwise an even spread of them, in order, and a last line saying how many."""
    total = sum(len(x) + 1 for x in lines)
    if total <= budget:
        return lines
    keep = max(1, int(len(lines) * budget / total))
    while True:
        shown = [lines[i * len(lines) // keep] for i in range(keep)]
        if keep == 1 or sum(len(x) + 1 for x in shown) <= budget:
            break
        keep = max(1, int(keep * 0.9))
    return shown + [f"({len(shown)} of {len(lines)} shown here: the rest do not fit in one reading. All {len(lines)} are kept "
                    "and used.)"]
