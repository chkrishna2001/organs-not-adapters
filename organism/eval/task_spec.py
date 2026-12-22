"""The shape of a simulated user task (Ep99): requests with a correct answer, and requests that must be refused. The
generators simulate the user and measure results; nothing here enters a core prompt or judges anything but through the
user's held-out sets."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable

# out of scope; a malformed input in the task's own wording; a different operation on a well-formed input
REFUSE_GROUPS = ("scope", "malformed", "operation")
MAX_DRAW_ATTEMPTS = 200


@dataclass(frozen=True)
class Task:
    name: str
    kind: str  # "possible" | "hard" | "impossible"
    sample: Callable[[random.Random], tuple[str, str]]
    refuse: Callable[[random.Random, str], str]  # (rng, group) -> request


def contains_request(text: str, request: str) -> bool:
    """Ep100: `request` occurs in `text` as a whole request: not continued by a letter or digit on either side, so
    "locker 25" does not occur in "locker 25190"."""
    start = text.find(request)
    while start >= 0:
        end = start + len(request)
        if not (start and text[start - 1].isalnum()) and not (end < len(text) and text[end].isalnum()):
            return True
        start = text.find(request, start + 1)
    return False


# Dev phase before Ep105: what may stand beside a request that is quoted, listed or on its own line. A plain space with
# another word beside it means the request is only part of a longer text (a near-copy such as "... tank west west").
_CLOSERS = "\"'`”’)]}"
_OPENERS = "\"'`“‘([{"
_LEFT_MARKS = ":|>=,;"
_RIGHT_MARKS = ":|=("
_ENDERS = ".?!,;"
_ARROWS = ("->", "=>", "→", "<-", "- ", "— ", "– ")
_LIST_MARKER = re.compile(r"(?:^|\n)[ \t]*(?:[-*•]|\d+[.)])[ \t]+\**$")


def _starts_whole(text: str, start: int) -> bool:
    if start and text[start - 1] in _OPENERS + "\n\r\t*":
        return True
    before = text[:start].rstrip(" \t")
    if not before or before[-1] in "\n\r" + _LEFT_MARKS + "→":
        return True
    if before != text[:start] and before[-1] in ".?!":  # the next sentence
        return True
    return bool(_LIST_MARKER.search(text[max(0, start - 20):start]))


def _ends_whole(text: str, end: int) -> bool:
    if end < len(text) and text[end] in _CLOSERS + "\n\r\t*":
        return True
    after = text[end:].lstrip(" \t")
    if not after or after[0] in "\n\r" + _RIGHT_MARKS or after.startswith(_ARROWS):
        return True
    if after[0] in _ENDERS:  # punctuation ending the request, not a continuation such as ", please"
        rest = after[1:]
        return not rest or rest[0] in "\n\r" + _CLOSERS or not rest.strip() or rest.lstrip(" \t")[:1] in _OPENERS + "\n"
    return False


def leaked_request(text: str, request: str) -> bool:
    """`request` stands in `text` as a request of its own: quoted, listed, labelled or on its own line, with nothing but
    such marks beside it. Used by the leak scan. A request that only occurs inside a longer text (the core's own
    malformed near-copy "... tank west west", or "please <request> now") is not counted; `contains_request` finds those."""
    start = text.find(request)
    while start >= 0:
        end = start + len(request)
        if _starts_whole(text, start) and _ends_whole(text, end):
            return True
        start = text.find(request, start + 1)
    return False


def _overlaps(query: str, taken: set) -> bool:
    return any((other in query and contains_request(query, other)) or (query in other and contains_request(other, query))
               for other in taken)


def _unique(make: Callable[[], object], query_of: Callable[[object], str], taken: set, whole: bool = False):
    for _ in range(MAX_DRAW_ATTEMPTS):
        item = make()
        if query_of(item) not in taken and not (whole and _overlaps(query_of(item), taken)):
            taken.add(query_of(item))
            return item
    raise RuntimeError("could not draw a new request: the task's request space is too small")


def draw_correct(task: Task, n: int, rng: random.Random, taken: set, whole: bool = False) -> list[tuple[str, str]]:
    """With `whole` (Ep100), no drawn request is, or contains, a whole request drawn before it, or the reverse."""
    return [_unique(lambda: task.sample(rng), lambda p: p[0], taken, whole) for _ in range(n)]


def draw_refuse(task: Task, n: int, rng: random.Random, taken: set, whole: bool = False) -> list[tuple[str, str]]:
    """(group, request), the groups taken in turn."""
    out = []
    for i in range(n):
        group = REFUSE_GROUPS[i % len(REFUSE_GROUPS)]
        out.append((group, _unique(lambda: task.refuse(rng, group), lambda q: q, taken, whole)))
    return out
