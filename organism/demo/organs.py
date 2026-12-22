"""The organs the core has built in this chat, and how a request reaches them.

Routing: the core reads each organ's card (written by the core after the organ passed the gate) and says YES or NO for the
request, one question per card, in one batch. Every organ the core said YES to answers; an organ that answers `REFUSE`
(or falls below its confidence floor) has refused. The best-scored answer wins. When no card takes the request, the chat
refuses: the core does not answer in the organs' place.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from organism.agent import gate

ROUTE_PROMPT = """A small specialised model (an "organ") is registered with this card:
{card}

Requests it was built on, with the answers it gives:
{examples}

A new request arrives:
{request}

Is this request of the same kind as those the organ was built on, so that it can answer it? The wording and the details may
differ. Reply with one word: YES or NO."""

CARD_PROMPT = """You have just trained a small model for a task and it passed the gate. The user described the task as:
{description}

Some requests and the answers the user gave:
{examples}

Write the organ's card for a person who has never seen these examples and must write their own request. Four short lines, plain text, each starting with its label:
Does: what the organ does.
A request must contain: the parts of the request the organ needs in order to answer, so that a request without them cannot be answered.
Answers with: the form and the possible values of its answer.
Refuses: what it will not answer."""


@dataclass
class Organ:
    name: str
    card: str
    model: object
    serve: dict
    params: int
    gate: dict                      # the gate attempt that passed
    seconds: float                  # how long the build took
    examples: list = field(default_factory=list)   # worked requests and answers the card and the routing question show
    attempt: int = 1                # the build attempt (fresh seed) that passed
    sha256: str = ""
    answered: int = 0
    refused: int = 0
    notes: list = field(default_factory=list)


def make_card(core, description: str, examples: list) -> str:
    shown = worked(examples)
    text = core.generate_many([CARD_PROMPT.format(description=description, examples=shown)], temperature=0.0,
                              max_new_tokens=320)[0]
    return text.strip()[:900] or description


def diverse(rows: list, n: int) -> list:
    """n rows, those with an answer not yet shown first, so every kind of answer the organ gives appears in its card."""
    seen, first, rest = set(), [], []
    for q, a in rows:
        (rest if a in seen else first).append((q, a))
        seen.add(a)
    return (first + rest)[:n]


def worked(examples: list) -> str:
    return "\n".join(f"request: {q}\nanswer: {a}" for q, a in examples)


def takes(reply: str) -> bool:
    return reply.strip().upper().startswith("YES")


class OrganStore:
    def __init__(self, device: str):
        self.device = device
        self.organs: dict = {}

    def add(self, organ: Organ) -> None:
        organ.model.to(self.device)
        self.organs[organ.name] = organ

    def route(self, core, request: str) -> list:
        """One YES/NO question per card: [{"organ", "said", "takes"}]."""
        names = list(self.organs)
        prompts = [ROUTE_PROMPT.format(card=self.organs[n].card, request=request, examples=worked(self.organs[n].examples))
                   for n in names]
        replies = core.generate_many(prompts, temperature=0.0, max_new_tokens=4)
        return [{"organ": n, "said": r.strip(), "takes": takes(r)} for n, r in zip(names, replies)]

    def ask(self, name: str, request: str) -> dict:
        organ = self.organs[name]
        out, logp = gate.answer(organ.model, request, self.device)
        refused = gate.is_refused(organ.serve, out, logp)
        organ.refused += refused
        organ.answered += not refused
        return {"organ": name, "raw": out, "refused": refused, "confidence": math.exp(logp)}

    def serve(self, core, request: str) -> dict:
        """The whole path: routes, the organs that were routed to, and the outcome."""
        routes = self.route(core, request)
        tried = [self.ask(r["organ"], request) for r in routes if r["takes"]]
        answered = sorted((t for t in tried if not t["refused"]), key=lambda t: -t["confidence"])
        return {"routes": routes, "tried": tried, "winner": answered[0] if answered else None}
