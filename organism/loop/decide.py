"""One decision interface for the core's card, check and serving choices (Ep98, pre-registered in
ep98_reasoned_decision_prereg_DRAFT.md).

`reasoned=False` is the Ep96/97 interface: the template as written, one letter (or one number). `reasoned=True` gives the
core room first: a bounded free-text reasoning call, then a second call with the same evidence, that reasoning, and a
strictly parsed final choice. The evidence and options are the same templates with only the output instruction removed.
Nothing here advises a choice, substitutes a value or asks again.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable, Optional

from organism.loop import core_lifecycle as cl
from organism.loop.core_decided import NoDecision, parse_decimal, parse_whole
from organism.loop import knowledge
from organism.loop.guide import consult
from organism.loop.reask import ask_until
from organism.loop.session_log import maybe_log

REASON_TOKENS = 400
LETTER_TOKENS = 4
NUMBER_TOKENS = 8
REASON_REQUEST = ("Before choosing, write your reasoning about this decision in plain text, in at most 200 words. You will "
                  "be asked for your choice afterwards.")
_LETTER_RULE = " Output EXACTLY one letter and nothing else."
_LETTER_TAIL = "\nOutput (one letter):\n"
_NUMBER_RULE = "\nOutput one decimal number between 0 and 1 and nothing else.\n"
_THEN = "\nYour reasoning about this decision:\n{reasoning}\n\nNow give your choice."
_FINAL_LETTER = _THEN + _LETTER_RULE + "\n\nOutput (one letter):\n"
_FINAL_NUMBER = _THEN + _NUMBER_RULE


def _strip(template: str, *parts: str) -> str:
    for part in parts:
        if template.count(part) != 1:
            raise ValueError(f"decision template must hold {part!r} exactly once")
        template = template.replace(part, "")
    return template


def rotate(items: list, shift: int) -> list:
    k = shift % len(items) if items else 0
    return items[k:] + items[:k]


def hashed_shift(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest(), 16)


def render_menu(template: str, menu: list, shift: int, fields: dict) -> tuple[str, dict]:
    """(prompt as the one-letter interface shows it, {letter: action})."""
    menu = rotate(menu, shift)
    options = {cl._LETTERS[i]: a for i, (a, _) in enumerate(menu)}
    text = "\n".join(f"{cl._LETTERS[i]}: {d}" for i, (_, d) in enumerate(menu))
    return template.format(options=text, **fields), options


def ask_many(core, decisions: list[dict], reasoned: bool, guide=None, logger=None, kind: str = "",
             round_number: int = 0, facts: str = "") -> list[dict]:
    """Ask menu decisions {"template", "fields", "menu", "shift"} as one batch (battery and replays; read-only).
    Returns {"letter", "choice", "reasoning", "raw", "prompt"} per decision; an unreadable choice is None."""
    built = []
    for d in decisions:
        if reasoned:
            template = _strip(d["template"], _LETTER_RULE, _LETTER_TAIL)
            base, options = render_menu(template, d["menu"], d["shift"], d["fields"])
        else:
            base, options = render_menu(d["template"], d["menu"], d["shift"], d["fields"])
        base += facts
        base += consult(guide, core, base, logger, kind, round_number)
        built.append((base, options))
    if reasoned:
        thoughts = core.generate_many([f"{b}\n{REASON_REQUEST}\n" for b, _o in built], temperature=0.0,
                                      max_new_tokens=REASON_TOKENS)
        finals = [b + _FINAL_LETTER.format(reasoning=r) for (b, _o), r in zip(built, thoughts)]
    else:
        thoughts = [None] * len(built)
        finals = [b for b, _o in built]
    raws = core.generate_many(finals, temperature=0.0, max_new_tokens=LETTER_TOKENS)
    out = []
    for (_b, options), prompt, thought, raw in zip(built, finals, thoughts, raws):
        letter = cl._parse_letter(raw, "".join(options))
        out.append({"letter": letter, "choice": options.get(letter) if letter else None, "reasoning": thought,
                    "raw": raw, "prompt": prompt})
    return out


def ask_numbers(core, decisions: list[dict], reasoned: bool, tokens: int, guide=None, logger=None, kind: str = "",
                round_number: int = 0, facts: str = "") -> list[dict]:
    """The same for number decisions {"template", "fields"} with a 0..1 answer."""
    if reasoned:
        bases = [_strip(d["template"], _NUMBER_RULE).format(**d["fields"]) + facts for d in decisions]
        bases = [b + consult(guide, core, b, logger, kind, round_number) for b in bases]
        thoughts = core.generate_many([f"{b}\n{REASON_REQUEST}\n" for b in bases], temperature=0.0,
                                      max_new_tokens=REASON_TOKENS)
        finals = [b + _FINAL_NUMBER.format(reasoning=r) for b, r in zip(bases, thoughts)]
    else:
        thoughts = [None] * len(decisions)
        finals = [d["template"].format(**d["fields"]) for d in decisions]
    raws = core.generate_many(finals, temperature=0.0, max_new_tokens=tokens)
    return [{"value": parse_decimal(raw, 0.0, 1.0), "reasoning": t, "raw": raw, "prompt": p}
            for p, t, raw in zip(finals, thoughts, raws)]


class Decider:
    """Makes one skill's live decisions. `shift` is a fixed menu rotation; `shift_fn(kind, n)` gives the n-th decision of
    a kind its own. `records` receives every live menu decision, for read-only replay."""

    def __init__(self, shift: int = 0, reasoned: bool = False, shift_fn: Optional[Callable[[str, int], int]] = None,
                 full_evidence: bool = False, records: Optional[list] = None, attempts: int = 1, guide=None):
        self.guide = guide  # organism.loop.guide.TrainingGuide the core may read before a reasoned decision
        self.attempts = attempts  # Ep100: replies to the final choice before it counts as NO_DECISION
        self.shift, self.reasoned, self.shift_fn = shift, reasoned, shift_fn
        self.full_evidence, self.records = full_evidence, records
        self.counts: dict[str, int] = {}
        # Ep114: facts about the resources left (text), added after the evidence of every decision; None: nothing
        self.facts_fn: Optional[Callable[[], str]] = None

    def facts(self, kind: str = "") -> str:
        """The resource facts, then the general knowledge of this kind of decision (knowledge.py; off by default)."""
        return (self.facts_fn() if self.facts_fn is not None else "") + knowledge.block(kind)

    def menu(self, core, kind: str, template: str, menu: list, logger, round_number: int, fields: dict) -> Any:
        """The chosen action. Raises NoDecision."""
        n = self.counts[kind] = self.counts.get(kind, 0) + 1
        shift = self.shift if self.shift_fn is None else self.shift_fn(kind, n)
        a = ask_many(core, [{"template": template, "fields": fields, "menu": menu, "shift": shift}], self.reasoned,
                     self.guide, logger, kind, round_number, facts=self.facts(kind))[0]
        _prompt, options = render_menu(template, menu, shift, fields)
        rejected: list = []
        if a["letter"] is None and self.attempts > 1:
            def read(raw: str):
                v = cl._parse_letter(raw, "".join(options))
                return v, None if v is not None else f"it is not one letter of {', '.join(options)}"

            letter, raw, sent, rejected = ask_until(core, a["prompt"], read, LETTER_TOKENS, self.attempts,
                                                    first_raw=a["raw"])
            a.update(letter=letter, choice=options.get(letter) if letter else None, raw=raw, prompt=sent)
        maybe_log(logger, "core_decision", kind=kind, round=round_number, prompt=a["prompt"], raw_output=a["raw"],
                  parsed=a["letter"], choice=a["choice"], consumed=a["letter"] is not None, options=options,
                  reasoning=a["reasoning"], menu_shift=shift, rejected=rejected)
        if self.records is not None:
            self.records.append({"kind": kind, "n": n, "template": template, "fields": fields,
                                 "menu": [[a_, d] for a_, d in menu], "shift": shift, "letter": a["letter"],
                                 "choice": a["choice"], "reasoning": a["reasoning"], "raw": a["raw"]})
        if a["letter"] is None:
            raise NoDecision(kind, a["raw"])
        return a["choice"]

    def whole(self, core, kind: str, template: str, low: int, high: int, logger, round_number: int,
              fields: dict) -> int:
        """Ep103: one whole number in low..high, reasoned like the menu decisions. `template` holds no output
        instruction. Raises NoDecision."""
        base = template.format(low=low, high=high, **fields) + self.facts(kind)
        thought = None
        if self.reasoned:
            base += consult(self.guide, core, base, logger, kind, round_number)
            thought = core.generate(f"{base}\n{REASON_REQUEST}\n", temperature=0.0, max_new_tokens=REASON_TOKENS)
        rule = f"\nOutput one whole number between {low} and {high} and nothing else.\n\nOutput (one whole number):\n"
        prompt = base + ("" if thought is None else _THEN.format(reasoning=thought)) + rule

        def read(raw: str):
            v = parse_whole(raw, low, high)
            return v, None if v is not None else f"it is not one whole number between {low} and {high}"

        value, raw, sent, rejected = ask_until(core, prompt, read, NUMBER_TOKENS, self.attempts)
        maybe_log(logger, "core_decision", kind=kind, round=round_number, prompt=sent, raw_output=raw, parsed=value,
                  choice=value, consumed=value is not None, reasoning=thought, low=low, high=high, rejected=rejected)
        if value is None:
            raise NoDecision(kind, raw)
        return value

    def number(self, core, kind: str, template: str, tokens: int, logger, round_number: int, fields: dict) -> float:
        a = ask_numbers(core, [{"template": template, "fields": fields}], self.reasoned, tokens, self.guide, logger,
                        kind, round_number, facts=self.facts(kind))[0]
        rejected: list = []
        if a["value"] is None and self.attempts > 1:
            def read(raw: str):
                v = parse_decimal(raw, 0.0, 1.0)
                return v, None if v is not None else "it is not one decimal number between 0 and 1"

            value, raw, sent, rejected = ask_until(core, a["prompt"], read, tokens, self.attempts, first_raw=a["raw"])
            a.update(value=value, raw=raw, prompt=sent)
        maybe_log(logger, "core_decision", kind=kind, round=round_number, prompt=a["prompt"], raw_output=a["raw"],
                  parsed=a["value"], choice=a["value"], consumed=a["value"] is not None, reasoning=a["reasoning"],
                  low=0.0, high=1.0, rejected=rejected)
        if a["value"] is None:
            raise NoDecision(kind, a["raw"])
        return a["value"]
