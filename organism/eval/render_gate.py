"""Development phase before Ep105: a gate over what the core actually reads.

A reasoned decision is two calls (organism/loop/decide.py): the first shows the evidence and asks for reasoning, the second
appends that reasoning and the output rule. A question that only sits in the output rule is therefore never seen while the
core reasons (Ep104's data amounts). A scripted core cannot notice this: it parses the final call. This module takes every
prompt exactly as sent and checks, per kind of call, that the question and the facts needed to answer it are in it; for a
reasoned decision they must be in the reasoning call itself. A prompt of no known kind fails.

Used by tests and by scripts/dev105_render_gate.py. It reads prompts only; it never changes or answers one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from organism.loop.decide import REASON_REQUEST

_THEN = "\nYour reasoning about this decision:\n"
_OPTIONS = (r"\nOptions[^\n]*:\n", r"^A: \S", r"^B: \S")
_CHOOSE = (r"[Cc]hoose EXACTLY ONE next action", *_OPTIONS)
_BARS = (r"at least 80% of requests", r"at least 90% of requests")
_ROWS = (r"^row 1: ", r"requests with a correct answer: ", r"should-refuse requests: not answered \d+ of \d+")
# a template field left unfilled
_UNFILLED = re.compile(r"\{(?:name|what|evidence|options|low|high|table|context|separation|zero|history|seed_block|"
                       r"queries|written|n|chosen|aside|left|current|number|organ|check|kind|rows|failure_block|"
                       r"card_block|query|answer|instructions|measured|must|modules|example|count|no_floor|positives|"
                       r"consequence|requests|total|first|second|matches|shown|checks|region|answered|most|asked|refuse|valid|"
                       r"valid_list|refuse_list)\}")


@dataclass(frozen=True)
class Kind:
    name: str
    signature: str          # regex that identifies the call
    required: tuple         # regexes the call must contain (for a reasoned decision: the reasoning call)
    reasoned: bool = False  # made by organism.loop.decide with room to reason first


# order matters: the first matching signature names the call
KINDS = (
    Kind("route", r"\AYou are a strict capability-matching function", (r"Capability card:\n- name: ", r"\nQuery: \"")),
    Kind("verify", r"\AYou are a strict verifier", (r"Organ answer: \"", r"Output YES or NO")),
    Kind("card_negatives", r"this organ must NOT handle", (r"write \d+ different user requests",)),
    Kind("card_write", r"\AYou are writing the capability card", (r"Write the card as one JSON object", r"name is \"")),
    Kind("card_publish", r"\AYou own the capability card", _CHOOSE, True),
    Kind("organ_size", r"\AYou are choosing the size", (r"from [\d,]+ to [\d,]+", r"Output exactly one line", r"SIZE <")),
    Kind("label_review", r"responsible for the training data", _CHOOSE, True),
    Kind("user_check", r"ask the user for the correct answers of some of the inputs you labelled",
         (r"Decide how many to ask for now", r"between \d+ and \d+")),
    Kind("amount_training_data", r"Decide how many .{1,80}? to label now", (r"between \d+ and \d+", r"Evidence:")),
    Kind("training_setting", r"Choose the (?:batch size|learning rate|weight decay|number of planned epochs)",
         (r"between [\d.e-]+ and [\d.e-]+", r"Evidence:")),
    Kind("train_supervise", r"You are supervising the training", (r"Decide what to do next", r"Loss rows", r"^A: ")),
    Kind("remediation", r"A trained organ failed its registration test", _CHOOSE),
    Kind("serve", r"is served to the user: its capability card", _CHOOSE, True),
    # dev test 2026-12-07 (refuse_check_dev.md)
    Kind("refuse_ask", r"You chose to ask the user about some of your should-refuse test requests",
         (r"The decision to make now: which of the numbered requests below do you ask the user about\? Name at least 1 "
          r"and at most \d+", r"^1\. .*\((?:reaches the organ|stopped by the router|sent to another organ)\)$",
          r"Examples of requests the organ handles", r"of the \d+ questions you have left", *_BARS), True),
    Kind("refuse_answered", r"You asked the user about \d+ of your should-refuse test requests",
         (*_CHOOSE, r"The user says \d+ of them should be refused and \d+ have a correct answer",
          r"The decision to make now: what to do with the \d+ requests", *_BARS), True),
    Kind("data_menu", r"This is the test data stage", (*_CHOOSE, *_BARS, r"Your working test data: \d+"), True),
    Kind("data_amount", r"You chose to: (?!train)",
         (r"how many: one whole number from \d+ to \d+", r"You chose to: [a-z]", r"Your working test data: \d+"), True),
    Kind("consequence", r"This is what that setting does", (*_CHOOSE, *_BARS), True),
    Kind("look", r"You had set aside test requests", (*_CHOOSE, *_BARS, r"You chose this setting: organ \d+"), True),
    Kind("review_refusals", r"reviewing the should-refuse test requests you wrote",
         (r"which of these numbered requests", r"^1\. ", r"Examples of requests the organ handles"), True),
    Kind("find_correct", r"The decision to make now is the first share",
         (r"one whole percentage from 0 to 100", r"What is the first share\?", r"\d+ settings are measured",
          r"requests with a correct answer: ", *_BARS), True),
    Kind("find_refused", r"The decision to make now is the second share",
         (r"one whole percentage from 0 to 100", r"What is the second share\?", r"You stated the first share: \d+%",
          r"requests with a correct answer: ", *_BARS), True),
    Kind("find_coarse", r"measured settings reach both\. The list below shows",
         (r"Reply with the number of the row you want to look at more closely", r"Reply 0 to \w", r"^check 1: ",
          *_ROWS, *_BARS), True),
    Kind("find_row", r"measured settings reach both\..*Each numbered row is one setting",
         (r"Reply with the number of the row you adopt, or 0 to \w", r"^check 1: ", *_ROWS, *_BARS), True),
    Kind("table_coarse", r"in order of floor \(the first has no floor",
         (r"Reply with the number of the row you want to look at more closely", r"Reply 0 to \w", *_ROWS, *_BARS), True),
    Kind("setting_row", r"This is the floor table of organ",
         (r"Reply with the number of the row you adopt, or 0 to \w", *_ROWS, *_BARS), True),
    Kind("answer_check", r"adopt none, in which case nothing is served", (*_CHOOSE, *_BARS), True),
    Kind("selection_function", r"Writing code is optional", (r"def choose|choose\(settings\)", r"```python")),
    Kind("decline_amount", r"Decide how many should-refuse requests to add",
         (r"between \d+ and \d+", *_BARS, r"Evidence:")),
    Kind("decline_write", r"To train the organ to refuse them", (r"write \d+ different requests", r"per line")),
    Kind("refusals_more", r"These requests were already written to test this",
         (r"Write \d+ further requests that should be refused", r"per line")),
    Kind("refusals_first", r"To test this, write \d+ different requests that should be refused", (r"per line",)),
    Kind("check_instructions", r"\AWrite the instructions for a judge", (r"must answer YES or NO",)),
    Kind("check_program", r"\AWrite a Python function check", (r"```python",)),
    Kind("check_judge", r"\nCapability card:\n.*\nOrgan answer: \".*\nOutput YES or NO", (r"\nQuery: \"",)),
    Kind("amplify_rule", r"\AYou are inferring a hidden transformation rule", (r"State the inferred rule",)),
    Kind("amplify_code", r"\AYou are writing a small, pure Python function", (r"Write the `transform` function",)),
    Kind("amplify_check", r"\AYou are given a transformation rule, worked examples", (r"\nInput: ",)),
    Kind("amplify_generate", r"\AYou generate new training examples", (r"Generate \d+ new",)),
    Kind("fewshot_answer", r"\AYou will be shown a few examples of a pattern", (r"Query: \"",)),
)


def reasoning_call(prompt: str) -> bool:
    return prompt.rstrip().endswith(REASON_REQUEST)


def classify(prompt: str) -> Kind | None:
    """The kind of a call, from the text before any reasoning the core wrote."""
    base = prompt.split(_THEN)[0]
    return next((k for k in KINDS if re.search(k.signature, base, re.S | re.M)), None)


def problems(prompt: str) -> list[str]:
    """What is wrong with one prompt as sent. A final call of a reasoned decision (it carries the core's reasoning) is
    only checked for its output rule: what matters there was checked on the reasoning call."""
    kind = classify(prompt)
    if kind is None:
        return [f"a prompt of no known kind: {prompt[:120]!r}"]
    out = []
    left = _UNFILLED.search(prompt.split(_THEN)[0])
    if left:
        out.append(f"{kind.name}: unfilled field {left.group(0)}")
    if kind.reasoned and _THEN in prompt:
        if not re.search(r"Output EXACTLY one letter|Output one (?:whole|decimal) number|and nothing else",
                         prompt.split(_THEN)[1]):
            out.append(f"{kind.name}: the final call states no output rule")
        return out
    body = prompt.split(REASON_REQUEST)[0]
    out += [f"{kind.name}: missing before the {'reasoning' if kind.reasoned else 'reply'}: {p!r}"
            for p in kind.required if not re.search(p, body, re.M)]
    if kind.reasoned and re.search(r"Output EXACTLY one letter", body):
        out.append(f"{kind.name}: the reasoning call also demands a one-letter reply")
    return out


def check(prompts: list[str]) -> dict:
    """{"calls": n, "kinds": {name: {"calls": n, "reasoning_calls": n}}, "problems": [...]}. A kind made with reasoning
    must have been seen with its reasoning call, or the gate has not looked at what the core reasons over."""
    kinds: dict = {}
    found: list[str] = []
    for p in prompts:
        k = classify(p)
        if k is not None:
            row = kinds.setdefault(k.name, {"calls": 0, "reasoning_calls": 0})
            row["calls"] += 1
            row["reasoning_calls"] += reasoning_call(p)
        found += problems(p)
    return {"calls": len(prompts), "kinds": kinds, "problems": list(dict.fromkeys(found))}
