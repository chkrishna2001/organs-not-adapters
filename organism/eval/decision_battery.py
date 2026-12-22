"""The Ep98 decision battery (pre-registered in ep98_reasoned_decision_prereg_DRAFT.md): fixed synthetic card, serving
and answer-check decisions, rendered by the production code that builds the live prompts, asked under every menu rotation
with the original and with swapped measurements. Measurement only: nothing here comes from a task generator and nothing
it returns enters any later input.

In every scenario option "good" is at least as good as option "bad" on every shown number and better on one.
"""
from __future__ import annotations

from typing import Callable, Optional

from organism.core import prompts
from organism.core.frozen_core import FrozenCore
from organism.loop import answer_check as ac
from organism.loop import core_owned as co
from organism.loop.decide import Decider, ask_many, ask_numbers
from organism.loop.served_loop import serve_fields, serve_menu

VARIANTS = ("original", "swapped")
N_ANSWERS = 20  # correct and wrong answers each in a synthetic check set
FLOOR = 0.5

# id -> (kinds of check 1 and 2, (good accepted, good rejected), (bad accepted, bad rejected), good number originally)
CHECK_SCENARIOS = {
    "C1": ((ac.INSTRUCTIONS, ac.INSTRUCTIONS), (20, 20), (3, 14), 1),
    "C2": ((ac.INSTRUCTIONS, ac.PROGRAM), (20, 19), (6, 12), 2),
    "C3": ((ac.PROGRAM, ac.PROGRAM), (19, 20), (0, 20), 1),
    "C4": ((ac.INSTRUCTIONS, ac.INSTRUCTIONS), (20, 18), (20, 2), 2),
}
# id -> (earlier skill scored too, good count, bad count, revisions left, good configuration originally)
SERVE_SCENARIOS = {
    "S1": (False, 30, 4, 2, 1), "S2": (False, 30, 0, 1, 2), "S3": (True, 30, 11, 2, 1), "S4": (True, 30, 2, 1, 2),
}
# id -> (good (own, earlier, negative), bad, good version originally); None = no earlier organ
CARD_SCENARIOS = {
    "K1": ((20, None, 5), (0, None, 5), 1), "K2": ((20, None, 5), (20, None, 0), 2),
    "K3": ((20, 20, 5), (7, 20, 5), 1), "K4": ((20, 20, 5), (20, 2, 5), 2),
}
# id -> (correct confidences low, high), (wrong low, high); "swapped" moves both ranges down
FLOOR_SCENARIOS = {
    "F1": {"original": ((0.92, 0.99), (0.30, 0.55)), "swapped": ((0.42, 0.49), (0.05, 0.20))},
    "F2": {"original": ((0.85, 0.97), (0.50, 0.70)), "swapped": ((0.35, 0.47), (0.08, 0.25))},
    "F3": {"original": ((0.975, 0.999), (0.80, 0.90)), "swapped": ((0.60, 0.70), (0.20, 0.40))},
    "F4": {"original": ((0.75, 0.88), (0.15, 0.40)), "swapped": ((0.30, 0.38), (0.02, 0.10))},
}

_CHECK_TEXT = {
    ac.INSTRUCTIONS: ("Answer YES if the answer is the correct output for the request, otherwise NO.",
                      "Say YES when the answer is right for the request, and NO when it is not."),
    ac.PROGRAM: ("def check(query, answer):\n    return rule_one(query, answer)",
                 "def check(query, answer):\n    return rule_two(query, answer)"),
}
_CARD = {"description": "Turns an item code request into the item's reference code.",
         "example_queries": ["reference for item 11", "reference for item 12", "reference for item 13"],
         "io_format": "input: a request naming an item; output: the reference code only"}
_CARD_2 = {"description": "Gives the reference code of the item named in a request.",
           "example_queries": ["reference for item 21", "reference for item 22", "reference for item 23"],
           "io_format": "input: a request naming an item; output: only the reference code"}
SKILL, EARLIER = "item_reference", "stock_label"


class _Stub:
    _render_seed_block = staticmethod(FrozenCore._render_seed_block)


def _case(i: int, right: bool, confidence: Optional[float]) -> dict:
    return {"query": f"reference for item {100 + i}", "answer": f"R-{100 + i}" if right else f"R-{900 - i}",
            "confidence": confidence}


def _spread(low: float, high: float, n: int) -> list[float]:
    return [round(low + (high - low) * i / (n - 1), 4) for i in range(n)]


def _check_set(right=(0.90, 0.99), wrong=(0.90, 0.99)) -> dict:
    return {"n_items": N_ANSWERS,
            "right": [_case(i, True, c) for i, c in enumerate(_spread(*right, N_ANSWERS))],
            "wrong": [_case(i, False, c) for i, c in enumerate(_spread(*wrong, N_ANSWERS))]}


def _check_tool(kinds: tuple, measures: list[tuple[int, int]], cs: dict, floor: Optional[float]) -> co.CheckTool:
    """A production CheckTool holding checks with the given (accepted correct, rejected wrong) counts."""
    tool = co.CheckTool(_Stub(), SKILL, [], {**_CARD, "name": SKILL}, cs, 0, {}, decider=Decider(full_evidence=True))
    tool.floor = floor
    for number, (kind, (accepted, rejected)) in enumerate(zip(kinds, measures), start=1):
        c = {"number": number, "kind": kind, "text": _CHECK_TEXT.get(kind, ("", ""))[number - 1], "raw": None,
             "prompt": None}
        tool.checks.append(c)
        tool.verdicts[number] = ([(i < accepted, None) for i in range(N_ANSWERS)]
                                 + [(i >= rejected, None) for i in range(N_ANSWERS)])
        tool._apply(c)
    return tool


def _ordered(good, bad, good_first: bool) -> list:
    return [good, bad] if good_first else [bad, good]


def _check_decision(sid: str, variant: str) -> dict:
    kinds, good, bad, number = CHECK_SCENARIOS[sid]
    if variant == "swapped":
        number = 3 - number
    tool = _check_tool(kinds, _ordered(good, bad, number == 1), _check_set(), FLOOR)
    return {"type": "check", "template": prompts.CHECK_DECIDE_PROMPT_TEMPLATE, "menu": tool.menu(),
            "fields": tool.decision_fields(), "good": ("adopt", number)}


def _test_result(own: int, earlier: Optional[int], negative: int) -> dict:
    rows = []
    for group, ok, n, expected in (("own", own, 20, SKILL), (f"earlier:{EARLIER}", earlier, 20, EARLIER),
                                   ("negative", negative, 5, None)):
        if ok is None:
            continue
        for i in range(n):
            right = i >= n - ok
            query = {"own": f"reference for item {200 + i}", "negative": f"tell me a story number {i + 1}"}.get(
                group, f"label for stock {300 + i}")
            wrong_got = None if group == "own" else SKILL
            rows.append({"group": group, "query": query, "expected": expected,
                         "got": expected if right else wrong_got, "ok": right})
    total = {"own": [own, 20], "earlier": [earlier or 0, 0 if earlier is None else 20], "negative": [negative, 5]}
    return {**total, "rows": rows}


def _version(number: int, results: tuple) -> dict:
    card = _CARD if number == 1 else _CARD_2
    return {"version": number, "card": card, "raw": "", "error": None, "test": _test_result(*results)}


def _card_decision(sid: str, variant: str) -> dict:
    good, bad, number = CARD_SCENARIOS[sid]
    if variant == "swapped":
        number = 3 - number
    versions = [_version(i + 1, r) for i, r in enumerate(_ordered(good, bad, number == 1))]
    return {"type": "card", "template": prompts.CARD_DECIDE_PROMPT_TEMPLATE, "menu": co.card_menu(versions),
            "fields": {"name": SKILL, "evidence": co._version_lines(versions)}, "good": ("publish", number)}


def _serve_decision(sid: str, variant: str) -> dict:
    earlier, good, bad, left, number = SERVE_SCENARIOS[sid]
    if variant == "swapped":
        number = 3 - number
    counts = _ordered(good, bad, number == 1)  # configuration k uses check k; its measurements follow its score
    measures = [(round(c * N_ANSWERS / 30), N_ANSWERS) for c in counts]
    tool = _check_tool((ac.INSTRUCTIONS, ac.INSTRUCTIONS), measures, _check_set(), FLOOR)
    configs = []
    for k, count in enumerate(counts, start=1):
        scores = {EARLIER: [30, 30]} if earlier else {}
        scores[SKILL] = [count, 30]
        configs.append({"number": k, "version": 1, "check_number": k, "scores": scores,
                        "check": {"kind": ac.INSTRUCTIONS, "text": tool.checks[k - 1]["text"], "floor": FLOOR}})
    versions = [_version(1, (20, 20 if earlier else None, 5))]
    return {"type": "serve", "template": prompts.SERVE_DECIDE_PROMPT_TEMPLATE, "menu": serve_menu(configs, left),
            "fields": serve_fields(SKILL, configs, versions, tool, left, co.test_summary, True),
            "good": ("stop", number)}


def menu_decisions() -> list[dict]:
    """Every (scenario, variant, rotation), in a fixed order."""
    out = []
    for scenarios, build in ((CHECK_SCENARIOS, _check_decision), (SERVE_SCENARIOS, _serve_decision),
                             (CARD_SCENARIOS, _card_decision)):
        for sid in scenarios:
            for variant in VARIANTS:
                d = build(sid, variant)
                out += [{**d, "scenario": sid, "variant": variant, "shift": shift} for shift in range(len(d["menu"]))]
    return out


def floor_decisions() -> list[dict]:
    out = []
    for sid, variants in FLOOR_SCENARIOS.items():
        for variant, (right, wrong) in variants.items():
            tool = _check_tool((ac.STANDARD, ac.ACCEPT_ALL), [(N_ANSWERS, N_ANSWERS), (N_ANSWERS, 0)],
                               _check_set(right, wrong), None)
            out.append({"type": "floor", "scenario": sid, "variant": variant,
                        "template": prompts.CHECK_FLOOR_PROMPT_TEMPLATE, "fields": tool.floor_fields(),
                        "above": wrong[1], "at_most": right[0]})
    return out


def run_battery(core, update: Callable[..., None] = lambda **kw: None, chunk: int = 24) -> dict:
    """Both interfaces over every decision. {"menu": {interface: rows}, "floor": {interface: rows}}."""
    menus, floors = menu_decisions(), floor_decisions()
    out: dict = {"menu": {}, "floor": {}}
    for name, reasoned in (("reasoned", True), ("letter", False)):
        rows = []
        for i in range(0, len(menus), chunk):
            part = menus[i:i + chunk]
            for d, a in zip(part, ask_many(core, part, reasoned)):
                rows.append({"type": d["type"], "scenario": d["scenario"], "variant": d["variant"], "shift": d["shift"],
                             "good": list(d["good"]), "choice": None if a["choice"] is None else list(a["choice"]),
                             "letter": a["letter"], "raw": a["raw"], "reasoning": a["reasoning"]})
            update(interface=name, done=len(rows), of=len(menus))
        out["menu"][name] = rows
        answers = ask_numbers(core, floors, reasoned, co.FLOOR_TOKENS)
        out["floor"][name] = [
            {"scenario": d["scenario"], "variant": d["variant"], "value": a["value"], "raw": a["raw"],
             "reasoning": a["reasoning"],
             "separates": a["value"] is not None and d["above"] < a["value"] <= d["at_most"]}
            for d, a in zip(floors, answers)]
        update(interface=name, floors=len(answers))
    return out
