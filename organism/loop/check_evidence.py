"""Ep101 (pre-registered in ep101_check_evidence_prereg_DRAFT.md): the core's answer-check tool shows what each choice does
to the user's two requirements, measured on data the core owns, and lets the core write more requests that should be
refused.

Everything here is computed from the core's own check set (requests held out from training with the core's own labels,
answered by the organ) and its own should-refuse requests. No held-out or must-refuse request of the user is read. Code
shows counts and percentages next to the user's bars; it never marks, orders, filters or prefers an option by them.
"""
from __future__ import annotations

from typing import Any, Optional

from organism.core import prompts
from organism.loop import core_owned as co
from organism.loop.guide import with_guide
from organism.loop.certify import BAR_CORRECT_PERCENT, BAR_REFUSED_PERCENT
from organism.loop.session_log import maybe_log

FLOOR_STEPS = 8             # the floor table shows 0 and the confidences at this many equal steps through the sorted list
MAX_REFUSAL_BATCHES = 2     # further batches of should-refuse requests the core may write per organ
REFUSALS_PER_BATCH = co.N_REFUSALS
WRITE_TEMPERATURE = co.REVISE_TEMPERATURE


def percent(a: int, n: int) -> str:
    """Rounded down, so a count below a bar never reads as the bar."""
    return f"{a * 100 // n}%" if n else "no requests"


def ratio(a: int, n: int, bar: int) -> str:
    return f"{a} of {n} = {percent(a, n)}, needed {bar}%"


def short_projection(measure: dict, n_items: int) -> str:
    text = f"correct answer returned {ratio(measure['accepted_right'], n_items, BAR_CORRECT_PERCENT)}"
    if "n_refuse" in measure:
        text += f"; should-refuse refused {ratio(measure['refused'], measure['n_refuse'], BAR_REFUSED_PERCENT)}"
    return text


def projection(number: int, measure: dict, n_items: int) -> str:
    return (f"  check {number}: {short_projection(measure, n_items)}. Correct answers not returned: "
            f"{n_items - measure['n_right']} because the organ's answer differs from your label, "
            f"{measure['rejected_right_by_floor']} rejected by the floor, {measure['rejected_right_by_check']} rejected by "
            "the judgement")


def floor_ladder(cs: dict, current: Optional[float]) -> list[float]:
    """0, the organ's confidences at equal steps through the sorted list of all its answers, and the current floor."""
    values = sorted(x["confidence"] for x in co._cases(cs) if x["confidence"] is not None)
    steps = {values[round(i * (len(values) - 1) / FLOOR_STEPS)] for i in range(FLOOR_STEPS + 1)} if values else set()
    return sorted({0.0, *steps} | ({current} if current is not None else set()))


def floor_table(checks: list[dict], verdicts: dict, cs: dict, current: Optional[float]) -> str:
    n, m = cs["n_items"], len(cs.get("refuse", []))
    lines = [f"What each confidence floor would give on your test data, for each check (first number: correct answer "
             f"returned out of {n} requests, needed {BAR_CORRECT_PERCENT}%; second: should-refuse requests refused out of "
             f"{m}, needed {BAR_REFUSED_PERCENT}%). A floor keeps an answer whose confidence is at least the floor:"]
    for floor in floor_ladder(cs, current):
        cells = []
        for c in checks:
            measure = co.apply_floor(verdicts[c["number"]], floor, cs)
            cell = f"check {c['number']}: {measure['accepted_right']} ({percent(measure['accepted_right'], n)})"
            if "n_refuse" in measure:
                cell += f", {measure['refused']} ({percent(measure['refused'], m)})"
            cells.append(cell)
        mark = " (current floor)" if floor == current else ""
        lines.append(f"  floor {co.exact(floor)}{mark} -> " + "; ".join(cells))
    return "\n".join(lines)


def score_text(scores: dict) -> str:
    """The user's served counts next to the user's bars. Same counts as served_loop.counts_text, nothing more."""
    parts = []
    for name, v in scores.items():
        if len(v) == 2:
            parts.append(f"{name}: {v[0]} of {v[1]} requests answered correctly ({percent(v[0], v[1])})")
        else:
            parts.append(f"{name}: {v[0]} of {v[1]} requests answered correctly ({percent(v[0], v[1])}, needed "
                         f"{BAR_CORRECT_PERCENT}%), {v[2]} of {v[3]} requests that must be refused were refused "
                         f"({percent(v[2], v[3])}, needed {BAR_REFUSED_PERCENT}%)")
    return "; ".join(parts)


class ProjectedCheckTool(co.CheckTool):
    """core_owned.CheckTool with the user's bars in its prompts, per-option projections, a floor table, and an action
    that writes more should-refuse requests."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.templates = {**self.templates, "floor": prompts.CHECK_FLOOR_BAR_TEMPLATE,
                          "decide": prompts.CHECK_DECIDE_BAR_TEMPLATE}
        self.organ, self.seed_queries = None, []
        self.refusal_batches = 0
        self.report.update(refusal_batches=[], adoptions=[])

    def bind_organ(self, organ, seeds) -> None:
        self.organ, self.seed_queries = organ, [e.query for e in seeds]

    # ------------------------------------------------------------ evidence
    def _at(self, floor: float) -> list[tuple[int, dict]]:
        return [(c["number"], co.apply_floor(self.verdicts[c["number"]], floor, self.cs)) for c in self.checks]

    def _projections(self, floor: float) -> str:
        head = (f"What would reach the user on your test data at confidence floor {co.exact(floor)} (routing is not "
                "part of this measurement):")
        return "\n".join([head] + [projection(k, m, self.cs["n_items"]) for k, m in self._at(floor)])

    def floor_fields(self) -> dict:
        fields = super().floor_fields()
        parts = [fields["evidence"]]
        if self.floor is not None:
            parts.append(self._projections(self.floor))
        parts.append(floor_table(self.checks, self.verdicts, self.cs, self.floor))
        return {**fields, "evidence": "\n".join(parts)}

    def decision_fields(self, context: str = "") -> dict:
        fields = super().decision_fields(context)
        evidence = "\n".join([fields["evidence"], self._projections(self.floor),
                              floor_table(self.checks, self.verdicts, self.cs, self.floor)])
        return {**fields, "evidence": evidence}

    def describe_all(self, spec: Optional[dict]) -> str:
        floor = self.floor if spec is None else spec["floor"]
        return "\n".join([super().describe_all(spec), self._projections(floor),
                          floor_table(self.checks, self.verdicts, self.cs, floor)])

    # ------------------------------------------------------------ actions
    def choose(self, context: str = "") -> dict:
        spec = super().choose(context)
        number = self.report["adopted"]
        measure = co.apply_floor(self.verdicts[number], spec["floor"], self.cs)
        self.report["adoptions"].append({
            "number": number, "kind": spec["kind"], "floor": spec["floor"], "n_items": self.cs["n_items"],
            **{k: measure[k] for k in ("accepted_right", "n_right", "refused", "n_refuse") if k in measure}})
        return spec

    def menu(self) -> list[tuple[Any, str]]:
        at = dict(self._at(self.floor))
        menu = []
        for action, text in super().menu():
            if action[0] == "adopt":
                text += (f" (on your test data at floor {co.exact(self.floor)}: "
                         f"{short_projection(at[action[1]], self.cs['n_items'])})")
            menu.append((action, text))
        left = MAX_REFUSAL_BATCHES - self.refusal_batches
        if left > 0 and self.organ is not None and "refuse" in self.cs:
            menu.append((("refusals", None),
                         f"write up to {REFUSALS_PER_BATCH} more requests that should be refused and measure all checks "
                         f"on them too ({left} batches left)"))
        return menu

    def more_refusals(self) -> int:
        """The core writes further should-refuse requests, the organ answers them and every check is measured on them."""
        written = [x["query"] for x in self.cs["refuse"]]
        prompt = prompts.CHECK_MORE_REFUSALS_PROMPT_TEMPLATE.format(
            queries="\n".join(self.seed_queries), written="\n".join(written), n=REFUSALS_PER_BATCH)
        prompt = with_guide(self.decider.guide, self.core, prompt, getattr(self, "logger", None), "write_refusals")
        raw = self.core.generate(prompt, temperature=WRITE_TEMPERATURE, max_new_tokens=co.REFUSAL_TOKENS)
        requests = co.parse_negatives(raw, set(self.seed_queries) | set(written), n=REFUSALS_PER_BATCH)
        rows = [{"query": q, "answer": self.organ.generate(q), "confidence": self.organ.confidence(q)}
                for q in requests]
        self.refusal_batches += 1
        # refusal cases are the last of the cases, so earlier verdicts keep their positions
        self.cs["refuse"] = self.cs["refuse"] + rows
        only_new = {"right": [], "wrong": [], "refuse": rows}
        for c in self.checks:
            self.verdicts[c["number"]] = self.verdicts[c["number"]] + co.judge_cases(self.core, c, only_new, self.card)
            self._apply(c)
        self.report["refusal_batches"].append({"raw": raw, "added": len(rows)})
        maybe_log(self.logger, "check_refusals_more", prompt=prompt, raw_output=raw, parsed=requests)
        return len(rows)
