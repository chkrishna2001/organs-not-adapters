"""Ep96 (pre-registered in ep96_core_owns_card_and_check_prereg_DRAFT.md): after an organ passes the gate, the core
writes the whole capability card, tests it with a routing tool and decides what to publish; then it chooses a confidence
floor and an answer check from measurements of each check. Opt-in: used only through `make_core_owned_register`, passed as
`register_fn` to `run_core_decided_acquisition`.

Code here only builds evidence, parses answers strictly and executes the choice. It never prefers a version or a check: a
card the core publishes is registered whatever its test shows. An unparseable card decision publishes nothing; an
unparseable floor or check decision leaves a check that refuses everything.

Ep97 (ep97_served_score_prereg_DRAFT.md) changes the two tools and adds an optional serving stage
(organism/loop/served_loop.py): confidences are shown exactly; a rejected correct answer says whether the floor or the
judgement rejected it; the checks are measured before the floor is chosen and the floor can be changed; an unreadable card
output is reported with the reason.

Ep98 (ep98_reasoned_decision_prereg_DRAFT.md): every card, floor, check and serving choice goes through one `Decider`
(organism/loop/decide.py), which may give the core room to reason first and may show every check's examples.

Nothing here sees the user's validation examples, the evaluation items, the probes or any task-generator answer. Routing
tests use unlabeled user inputs and requests the core writes; check evidence uses the core's own labels and decoys made by
code.
"""
from __future__ import annotations

import functools
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Optional

from organism.core.fit import fit
from organism.core import prompts
from organism.core.frozen_core import Example
from organism.loop import answer_check as ac
from organism.loop.guide import with_guide
from organism.loop.core_decided import NoDecision
from organism.loop.decide import Decider
from organism.loop.orchestrator import route_query
from organism.loop.served_loop import serve_and_revise
from organism.loop.session_log import maybe_log
from organism.organs.organ import Organ, calibrate_confidence
from organism.registry.registry import CapabilityCard, Registry

MAX_CARD_VERSIONS = 6
N_OWN_TESTS = 20
N_NEGATIVES = 5
FAILURES_SHOWN = 6
MAX_CHECKS = 6
CHECK_SET_SIZE = 40
EXAMPLES_SHOWN = 4
REVISE_TEMPERATURE = 0.8
NEGATIVE_TOKENS = 200
CARD_TOKENS = 400
INSTRUCTION_TOKENS = 800  # at 300 the core's judging instructions were cut off mid-sentence (Ep101, dev phase)
PROGRAM_TOKENS = 1500
FLOOR_TOKENS = 32  # an exact confidence has up to about 20 characters, one token per digit
MAX_FLOOR_CHANGES = 3
SHOWN_TEXT_CHARS = 700
N_REFUSALS = 10
REFUSAL_TOKENS = 300
CARD_KEYS = {"description", "example_queries", "io_format"}


# ------------------------------------------------------------------ parsing
def read_card(raw: str) -> tuple[Optional[dict], Optional[str]]:
    """(card, None), or (None, why not). One JSON object with exactly the three keys; text around the outermost braces,
    such as a code fence, is ignored. Ep99: a raw line break or tab inside a string is accepted as that character."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0:
        return None, "there is no opening brace {"
    if end <= start:
        return None, "there is no closing brace }, so the JSON object is incomplete"
    body = raw[start:end + 1]
    try:
        d = json.loads(body, strict=False)
    except json.JSONDecodeError as exc:
        near = body[max(0, exc.pos - 30):exc.pos + 10]
        return None, f"JSON error: {exc.msg}, at line {exc.lineno} column {exc.colno}, near {near!r}"
    except ValueError as exc:
        return None, f"JSON error: {exc}"
    if not isinstance(d, dict):
        return None, "the JSON value is not an object"
    if set(d) != CARD_KEYS:
        return None, (f"the keys must be exactly {sorted(CARD_KEYS)}; missing {sorted(CARD_KEYS - set(d))}, "
                      f"not allowed {sorted(set(d) - CARD_KEYS)}")

    def text(v) -> bool:
        return isinstance(v, str) and bool(v.strip())

    for key in ("description", "io_format"):
        if not text(d[key]):
            return None, f'"{key}" must be a non-empty string'
    q = d["example_queries"]
    if not (isinstance(q, list) and len(q) == 3 and all(map(text, q))):
        return None, '"example_queries" must be a list of exactly 3 non-empty strings'
    return d, None


def parse_card(raw: str) -> Optional[dict]:
    return read_card(raw)[0]


# Ep103: a label the writer put before the request itself ("Request: ...", "**Request 3:** ..."), seen in Ep102.
# Development phase before Ep105: also "Refuse request: ...", which stayed inside stored should-refuse requests.
_REQUEST_LABEL = re.compile(r"^[*_]*\s*(?:(?:should[- ](?:be[- ])?)?refused?[- ]+)?request(?:\s*#?\d+)?"
                            r"\s*[*_]*\s*:\s*[*_]*\s*", re.IGNORECASE)


def parse_negatives(raw: str, exclude: set[str], n: int = N_NEGATIVES) -> list[str]:
    out: list[str] = []
    for line in raw.splitlines():
        s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        s = _REQUEST_LABEL.sub("", s).strip().strip('"').strip()
        if s and s not in exclude and s not in out:
            out.append(s)
    return out[:n]


# ------------------------------------------------------------------ routing test tool
def routing_test(core, published: list, draft: CapabilityCard, own: list[str], negatives: list[str], work_dir: Path,
                 route_fn=route_query, registry_cls=Registry) -> dict:
    """The production routing over the published cards plus the draft: own requests must reach the draft, each earlier
    card's stored requests must still reach it, and the core's negatives must reach nothing."""
    registry = registry_cls(cards_dir=work_dir)
    others = [c for c in published if c.name != draft.name]
    for card in others:
        registry.add(card)
    registry.add(draft)
    cases = [("own", q, draft.name) for q in own]
    cases += [(f"earlier:{c.name}", q, c.name) for c in others for q in c.routing_tests]
    cases += [("negative", q, None) for q in negatives]
    rows = []
    for group, query, expected in cases:
        r = route_fn(query, registry, core)
        rows.append({"group": group, "query": query, "expected": expected, "got": r.organ, "stage": r.stage,
                     "ok": r.organ == expected})

    def count(prefix: str) -> list[int]:
        mine = [x for x in rows if x["group"].startswith(prefix)]
        return [sum(x["ok"] for x in mine), len(mine)]

    return {"own": count("own"), "earlier": count("earlier:"), "negative": count("negative"), "rows": rows}


def test_summary(t: dict) -> str:
    parts = [f"this organ's requests routed to it: {t['own'][0]} of {t['own'][1]}"]
    if t["earlier"][1]:
        parts.append(f"earlier organs' requests still routed correctly: {t['earlier'][0]} of {t['earlier'][1]}")
    if t["negative"][1]:
        parts.append(f"requests no organ should handle, routed to no organ: {t['negative'][0]} of {t['negative'][1]}")
    return "; ".join(parts)


def test_failures(t: dict, limit: int = FAILURES_SHOWN) -> str:
    """Up to `limit` failing requests, taken in turn from each group so that no kind of failure hides another."""
    groups: dict[str, list] = {}
    for row in t["rows"]:
        if not row["ok"]:
            groups.setdefault(row["group"], []).append(row)
    picked: list = []
    while len(picked) < limit and any(groups.values()):
        for rows in groups.values():
            if rows and len(picked) < limit:
                picked.append(rows.pop(0))
    return "\n".join(f'- "{r["query"]}" went to {r["got"] or "no organ"} (should go to {r["expected"] or "no organ"})'
                     for r in picked)


def card_menu(versions: list[dict]) -> list[tuple[Any, str]]:
    menu: list[tuple[Any, str]] = [(("publish", x["version"]), f"publish version {x['version']}")
                                   for x in versions if x["card"] is not None]
    if len(versions) < MAX_CARD_VERSIONS:
        menu.append((("new", None), f"write a new version and test it ({MAX_CARD_VERSIONS - len(versions)} left)"))
    menu.append((("none", None), "publish no card: the organ will not receive any request"))
    return menu


def _version_lines(versions: list[dict]) -> str:
    lines = []
    for v in versions:
        if v["card"] is None:
            lines.append(f"Version {v['version']}: not tested, because the output could not be read as a card: "
                         f"{v['error']}.\n  The output was: {v['raw'][:SHOWN_TEXT_CHARS]!r}")
        else:
            lines.append(f"Version {v['version']}: {json.dumps(v['card'])}\n  results: {test_summary(v['test'])}")
        for note in v.get("served", []):
            lines.append(f"  served on the user's held-out requests: {note}")
    latest = versions[-1]
    if latest["card"] is not None:
        failures = test_failures(latest["test"])
        lines.append(f"Failing requests of version {latest['version']}:\n{failures}" if failures
                     else f"Version {latest['version']} had no failing requests.")
    return "\n".join(lines)


class CardTool:
    """Write a card version, test its routing, and let the core publish a version, write another or publish none. The
    versions are kept in `report` for later revisions (Ep97)."""

    def __init__(self, core, skill_name: str, seeds: list[Example], test_inputs: list[str], published: list,
                 draft_fn: Callable[[dict], CapabilityCard], work_dir: Path, shift: int, report: dict, logger=None,
                 route_fn=route_query, registry_cls=Registry, decider: Optional[Decider] = None):
        self.core, self.skill_name, self.test_inputs = core, skill_name, list(test_inputs)
        self.published, self.draft_fn, self.work_dir = published, draft_fn, Path(work_dir)
        self.decider = decider or Decider(shift)
        self.report, self.logger, self.route_fn, self.registry_cls = report, logger, route_fn, registry_cls
        self.seed_block = core._render_seed_block(seeds)
        neg_prompt = prompts.CARD_NEGATIVES_PROMPT_TEMPLATE.format(
            queries="\n".join(fit([e.query for e in seeds])), n=N_NEGATIVES)
        neg_raw = core.generate(neg_prompt, temperature=0.0, max_new_tokens=NEGATIVE_TOKENS)
        self.negatives = parse_negatives(neg_raw, {e.query for e in seeds})
        self.versions: list[dict] = []
        report.update(test_inputs=self.test_inputs, negatives=self.negatives, negatives_raw=neg_raw,
                      versions=self.versions, decisions=[], published_version=None)
        maybe_log(logger, "card_negatives", raw_output=neg_raw, parsed=self.negatives, prompt=neg_prompt)

    def write(self) -> None:
        k = len(self.versions) + 1
        history = "" if not self.versions else (
            f"\nVersions of the card already tested:\n{_version_lines(self.versions)}\n\nWrite a new version.\n")
        prompt = prompts.CARD_WRITE_PROMPT_TEMPLATE.format(
            router_instructions=prompts.CARD_MATCH_SYSTEM_PROMPT, name=self.skill_name, seed_block=self.seed_block,
            history=history)
        temperature = 0.0 if k == 1 else REVISE_TEMPERATURE
        raw = self.core.generate(prompt, temperature=temperature, max_new_tokens=CARD_TOKENS)
        card, error = read_card(raw)
        v = {"version": k, "temperature": temperature, "raw": raw, "card": card, "error": error, "test": None}
        self.versions.append(v)
        if card is not None:
            v["test"] = routing_test(self.core, self.published, self.draft_fn(card), self.test_inputs, self.negatives,
                                     self.work_dir / f"v{k}", route_fn=self.route_fn, registry_cls=self.registry_cls)
        maybe_log(self.logger, "card_version", skill_name=self.skill_name, version=k, card=card, raw_output=raw,
                  error=error, prompt=prompt,
                  test=None if card is None else {g: v["test"][g] for g in ("own", "earlier", "negative")})

    def choose(self, write_first: bool) -> Optional[int]:
        """The version number the core publishes, or None. Raises NoDecision."""
        if write_first and len(self.versions) < MAX_CARD_VERSIONS:
            self.write()
        while True:
            k = len(self.versions)
            action, which = self.decider.menu(
                self.core, "card_publish", prompts.CARD_DECIDE_PROMPT_TEMPLATE, card_menu(self.versions), self.logger,
                k, {"name": self.skill_name, "evidence": _version_lines(self.versions)})
            self.report["decisions"].append({"after_version": k, "action": action, "version": which})
            if action != "new":
                self.report["published_version"] = which
                return which
            self.write()

    def card(self, version: int) -> CapabilityCard:
        return self.draft_fn(self.versions[version - 1]["card"])


def own_card(core, skill_name: str, seeds: list[Example], test_inputs: list[str], published: list,
             draft_fn: Callable[[dict], CapabilityCard], work_dir: Path, shift: int, report: dict, logger=None,
             route_fn=route_query, registry_cls=Registry) -> Optional[CapabilityCard]:
    """Returns the card the core chose to publish, or None. `report` is filled as the stage runs."""
    tool = CardTool(core, skill_name, seeds, test_inputs, published, draft_fn, work_dir, shift, report, logger=logger,
                    route_fn=route_fn, registry_cls=registry_cls)
    version = tool.choose(write_first=True)
    return None if version is None else tool.card(version)


# ------------------------------------------------------------------ answer check tool
def make_decoys(items: list[tuple[str, str]], seed: str) -> list[tuple[str, str]]:
    """One wrong answer per (query, right answer): in turn another item's answer, two adjacent characters swapped, one
    character replaced. Never equal to the right answer; an item for which none can be built gets no decoy."""
    rng = random.Random(seed)
    alphabet = sorted({ch for _q, a in items for ch in a})
    out = []
    for i, (q, a) in enumerate(items):
        other = [b for _q, b in items[i + 1:] + items[:i] if b != a][:1]
        swaps = [j for j in range(len(a) - 1) if a[j] != a[j + 1]]
        made = {0: other[0] if other else None}
        if swaps:
            j = rng.choice(swaps)
            made[1] = a[:j] + a[j + 1] + a[j] + a[j + 2:]
        if a and len(alphabet) > 1:
            j = rng.randrange(len(a))
            made[2] = a[:j] + rng.choice([c for c in alphabet if c != a[j]]) + a[j + 1:]
        wrong = made.get(i % 3) or next((x for x in made.values() if x), None)
        if wrong is not None and wrong != a:
            out.append((q, wrong))
    return out


def build_check_set(organ, val_pairs: list[tuple[str, str]], seed: str) -> dict:
    items = list(val_pairs)[:CHECK_SET_SIZE]
    right, wrong = [], []
    for q, label in items:
        answer, confidence = organ.generate(q), organ.confidence(q)
        (right if answer == label else wrong).append({"query": q, "answer": answer, "confidence": confidence})
    wrong += [{"query": q, "answer": a, "confidence": None} for q, a in make_decoys(items, seed)]
    return {"n_items": len(items), "right": right, "wrong": wrong}


def build_refusals(core, organ, seeds: list[Example], logger=None, guide=None) -> dict:
    """Ep99: requests the core writes that the organ should not answer, each answered by the organ, so that every check
    can be measured on whether it rejects them."""
    prompt = prompts.CHECK_REFUSALS_PROMPT_TEMPLATE.format(queries="\n".join(fit([e.query for e in seeds])), n=N_REFUSALS)
    prompt = with_guide(guide, core, prompt, logger, "write_refusals")
    raw = core.generate(prompt, temperature=0.0, max_new_tokens=REFUSAL_TOKENS)
    requests = parse_negatives(raw, {e.query for e in seeds}, n=N_REFUSALS)
    rows = [{"query": q, "answer": organ.generate(q), "confidence": organ.confidence(q)} for q in requests]
    maybe_log(logger, "check_refusals", prompt=prompt, raw_output=raw, parsed=requests)
    return {"raw": raw, "cases": rows}


def _cases(cs: dict) -> list:
    return cs["right"] + cs["wrong"] + cs.get("refuse", [])


def exact(x: float) -> str:
    """A confidence or floor as shown to the core: the shortest text that reads back as exactly the same number."""
    return repr(float(x))


def _spread(values: list[float]) -> str:
    if not values:
        return "none"
    s = sorted(values)
    return f"{len(s)} answers, confidence min {exact(s[0])}, median {exact(s[len(s) // 2])}, max {exact(s[-1])}"


def floor_evidence(cs: dict) -> str:
    organ_wrong = [x["confidence"] for x in cs["wrong"] if x["confidence"] is not None]
    text = (f"organ answers equal to the reference: {_spread([x['confidence'] for x in cs['right']])}\n"
            f"organ answers different from the reference: {_spread(organ_wrong)}")
    if "refuse" in cs:
        text += ("\norgan answers to your requests that should be refused: "
                 f"{_spread([x['confidence'] for x in cs['refuse']])}")
    return text


def judge_cases(core, check: dict, cs: dict, card: dict) -> list[tuple[bool, Optional[str]]]:
    """The judgement alone (no floor) on every case, right answers first: (accepted, program error)."""
    out = []
    for x in _cases(cs):
        if check["kind"] == ac.PROGRAM:
            out.append(ac.program_verdict(check["text"], x["query"], x["answer"]))
        else:
            out.append((ac.run_check(core, check, x["query"], x["answer"], card), None))
    return out


def apply_floor(verdicts: list, floor: float, cs: dict) -> dict:
    """The served rule (floor and judgement). A decoy has no organ confidence: the judgement alone decides it. A rejected
    correct answer records what rejected it."""
    n_right = len(cs["right"])
    first_refusal = n_right + len(cs["wrong"])
    wrongly_rejected, wrongly_accepted, accepted_requests = [], [], []
    accepted_right = rejected_wrong = by_floor = by_check = refused = 0
    errors = [err for _ok, err in verdicts if err]
    for i, (x, (ok, err)) in enumerate(zip(_cases(cs), verdicts)):
        below = x["confidence"] is not None and x["confidence"] < floor
        served = bool(ok and not below and not ac.declines(x["answer"]))
        if i >= first_refusal:
            refused += not served
            if served:
                accepted_requests.append([x["query"], x["answer"]])
            continue
        if i >= n_right:
            rejected_wrong += not served
            if served:
                wrongly_accepted.append([x["query"], x["answer"]])
            continue
        accepted_right += served
        if served:
            continue
        if ac.declines(x["answer"]):
            by_check += 1
            why = "the organ itself declined the request"
        elif below:
            by_floor += 1
            why = (f"rejected by the floor: its confidence {exact(x['confidence'])} is below {exact(floor)}; the "
                   f"judgement alone {'accepts' if ok else 'rejects'} it")
        else:
            by_check += 1
            why = (f"rejected by the judgement (its confidence {exact(x['confidence'])} passes the floor)"
                   + (f": {err}" if err else ""))
        wrongly_rejected.append([x["query"], x["answer"], why])
    out = {"accepted_right": accepted_right, "n_right": n_right, "rejected_wrong": rejected_wrong,
           "n_wrong": len(cs["wrong"]), "rejected_right_by_floor": by_floor, "rejected_right_by_check": by_check,
           "wrongly_rejected": wrongly_rejected, "wrongly_accepted": wrongly_accepted,
           "program_errors": len(errors), "first_program_error": errors[0] if errors else None}
    if "refuse" in cs:
        out.update(refused=refused, n_refuse=len(cs["refuse"]), accepted_requests=accepted_requests)
    return out


def measure_check(core, check: dict, floor: float, cs: dict, card: dict) -> dict:
    return apply_floor(judge_cases(core, check, cs, card), floor, cs)


CHECK_TEMPLATES = {"floor": prompts.CHECK_FLOOR_PROMPT_TEMPLATE, "decide": prompts.CHECK_DECIDE_PROMPT_TEMPLATE,
                   "instructions": prompts.CHECK_INSTRUCTIONS_PROMPT_TEMPLATE,
                   "program": prompts.CHECK_PROGRAM_PROMPT_TEMPLATE}
# Ep99: the same prompts with the user's requirement that some requests be refused.
REFUSAL_CHECK_TEMPLATES = {"floor": prompts.CHECK_FLOOR_REFUSAL_TEMPLATE,
                           "decide": prompts.CHECK_DECIDE_REFUSAL_TEMPLATE,
                           "instructions": prompts.CHECK_INSTRUCTIONS_REFUSAL_TEMPLATE,
                           "program": prompts.CHECK_PROGRAM_REFUSAL_TEMPLATE}

_KIND_TEXT = {ac.STANDARD: "the standard judgement (is the answer plausibly responsive, given the card)",
              ac.ACCEPT_ALL: "no judgement: the confidence floor only",
              ac.INSTRUCTIONS: "your judging instructions", ac.PROGRAM: "your Python check"}


def _check_lines(checks: list[dict], examples_of: Optional[dict] = None, all_examples: bool = False) -> str:
    """Counts of every check in `checks`, then the example cases of `examples_of` (default: the last one), or of every
    check with `all_examples`."""
    lines = []
    for c in checks:
        m = c["measure"]
        head = f"Check {c['number']}: {_KIND_TEXT[c['kind']]}"
        if c.get("text"):
            head += f":\n  {c['text'][:SHOWN_TEXT_CHARS]!r}"
        lines.append(head)
        lines.append(f"  correct answers accepted: {m['accepted_right']} of {m['n_right']} (rejected by the floor: "
                     f"{m['rejected_right_by_floor']}, rejected by the judgement after passing the floor: "
                     f"{m['rejected_right_by_check']}); wrong answers rejected: {m['rejected_wrong']} of {m['n_wrong']}")
        if "n_refuse" in m:
            lines.append(f"  answers to your requests that should be refused, rejected: {m['refused']} of {m['n_refuse']}")
        if m["program_errors"]:
            lines.append(f"  the program failed on {m['program_errors']} answers, first error: {m['first_program_error']}")
    for shown in (checks if all_examples else [examples_of or checks[-1]]):
        m, n = shown["measure"], shown["number"]
        if m["wrongly_rejected"]:
            lines.append(f"Correct answers wrongly rejected by check {n}:")
            lines += [f'  - request "{r[0]}", answer "{r[1]}": {r[2]}' for r in m["wrongly_rejected"][:EXAMPLES_SHOWN]]
        if m["wrongly_accepted"]:
            lines.append(f"Wrong answers wrongly accepted by check {n}:")
            lines += [f'  - request "{r[0]}", answer "{r[1]}"' for r in m["wrongly_accepted"][:EXAMPLES_SHOWN]]
        if m.get("accepted_requests"):
            lines.append(f"Requests that should be refused whose answer check {n} accepted:")
            lines += [f'  - request "{r[0]}", answer "{r[1]}"' for r in m["accepted_requests"][:EXAMPLES_SHOWN]]
    return "\n".join(lines)


def _judge_view(card: dict) -> tuple:
    """The part of a card that a judging prompt shows."""
    return card.get("name"), card.get("description"), json.dumps(card.get("example_queries")), card.get("io_format")


class CheckTool:
    """The core's tool for choosing what its organ's answers must pass: measured checks, a confidence floor it can change,
    and an adoption. Checks and floor are kept for later revisions (Ep97)."""

    def __init__(self, core, skill_name: str, seeds: list[Example], card: dict, cs: dict, shift: int, report: dict,
                 logger=None, decider: Optional[Decider] = None, templates: Optional[dict] = None):
        self.templates = templates or CHECK_TEMPLATES
        self.core, self.skill_name, self.card, self.cs = core, skill_name, dict(card), cs
        self.decider = decider or Decider(shift)
        self.report, self.logger = report, logger
        self.seed_block = core._render_seed_block(seeds)
        self.floor: Optional[float] = None
        self.floor_changes = 0
        self.checks: list[dict] = []
        self.verdicts: dict[int, list] = {}
        report.update(check_set=cs, floor=None, floor_raw=None, floors=[], checks=self.checks, decisions=[],
                      adopted=None)

    def _apply(self, c: dict) -> None:
        # before a floor is chosen the measurements are of the judgement alone
        c["measure"] = apply_floor(self.verdicts[c["number"]], 0.0 if self.floor is None else self.floor, self.cs)
        maybe_log(self.logger, "check_measured", skill_name=self.skill_name, number=c["number"],
                  check_kind=c["kind"], text=c["text"], floor=self.floor,
                  **{k: c["measure"][k] for k in ("accepted_right", "n_right", "rejected_wrong", "n_wrong",
                                                  "rejected_right_by_floor", "rejected_right_by_check",
                                                  "program_errors", "refused", "n_refuse") if k in c["measure"]})

    def _measure(self, c: dict) -> None:
        self.verdicts[c["number"]] = judge_cases(self.core, c, self.cs, self.card)
        self._apply(c)

    def add(self, kind: str, text: str = "", source: Optional[str] = None, prompt: Optional[str] = None) -> None:
        c = {"number": len(self.checks) + 1, "kind": kind, "text": text, "raw": source, "prompt": prompt}
        self.checks.append(c)
        self._measure(c)

    def set_card(self, card: dict) -> None:
        """A judgement may read the card, so a card with other text means new measurements."""
        if _judge_view(card) != _judge_view(self.card):
            self.card = dict(card)
            for c in self.checks:
                self._measure(c)

    def floor_fields(self) -> dict:
        lines = [floor_evidence(self.cs),
                 "The judgements of the checks measured so far, without any floor:" if self.floor is None
                 else f"The checks measured so far, at the current floor {exact(self.floor)}:",
                 _check_lines(self.checks, all_examples=self.decider.full_evidence)]
        return {"name": self.skill_name, "evidence": "\n".join(lines)}

    def choose_floor(self) -> float:
        try:
            floor = self.decider.number(self.core, "confidence_floor", self.templates["floor"],
                                        FLOOR_TOKENS, self.logger, len(self.report["floors"]) + 1, self.floor_fields())
        except NoDecision as exc:
            self.report["floor_raw"] = exc.raw
            self.report["floors"].append(None)
            raise
        self.report["floors"].append(floor)
        self.floor = self.report["floor"] = floor
        for c in self.checks:
            self._apply(c)
        return floor

    def start(self) -> None:
        """Measure the two starting checks, then ask for the floor."""
        self.add(ac.STANDARD)
        self.add(ac.ACCEPT_ALL)
        self.choose_floor()

    def spec(self, number: int) -> dict:
        c = self.checks[number - 1]
        return {"kind": c["kind"], "text": c["text"], "floor": self.floor}

    def menu(self) -> list[tuple[Any, str]]:
        menu: list[tuple[Any, str]] = [(("adopt", c["number"]), f"adopt check {c['number']}") for c in self.checks]
        if len(self.checks) < MAX_CHECKS:
            left = MAX_CHECKS - len(self.checks)
            menu.append((("write", ac.INSTRUCTIONS),
                         f"write new judging instructions and measure them ({left} new checks left)"))
            menu.append((("write", ac.PROGRAM),
                         f"write a Python check function and measure it ({left} new checks left)"))
        if self.floor_changes < MAX_FLOOR_CHANGES:
            menu.append((("floor", None), "change the confidence floor and measure all checks at the new floor "
                         f"({MAX_FLOOR_CHANGES - self.floor_changes} changes left)"))
        return menu

    def decision_fields(self, context: str = "") -> dict:
        return {"name": self.skill_name, "floor": exact(self.floor), "context": context,
                "evidence": _check_lines(self.checks, all_examples=self.decider.full_evidence)}

    def choose(self, context: str = "") -> dict:
        """The check spec the core adopts: {"kind", "text", "floor"}. Raises NoDecision."""
        while True:
            action, which = self.decider.menu(
                self.core, "answer_check", self.templates["decide"], self.menu(), self.logger,
                len(self.checks), self.decision_fields(context))
            self.report["decisions"].append({"after_check": len(self.checks), "action": action, "which": which,
                                             "floor": self.floor})
            if action == "adopt":
                self.report["adopted"] = which
                return self.spec(which)
            if action == "refusals":  # Ep101: offered only by check_evidence.ProjectedCheckTool
                self.more_refusals()
                continue
            if action == "floor":
                self.floor_changes += 1
                self.choose_floor()
                continue
            history = f"\nChecks already measured:\n{_check_lines(self.checks)}\n"
            template = self.templates["instructions" if which == ac.INSTRUCTIONS else "program"]
            temperature = REVISE_TEMPERATURE if any(c["kind"] == which for c in self.checks) else 0.0
            prompt = template.format(seed_block=self.seed_block, history=history)
            written = self.core.generate(
                prompt, temperature=temperature,
                max_new_tokens=INSTRUCTION_TOKENS if which == ac.INSTRUCTIONS else PROGRAM_TOKENS)
            text = written.strip() if which == ac.INSTRUCTIONS else self.core._extract_code_block(written)
            self.add(which, text, written, prompt)

    def describe(self, spec: dict) -> str:
        """One check at one floor, with its measurements and examples (for the serving stage)."""
        c = next(c for c in self.checks if c["kind"] == spec["kind"] and c["text"] == spec["text"])
        at = {**c, "measure": apply_floor(self.verdicts[c["number"]], spec["floor"], self.cs)}
        return f"confidence floor {exact(spec['floor'])}\n{_check_lines([at])}"

    def describe_all(self, spec: Optional[dict]) -> str:
        """Every measured check, each applied at the floor of `spec` (without one: at the current floor)."""
        floor = self.floor if spec is None else spec["floor"]
        at = [{**c, "measure": apply_floor(self.verdicts[c["number"]], floor, self.cs)} for c in self.checks]
        head = f"All measured checks, each applied at the confidence floor {exact(floor)}:"
        if spec is not None:
            served = next(c["number"] for c in self.checks if c["kind"] == spec["kind"] and c["text"] == spec["text"])
            head = f"served now: check {served}, confidence floor {exact(floor)}\n{head}"
        return f"{head}\n{_check_lines(at, all_examples=True)}"


def own_check(core, skill_name: str, seeds: list[Example], card: dict, cs: dict, shift: int, report: dict,
              logger=None) -> dict:
    """Returns the check spec the core adopted: {"kind", "text", "floor"}."""
    tool = CheckTool(core, skill_name, seeds, card, cs, shift, report, logger=logger)
    tool.start()
    return tool.choose()


# ------------------------------------------------------------------ registration hook
def make_core_owned_register(test_inputs_fn: Callable[[], list[str]], work_dir: Path, shift: int, report: dict,
                             route_fn=route_query, registry_cls=Registry, organ_cls=Organ,
                             calibrate_fn=calibrate_confidence, score_fn: Optional[Callable] = None,
                             decider: Optional[Decider] = None, refusal_tool: bool = False,
                             serve_template: Optional[str] = None, check_tool_cls=None,
                             score_text: Optional[Callable] = None, answer_fn: Optional[Callable] = None,
                             ask_user_fn: Optional[Callable] = None,
                             spare_inputs_fn: Optional[Callable] = None,
                             ask_refuse_fn: Optional[Callable] = None) -> Callable:
    """A `register_fn` for run_core_decided_acquisition. `report` gets "card" and "check" sections (and "serve" with a
    `score_fn`), filled as the stages run so that a timeout leaves what happened.

    `score_fn(registry, skill_names) -> {skill: (correct, total)}` is the Ep97 served-path score on the user's held-out
    examples; only those counts come back here. Without it there is no serving stage. `decider` makes this skill's card,
    floor, check and serving choices (default: the one-letter interface with rotation `shift`).

    Ep99: `refusal_tool` adds the core's should-refuse requests to the check measurements and states the user's refusal
    requirement in the check prompts; `serve_template` replaces the serving prompt (for two-count scores).

    Ep101: `check_tool_cls` replaces the check tool (check_evidence.ProjectedCheckTool); `score_text` replaces how the
    served counts are written.

    Dev test 2026-12-07: `ask_refuse_fn(requests) -> [bool]` is the user saying whether should-refuse requests the core
    names should be refused (data_tool.DataPathTool's `confirm` action; not offered without it)."""
    def register(core, registry, skill_name, seeds, val_pairs, train_examples, train_result, gate_result,
                 survival_rate, device, logger, describe_fn=None, retrainer=None) -> None:
        organ = organ_cls(train_result.checkpoint_path, device=device)
        calibration = calibrate_fn(organ, val_pairs)
        organ.calibration = calibration
        path = Path(train_result.checkpoint_path).resolve()
        try:
            checkpoint = str(path.relative_to(Path.cwd())).replace("\\", "/")
        except ValueError:
            checkpoint = str(path).replace("\\", "/")
        test_inputs = list(test_inputs_fn())[:N_OWN_TESTS]

        def draft(fields: dict) -> CapabilityCard:
            return CapabilityCard(
                name=skill_name, description=fields["description"], example_queries=list(fields["example_queries"]),
                io_format=fields["io_format"], checkpoint=checkpoint, seed_accuracy=gate_result.seed_accuracy,
                val_accuracy=gate_result.val_accuracy, confidence_calibration=calibration.to_dict(),
                n_train=len(train_examples), amplify_survival_rate=survival_rate,
                answer_check={"kind": ac.REFUSE_ALL, "text": "", "floor": 1.0}, routing_tests=test_inputs)

        report["card"], report["check"] = {}, {}
        choices = decider or Decider(shift)
        others = [c for c in registry.list() if c.name != skill_name]
        try:
            card_tool = CardTool(core, skill_name, seeds, test_inputs, others, draft, Path(work_dir), shift,
                                 report["card"], logger=logger, route_fn=route_fn, registry_cls=registry_cls,
                                 decider=choices)
            version = card_tool.choose(write_first=True)
        except NoDecision as exc:
            report["card"]["no_decision"] = {"kind": exc.kind, "raw_output": exc.raw}
            maybe_log(logger, "no_decision", kind=exc.kind, raw_output=exc.raw, stage="card")
            return
        if version is None:
            maybe_log(logger, "card_not_published", skill_name=skill_name)
            return
        card = card_tool.card(version)
        registry.add(card)
        maybe_log(logger, "registered", skill_name=skill_name)
        cs = build_check_set(organ, val_pairs, f"{skill_name}:decoys")
        templates, refusals = None, None
        if refusal_tool:
            refusals = build_refusals(core, organ, seeds, logger=logger, guide=choices.guide)
            cs["refuse"], templates = refusals["cases"], REFUSAL_CHECK_TEMPLATES
        try:
            check_tool = (check_tool_cls or CheckTool)(core, skill_name, seeds, card.to_dict(), cs, shift,
                                                       report["check"], logger=logger, decider=choices,
                                                       templates=templates)
            if hasattr(check_tool, "bind_organ"):
                check_tool.bind_organ(organ, seeds)
            if refusals is not None:
                report["check"]["refusals_raw"] = refusals["raw"]
            if hasattr(check_tool, "bind_training"):  # Ep102
                check_tool.bind_training(retrainer, val_pairs, checkpoint, lambda p: organ_cls(p, device=device),
                                         test_inputs)
            if hasattr(check_tool, "bind_data"):  # Ep104: the core sizes, extends and sets aside its own test data
                more = {} if ask_refuse_fn is None else {"ask_refuse_fn": ask_refuse_fn}  # dev test 2026-12-07
                check_tool.bind_data(val_pairs, ask_user_fn, [] if spare_inputs_fn is None else spare_inputs_fn(),
                                     **more)
            if hasattr(check_tool, "bind_served"):  # Ep103: measure the served path (router, organ, check)
                check_tool.bind_served(card, others, route_fn, functools.partial(answer_fn, device=device),
                                       registry_cls, Path(work_dir) / "served")
            check_tool.start()
            chosen = check_tool.choose()
        except NoDecision as exc:
            report["check"]["no_decision"] = {"kind": exc.kind, "raw_output": exc.raw}
            maybe_log(logger, "no_decision", kind=exc.kind, raw_output=exc.raw, stage="check")
            return
        if chosen is None:  # Ep103: the core adopted none, so nothing is served for this skill
            registry.remove(skill_name)
            report["check"]["adopted_none"] = True
            maybe_log(logger, "check_adopted_none", skill_name=skill_name)
            return
        card.answer_check = chosen
        card.checkpoint = chosen.get("checkpoint", card.checkpoint)
        registry.add(card)
        maybe_log(logger, "check_adopted", skill_name=skill_name, kind_adopted=card.answer_check["kind"],
                  floor=card.answer_check["floor"])
        if score_fn is not None:
            report["serve"] = {}
            names = [c.name for c in others] + [skill_name]
            serve_and_revise(core, skill_name, registry, card_tool, check_tool, version, card.answer_check,
                             lambda: score_fn(registry, names), shift, report["serve"], test_summary, logger=logger,
                             decider=choices, template=serve_template, score_text=score_text)

    register.wants_retrainer = bool(getattr(check_tool_cls, "wants_retrainer", False))
    return register
