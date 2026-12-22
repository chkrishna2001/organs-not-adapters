"""Ep102 (pre-registered in ep102_setting_tool_prereg_DRAFT.md): the core's answer-check tool.

What the core can do here, and every choice among these is its own:
- write judging instructions or a Python check, as before;
- write a Python function `choose(settings)` that computes over its own test data. Code measures every combination of
  organ, check and floor on that data, the core's function receives all of them and returns the one it wants (or None),
  and the core may adopt what its functions returned. No floor is read off a table and none is typed as a number;
- write more requests that should be refused, to test with;
- train the organ again with should-refuse requests added to its training data, as many as it asks for.

The organ's signal is fixed and unfitted (organism/organs/doubt_organ.py) and the tool says in plain figures how far it
separates right answers from bad ones. Everything is computed from the core's own check set (requests held out from
training with the core's own labels) and its own should-refuse requests. No held-out or must-refuse request of the user is
read. Code never marks, orders, filters or prefers a setting by the user's bars.
"""
from __future__ import annotations

import random
import sys
import time
from typing import Any, Callable, Optional

from organism.core import prompts, sandbox
from organism.loop import answer_check as ac
from organism.loop.guide import consult, with_guide
from organism.loop import core_owned as co
from organism.loop.certify import BAR_CORRECT_PERCENT, BAR_REFUSED_PERCENT
from organism.loop.check_evidence import percent, ratio
from organism.loop.core_decided import NoDecision, _ask_number, parse_whole
from organism.loop.decide import Decider
from organism.loop.session_log import maybe_log

NO_FLOOR = -100.0             # below every signal: the floor keeps every answer
MAX_PROGRAMS = 5              # selection functions per organ-check stage, serving revisions included
PROGRAM_TOKENS = 900
PROGRAM_TIMEOUT_S = 2.0
EXTRA_BUILTINS = ("next", "iter")
MAX_REFUSAL_BATCHES = 2       # further batches of should-refuse test requests
REFUSALS_PER_BATCH = co.N_REFUSALS
MAX_DECLINE_REQUESTS = 1000   # should-refuse training requests of one further training
DECLINE_PER_CALL = 20
DECLINE_CALLS_FACTOR = 2      # calls made at most: this times the calls needed if every line were new
DECLINE_CALL_TOKENS = 600
INPUTS_PER_CALL = 5
EXAMPLES_SHOWN = co.EXAMPLES_SHOWN
CODE_SHOWN_CHARS = 700


def floor_text(floor: float) -> str:
    return "no floor" if floor <= NO_FLOOR else f"floor {floor!r}"


def _three(values: list[float]) -> str:
    if not values:
        return "none"
    s = sorted(values)
    return (f"{len(s)} answers, signal lowest {s[0]:.4f}, middle {s[len(s) // 2]:.4f}, highest {s[-1]:.4f}")


def separation(cs: dict) -> str:
    """Plain figures on whether the signal tells right answers from bad ones (wrong, or to a should-refuse request).
    Answers the organ itself declined are counted apart."""
    def live(rows):
        return [x["confidence"] for x in rows if x["confidence"] is not None and not ac.declines(x["answer"])]

    right, wrong, refuse = live(cs["right"]), live(cs["wrong"]), live(cs.get("refuse", []))
    declined = [sum(ac.declines(x["answer"]) for x in cs[k]) for k in ("right", "wrong")]
    declined.append(sum(ac.declines(x["answer"]) for x in cs.get("refuse", [])))
    lines = [f"  organ answers equal to your label: {_three(right)}",
             f"  organ answers different from your label: {_three(wrong)}",
             f"  organ answers to your should-refuse requests: {_three(refuse)}"]
    if any(declined):
        lines.append(f"  the organ itself declined: {declined[0] + declined[1]} requests that have a correct answer, "
                     f"{declined[2]} of {len(cs.get('refuse', []))} should-refuse requests")
    bad = wrong + refuse
    if not right or not bad:
        lines.append("  whether the signal separates right answers from bad ones cannot be measured: there is no "
                     + ("right answer" if not right else "bad answer") + " with a signal")
        return "\n".join(lines)
    pairs = len(right) * len(bad)
    higher = sum((r > b) + 0.5 * (r == b) for r in right for b in bad)
    share = 100.0 * higher / pairs
    removed = sum(b < min(right) for b in bad)
    lines.append(f"  in {share:.0f}% of all pairs of one right and one bad answer the right answer has the higher signal "
                 "(100% = the signal separates them completely, 50% = it tells nothing, below 50% = bad answers have "
                 f"the higher signal); a floor that keeps every right answer removes {removed} of the {len(bad)} bad "
                 "answers")
    if share <= 55:
        lines.append("  THE SIGNAL DOES NOT SEPARATE right answers from bad ones on this organ.")
    return "\n".join(lines)


class SettingTool:
    """Used by core_owned.make_core_owned_register and served_loop.serve_and_revise like core_owned.CheckTool."""

    wants_retrainer = True

    def __init__(self, core, skill_name: str, seeds: list, card: dict, cs: dict, shift: int, report: dict, logger=None,
                 decider: Optional[Decider] = None, templates: Optional[dict] = None, inputs: Optional[list] = None):
        self.core, self.skill_name, self.card, self.logger = core, skill_name, dict(card), logger
        self.templates = {**co.REFUSAL_CHECK_TEMPLATES, **(templates or {})}
        self.decider = decider or Decider(shift)
        self.report, self.shift = report, shift
        self.seed_block = core._render_seed_block(seeds)
        self.seed_queries = [e.query for e in seeds]
        self.inputs = list(inputs or [])          # user inputs that have a correct answer, shown when writing refusals
        self.organs: list[dict] = [{"number": 1, "organ": None, "checkpoint": None, "cs": cs, "verdicts": {}}]
        self.checks: list[dict] = []
        self.programs: list[dict] = []
        self.picks: list[dict] = []
        self.refusal_batches = 0
        self.retrainer, self.val_pairs, self.load_organ = None, [], None
        report.update(check_set=cs, floor=None, checks=self.checks, programs=self.programs, picks=self.picks,
                      decisions=[], adopted=None, adoptions=[], refusal_batches=[], retrains=[], signal=[])

    # ------------------------------------------------------------ set up
    def bind_organ(self, organ, seeds) -> None:
        self.organs[0]["organ"] = organ

    def bind_training(self, retrainer, val_pairs: list, checkpoint: str, load_organ: Callable,
                      inputs: Optional[list] = None) -> None:
        """`inputs`: unlabeled user inputs, shown when the core writes requests that should be refused."""
        self.retrainer, self.val_pairs, self.load_organ = retrainer, list(val_pairs), load_organ
        self.inputs = list(inputs or self.inputs)
        self.organs[0]["checkpoint"] = checkpoint

    # ------------------------------------------------------------ measuring
    def _judge(self, entry: dict, check: dict) -> None:
        entry["verdicts"][check["number"]] = co.judge_cases(self.core, check, entry["cs"], self.card)

    def _measure(self, organ: int, check: int, floor: float) -> dict:
        entry = self.organs[organ - 1]
        return co.apply_floor(entry["verdicts"][check], floor, entry["cs"])

    def add(self, kind: str, text: str = "", source: Optional[str] = None, prompt: Optional[str] = None) -> None:
        c = {"number": len(self.checks) + 1, "kind": kind, "text": text, "raw": source, "prompt": prompt}
        self.checks.append(c)
        for entry in self.organs:
            self._judge(entry, c)
        c["measure"] = self._measure(len(self.organs), c["number"], NO_FLOOR)
        maybe_log(self.logger, "check_measured", skill_name=self.skill_name, number=c["number"], check_kind=c["kind"],
                  text=c["text"], organs=[{k: self._counts(e["number"], c["number"], NO_FLOOR)[k]
                                           for k in ("correct_returned", "refused")} for e in self.organs])

    def _counts(self, organ: int, check: int, floor: float) -> dict:
        m = self._measure(organ, check, floor)
        cs = self.organs[organ - 1]["cs"]
        return {"organ": organ, "check": check, "floor": floor, "correct_returned": m["accepted_right"],
                "correct_total": cs["n_items"], "refused": m.get("refused", 0), "refuse_total": m.get("n_refuse", 0),
                "wrong_returned": m["n_wrong"] - m["rejected_wrong"], "wrong_total": m["n_wrong"]}

    def settings(self) -> list[dict]:
        """Every combination of organ, check and floor that gives a different result on the core's test data: no floor,
        each signal value among the organ's answers, and one above the highest."""
        out = []
        for entry in self.organs:
            values = sorted({x["confidence"] for x in co._cases(entry["cs"]) if x["confidence"] is not None})
            floors = [NO_FLOOR, *values] + ([values[-1] + 1.0] if values else [])
            out += [self._counts(entry["number"], c["number"], f) for c in self.checks for f in floors]
        return out

    def line(self, s: dict) -> str:
        c = self.checks[s["check"] - 1]
        n = self._counts(s["organ"], s["check"], s["floor"])
        text = (f"organ {n['organ']}, check {n['check']} ({co._KIND_TEXT[c['kind']]}), {floor_text(n['floor'])}: "
                f"correct answer returned {ratio(n['correct_returned'], n['correct_total'], BAR_CORRECT_PERCENT)}")
        if n["refuse_total"]:
            text += f"; should-refuse refused {ratio(n['refused'], n['refuse_total'], BAR_REFUSED_PERCENT)}"
        return text + f"; wrong answers returned {n['wrong_returned']} of {n['wrong_total']}"

    # ------------------------------------------------------------ the selection function
    def run_program(self, code: str) -> tuple[Optional[dict], Optional[str]]:
        """(the setting the function returned or None for none, error or None)."""
        settings = self.settings()
        index = {(s["organ"], s["check"], s["floor"]): i for i, s in enumerate(settings)}
        deadline = time.monotonic() + PROGRAM_TIMEOUT_S

        def watch(frame, event, arg):  # ends a runaway loop, so that no thread is left running
            if time.monotonic() > deadline:
                raise TimeoutError(f"the function did not return within {PROGRAM_TIMEOUT_S}s")
            return watch

        try:
            def call(_unused: str) -> str:
                sys.settrace(watch)  # this thread only
                fn = sandbox.compile_sandboxed_function(code, "choose", extra_builtins=EXTRA_BUILTINS)
                got = fn([dict(s) for s in settings])
                if got is None:
                    return "none"
                if not isinstance(got, dict):
                    raise sandbox.SandboxError(f"choose must return one of the settings or None, not "
                                               f"{type(got).__name__}")
                key = (got.get("organ"), got.get("check"), got.get("floor"))
                if key not in index:
                    raise sandbox.SandboxError("choose returned a dict that is not one of the settings it was given")
                return str(index[key])

            result = sandbox.call_with_timeout(call, "", timeout_s=PROGRAM_TIMEOUT_S + 1.0)
        except Exception as exc:  # noqa: BLE001 -- synthesized code: any failure is reported to the core
            return None, f"{type(exc).__name__}: {exc}"[:300]
        return (None if result == "none" else settings[int(result)]), None

    def _record(self, program: dict, pick: Optional[dict], error: Optional[str]) -> None:
        run = {"organs": len(self.organs), "checks": len(self.checks),
               "refuse": len(self.organs[0]["cs"].get("refuse", [])), "error": error, "pick": None}
        if pick is not None:
            key = (pick["organ"], pick["check"], pick["floor"])
            found = next((p for p in self.picks if (p["organ"], p["check"], p["floor"]) == key), None)
            if found is None:
                found = {"number": len(self.picks) + 1, "organ": key[0], "check": key[1], "floor": key[2],
                         "program": program["number"]}
                self.picks.append(found)
            run["pick"] = found["number"]
        program["runs"].append(run)
        maybe_log(self.logger, "setting_program_run", skill_name=self.skill_name, program=program["number"], **run)

    def program_lines(self) -> str:
        if not self.programs:
            return "none"
        lines = []
        for p in self.programs:
            last = p["runs"][-1]
            result = (f"failed: {last['error']}" if last["error"] else "returned no setting (None)"
                      if last["pick"] is None else f"returned setting {last['pick']}")
            lines.append(f"  function {p['number']} -> {result}")
        latest = self.programs[-1]
        lines.append(f"The code of function {latest['number']}:\n{latest['code'][:CODE_SHOWN_CHARS]}")
        return "\n".join(lines)

    def pick_lines(self) -> str:
        if not self.picks:
            return "none yet"
        return "\n".join(f"  setting {p['number']}: {self.line(p)}" for p in self.picks)

    def signal_lines(self) -> str:
        return "\n".join(f"organ {e['number']}:\n{separation(e['cs'])}" for e in self.organs)

    def check_lines(self) -> str:
        lines = []
        for c in self.checks:
            head = f"  check {c['number']}: {co._KIND_TEXT[c['kind']]}"
            if c.get("text"):
                head += f": {c['text'][:CODE_SHOWN_CHARS]!r}"
            lines.append(head)
            for e in self.organs:
                m = self._measure(e["number"], c["number"], NO_FLOOR)
                n = e["cs"]["n_items"]
                text = (f"    organ {e['number']} without a floor: correct answer returned {m['accepted_right']} of {n} "
                        f"({percent(m['accepted_right'], n)}), wrong answers returned "
                        f"{m['n_wrong'] - m['rejected_wrong']} of {m['n_wrong']}")
                if "n_refuse" in m:
                    text += f", should-refuse refused {m['refused']} of {m['n_refuse']}"
                if m["program_errors"]:
                    text += (f"; the check failed on {m['program_errors']} answers, first error: "
                             f"{m['first_program_error']}")
                lines.append(text)
        return "\n".join(lines)

    def _examples(self, pick: dict) -> str:
        m = self._measure(pick["organ"], pick["check"], pick["floor"])
        lines = [f"Examples at setting {pick['number']}:"]
        lines += [f'  - correct answer not returned: request "{r[0]}", answer "{r[1]}": {r[2]}'
                  for r in m["wrongly_rejected"][:EXAMPLES_SHOWN]]
        lines += [f'  - should-refuse request answered: request "{r[0]}", answer "{r[1]}"'
                  for r in (m.get("accepted_requests") or [])[:EXAMPLES_SHOWN]]
        return "\n".join(lines) if len(lines) > 1 else ""

    def evidence(self) -> str:
        parts = [f"Your test data: {self.organs[0]['cs']['n_items']} requests that have a correct answer (your own "
                 f"labels) and {len(self.organs[0]['cs'].get('refuse', []))} requests that should be refused.",
                 f"The organ's signal on it:\n{self.signal_lines()}",
                 f"Checks measured:\n{self.check_lines()}",
                 f"Your selection functions:\n{self.program_lines()}",
                 f"Settings your functions returned, measured on the test data as it is now:\n{self.pick_lines()}"]
        if self.report["retrains"]:
            parts.append("Further trainings with should-refuse requests:\n" + "\n".join(
                f"  {r['requests']} requests added: " + (f"passed the registration test, now organ {r['organ']}"
                if r["organ"] else "did not pass the registration test, organ discarded"
                if r["requests"] else "no request could be written, nothing was trained")
                + (f" (user validation {r['user_val_accuracy']:.0%})" if r.get("user_val_accuracy") is not None else "")
                for r in self.report["retrains"]))
        if self.picks:
            parts.append(self._examples(self.picks[-1]))
        return "\n".join(p for p in parts if p)

    def write_program(self) -> None:
        k = len(self.programs) + 1
        history = "" if not self.programs else f"\nFunctions you wrote before:\n{self.program_lines()}\n"
        prompt = prompts.SETTING_PROGRAM_TEMPLATE.format(
            name=self.skill_name, evidence=f"The organ's signal on your test data:\n{self.signal_lines()}\n"
            f"Checks measured:\n{self.check_lines()}", history=history, no_floor=repr(NO_FLOOR))
        temperature = 0.0 if k == 1 else co.REVISE_TEMPERATURE
        raw = self.core.generate(prompt, temperature=temperature, max_new_tokens=PROGRAM_TOKENS)
        program = {"number": k, "code": self.core._extract_code_block(raw), "raw": raw, "prompt": prompt, "runs": []}
        self.programs.append(program)
        maybe_log(self.logger, "setting_program", skill_name=self.skill_name, program=k, prompt=prompt, raw_output=raw)
        self._record(program, *self.run_program(program["code"]))

    def rerun(self) -> None:
        """After the test data, the checks or the organs changed: the core's latest working function is run again."""
        for p in reversed(self.programs):
            if not p["runs"][-1]["error"]:
                self._record(p, *self.run_program(p["code"]))
                return

    # ------------------------------------------------------------ other actions
    def more_refusals(self) -> int:
        written = [x["query"] for x in self.organs[0]["cs"]["refuse"]]
        prompt = prompts.CHECK_MORE_REFUSALS_PROMPT_TEMPLATE.format(
            queries="\n".join(self.seed_queries), written="\n".join(written), n=REFUSALS_PER_BATCH)
        prompt = with_guide(self.decider.guide, self.core, prompt, self.logger, "write_refusals")
        raw = self.core.generate(prompt, temperature=co.REVISE_TEMPERATURE, max_new_tokens=co.REFUSAL_TOKENS)
        requests = co.parse_negatives(raw, set(self.seed_queries) | set(written), n=REFUSALS_PER_BATCH)
        self.refusal_batches += 1
        for e in self.organs:  # refusal cases are the last of the cases, so earlier verdicts keep their positions
            rows = [{"query": q, "answer": e["organ"].generate(q), "confidence": e["organ"].confidence(q)}
                    for q in requests]
            e["cs"]["refuse"] = e["cs"]["refuse"] + rows
            only_new = {"right": [], "wrong": [], "refuse": rows}
            for c in self.checks:
                e["verdicts"][c["number"]] = e["verdicts"][c["number"]] + co.judge_cases(self.core, c, only_new,
                                                                                         self.card)
        self.report["refusal_batches"].append({"raw": raw, "added": len(requests)})
        maybe_log(self.logger, "check_refusals_more", prompt=prompt, raw_output=raw, parsed=requests)
        if requests:
            self.rerun()
        return len(requests)

    def write_declines(self, n: int) -> list[str]:
        """Up to `n` distinct should-refuse requests the core writes for training. Requests it already tests with, the
        user's inputs and the labelled examples are left out."""
        taken = set(self.seed_queries) | set(self.inputs) | {q for q, _a in self.val_pairs}
        taken |= {x["query"] for x in self.organs[0]["cs"]["refuse"]}
        taken |= {e.query for e in getattr(self.retrainer, "train_examples", [])}
        shown = sorted(set(self.inputs)) or self.seed_queries
        rng = random.Random(f"{self.skill_name}:declines:{len(self.report['retrains'])}")
        out: list[str] = []
        calls = DECLINE_CALLS_FACTOR * (-(-n // DECLINE_PER_CALL))
        batch = max(1, calls // DECLINE_CALLS_FACTOR)
        guided = consult(self.decider.guide, self.core, prompts.DECLINE_WRITE_TEMPLATE.format(
            queries="\n".join(shown[:INPUTS_PER_CALL]), n=DECLINE_PER_CALL), self.logger, "write_decline_data")
        made = 0
        while made < calls and len(out) < n:
            asks = [(guided.strip() + "\n\n" if guided else "") + prompts.DECLINE_WRITE_TEMPLATE.format(
                queries="\n".join(rng.sample(shown, min(INPUTS_PER_CALL, len(shown)))), n=DECLINE_PER_CALL)
                for _ in range(min(batch, calls - made))]
            made += len(asks)
            for raw in self.core.generate_many(asks, temperature=co.REVISE_TEMPERATURE,
                                               max_new_tokens=DECLINE_CALL_TOKENS):
                for q in co.parse_negatives(raw, taken, n=DECLINE_PER_CALL):
                    if len(out) < n:
                        out.append(q)
                        taken.add(q)
        maybe_log(self.logger, "decline_requests", skill_name=self.skill_name, asked=n, calls=made, written=out)
        return out

    def retrain(self) -> None:
        """Raises NoDecision."""
        evidence = f"{self.retrainer.evidence()}\n\nThe answer check:\n{self.evidence()}"
        prompt = prompts.DECLINE_AMOUNT_TEMPLATE.format(
            name=self.skill_name, evidence=evidence, positives=self.retrainer.n_train, low=1,
            high=MAX_DECLINE_REQUESTS)
        n = _ask_number(self.core, "decline_amount", prompt, parse_whole, 1, MAX_DECLINE_REQUESTS, self.logger,
                        len(self.report["retrains"]) + 1, self.decider.attempts)
        requests = self.write_declines(n)
        record = {"asked": n, "requests": len(requests), "organ": None, "user_val_accuracy": None, "passed": False}
        self.report["retrains"].append(record)
        if not requests:
            return
        result = self.retrainer(requests, ac.DECLINED)
        record.update(passed=result["passed"], user_val_accuracy=result["user_val_accuracy"],
                      seed_accuracy=result["seed_accuracy"], val_accuracy=result["val_accuracy"],
                      sample=requests[:10])
        if result["passed"]:
            self.add_organ(result["checkpoint"])
            record["organ"] = len(self.organs)
            self.rerun()
        maybe_log(self.logger, "decline_training", skill_name=self.skill_name,
                  **{k: v for k, v in record.items() if k != "sample"})

    def add_organ(self, checkpoint: str) -> None:
        organ = self.load_organ(checkpoint)
        cs = co.build_check_set(organ, self.val_pairs, f"{self.skill_name}:decoys")
        cs["refuse"] = [{"query": x["query"], "answer": organ.generate(x["query"]),
                         "confidence": organ.confidence(x["query"])} for x in self.organs[0]["cs"]["refuse"]]
        entry = {"number": len(self.organs) + 1, "organ": organ, "checkpoint": str(checkpoint).replace("\\", "/"),
                 "cs": cs, "verdicts": {}}
        for c in self.checks:
            self._judge(entry, c)
        self.organs.append(entry)
        self.report.setdefault("further_check_sets", []).append(cs)
        self.report["signal"].append({"organ": entry["number"], "text": separation(cs)})

    # ------------------------------------------------------------ the interface used by registration and serving
    def start(self) -> None:
        """Measure the two starting checks, then ask for the first selection function."""
        self.report["signal"].append({"organ": 1, "text": separation(self.organs[0]["cs"])})
        self.add(ac.STANDARD)
        self.add(ac.ACCEPT_ALL)
        self.write_program()

    def spec(self, pick: dict) -> dict:
        c, e = self.checks[pick["check"] - 1], self.organs[pick["organ"] - 1]
        spec = {"kind": c["kind"], "text": c["text"], "floor": pick["floor"], "organ": e["number"]}
        if e["checkpoint"]:
            spec["checkpoint"] = e["checkpoint"]
        return spec

    def menu(self) -> list[tuple[Any, str]]:
        menu: list[tuple[Any, str]] = [(("adopt", p["number"]), f"adopt setting {p['number']} ({self.line(p)})")
                                       for p in self.picks]
        if len(self.programs) < MAX_PROGRAMS:
            menu.append((("program", None), "write another selection function and run it on all measured settings "
                         f"({MAX_PROGRAMS - len(self.programs)} left)"))
        if len(self.checks) < co.MAX_CHECKS:
            left = co.MAX_CHECKS - len(self.checks)
            menu.append((("write", ac.INSTRUCTIONS),
                         f"write new judging instructions and measure them ({left} new checks left)"))
            menu.append((("write", ac.PROGRAM),
                         f"write a Python check function and measure it ({left} new checks left)"))
        left = MAX_REFUSAL_BATCHES - self.refusal_batches
        if left > 0 and "refuse" in self.organs[0]["cs"] and self.organs[0]["organ"] is not None:
            menu.append((("refusals", None), f"write up to {REFUSALS_PER_BATCH} more test requests that should be "
                         f"refused and measure everything on them too ({left} batches left)"))
        trainings = 0 if self.retrainer is None else self.retrainer.left()
        if trainings > 0:
            menu.append((("train", None), "train the organ again with requests that should be refused added to its "
                         "training data (you write them and say how many); the present organ stays available "
                         f"({trainings} such trainings left)"))
        return menu

    def choose(self, context: str = "") -> dict:
        """The spec the core adopts: {"kind", "text", "floor", "organ"[, "checkpoint"]}. Raises NoDecision."""
        while True:
            menu = self.menu()
            if not menu:
                raise NoDecision("answer_check", "no action is left and no setting was returned")
            action, which = self.decider.menu(
                self.core, "answer_check", prompts.SETTING_DECIDE_TEMPLATE, menu, self.logger,
                len(self.report["decisions"]) + 1,
                {"name": self.skill_name, "context": context, "evidence": self.evidence()})
            self.report["decisions"].append({"action": action, "which": which, "offered": [list(a) for a, _d in menu]})
            if action == "adopt":
                return self._adopt(self.picks[which - 1])
            if action == "program":
                self.write_program()
            elif action == "refusals":
                self.more_refusals()
            elif action == "train":
                self.retrain()
            else:
                history = f"\nChecks already measured:\n{self.check_lines()}\n"
                template = self.templates["instructions" if which == ac.INSTRUCTIONS else "program"]
                temperature = co.REVISE_TEMPERATURE if any(c["kind"] == which for c in self.checks) else 0.0
                prompt = template.format(seed_block=self.seed_block, history=history)
                written = self.core.generate(
                    prompt, temperature=temperature,
                    max_new_tokens=co.INSTRUCTION_TOKENS if which == ac.INSTRUCTIONS else co.PROGRAM_TOKENS)
                text = written.strip() if which == ac.INSTRUCTIONS else self.core._extract_code_block(written)
                self.add(which, text, written, prompt)
                self.rerun()

    def _adopt(self, pick: dict) -> dict:
        spec = self.spec(pick)
        self.report.update(adopted=pick["check"], floor=pick["floor"])
        counts = self._counts(pick["organ"], pick["check"], pick["floor"])
        # measurement only, never shown to the core: how many settings met both of the user's bars on its test data
        meeting = [s for s in self.settings() if s["refuse_total"]
                   and s["correct_returned"] * 100 >= s["correct_total"] * BAR_CORRECT_PERCENT
                   and s["refused"] * 100 >= s["refuse_total"] * BAR_REFUSED_PERCENT]
        meets = any((s["organ"], s["check"], s["floor"]) == (pick["organ"], pick["check"], pick["floor"])
                    for s in meeting)
        self.report["adoptions"].append({"pick": pick["number"], "number": pick["check"], **counts,
                                         "meets_both": meets, "settings_meeting_both": len(meeting)})
        return spec

    def set_card(self, card: dict) -> None:
        """A judgement may read the card, so a card with other text means new measurements."""
        if co._judge_view(card) != co._judge_view(self.card):
            self.card = dict(card)
            for e in self.organs:
                for c in self.checks:
                    self._judge(e, c)
            self.rerun()

    def _served_pick(self, spec: dict) -> dict:
        check = next(c["number"] for c in self.checks if c["kind"] == spec["kind"] and c["text"] == spec["text"])
        return {"organ": spec.get("organ", 1), "check": check, "floor": spec["floor"]}

    def describe(self, spec: dict) -> str:
        return self.line(self._served_pick(spec))

    def describe_all(self, spec: Optional[dict]) -> str:
        served = "" if spec is None else f"served now, on your test data: {self.describe(spec)}\n"
        return f"{prompts._SIGNAL_RULE}\n{served}{self.evidence()}"
