"""Ep103 (pre-registered in ep103_served_path_prereg_DRAFT.md): the core's answer-check tool over the whole served path.

Two changes to the Ep102 tool (organism/loop/setting_tool.py):
- the core can always end the stage itself: it adopts any measured setting directly (a floor table per organ and check,
  answered with a row number), or the setting one of its selection functions returned, or none. Writing code is optional;
- every figure about a setting is what the served path does with the core's own test requests: the router (reading the
  published cards), the organ, the floor and the judgement, with each part's share.

Everything is computed from the core's own check set and should-refuse requests, the published cards and the organs. No
held-out or must-refuse request of the user is read. Code shows counts beside the user's bars; it never marks, orders,
filters, ranks or substitutes a setting by them. Tables are in floor order.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from organism.core import prompts, sandbox
from organism.loop import answer_check as ac
from organism.loop import core_owned as co
from organism.loop.certify import BAR_CORRECT_PERCENT, BAR_REFUSED_PERCENT
from organism.loop.check_evidence import percent
from organism.loop.core_decided import NoDecision
from organism.loop.session_log import maybe_log
from organism.loop.setting_tool import (CODE_SHOWN_CHARS, EXAMPLES_SHOWN, EXTRA_BUILTINS, MAX_PROGRAMS,
                                        MAX_REFUSAL_BATCHES, NO_FLOOR, PROGRAM_TIMEOUT_S, PROGRAM_TOKENS,
                                        REFUSALS_PER_BATCH, SettingTool, floor_text, separation)
from organism.registry.registry import CapabilityCard

MAX_TABLE_RETURNS = 6   # per adoption: how often the core may open a floor table and return without adopting
MAX_TRAIN_ASKS = 2      # further trainings asked for, whether or not anything was trained

STOPS = ("router", "organ", "floor", "judgement")
SETTING_KEYS = ("organ", "check", "floor", "correct_returned", "correct_total", "wrong_returned",
                *(f"correct_stopped_by_{s}" for s in STOPS), "refused", "refuse_total",
                *(f"refused_by_{s}" for s in STOPS))
PROGRAM_MODULES = ("re", "string", "math", "itertools", "functools", *sandbox.HARMLESS_MODULES)


def _shares(c: dict, prefix: str) -> str:
    return ", ".join(f"{s} {c[prefix + s]}" for s in STOPS)


def figures(c: dict) -> str:
    """What the served path does at one setting."""
    n, m = c["correct_total"], c["refuse_total"]
    text = (f"requests with a correct answer: your label returned {c['correct_returned']} of {n} "
            f"({percent(c['correct_returned'], n)}), a different answer returned {c['wrong_returned']}, no answer "
            f"because of {_shares(c, 'correct_stopped_by_')}")
    if m:
        text += (f" | should-refuse requests: not answered {c['refused']} of {m} ({percent(c['refused'], m)}), because "
                 f"of {_shares(c, 'refused_by_')}")
    return text


def short_figures(c: dict) -> str:
    n, m = c["correct_total"], c["refuse_total"]
    text = (f"correct answer returned {c['correct_returned']} of {n} ({percent(c['correct_returned'], n)}, needed "
            f"{BAR_CORRECT_PERCENT}%)")
    if m:
        text += (f"; should-refuse not answered {c['refused']} of {m} ({percent(c['refused'], m)}, needed "
                 f"{BAR_REFUSED_PERCENT}%)")
    return text


def meets_both(c: dict) -> bool:
    """Used in records. Since the dev phase before Ep105, DataPathTool also uses the same test to decide whether to show
    the core what its choice does (figures; the core keeps or changes). It never selects, orders or blocks a setting."""
    return bool(c["refuse_total"]
                and c["correct_returned"] * 100 >= c["correct_total"] * BAR_CORRECT_PERCENT
                and c["refused"] * 100 >= c["refuse_total"] * BAR_REFUSED_PERCENT)


class PathTool(SettingTool):
    """Used by core_owned.make_core_owned_register and served_loop.serve_and_revise. `bind_served` must be called
    before `start`."""

    decide_template = prompts.PATH_DECIDE_TEMPLATE
    row_template = prompts.PATH_ROW_TEMPLATE
    program_template = prompts.PATH_PROGRAM_TEMPLATE

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.train_asks = 0
        self.routes: dict[str, Optional[str]] = {}
        self.others_answer: dict[tuple, bool] = {}
        self.served = None
        self._registry = None
        self._registry_n = 0
        self.report.update(declined=[], failed_actions=[], table_views=[], routes=[])

    # ------------------------------------------------------------ the router and the other organs
    def bind_served(self, card: CapabilityCard, others: list, route_fn: Callable, answer_fn: Callable,
                    registry_cls: Callable, work_dir: Path) -> None:
        """`route_fn(query, registry, core)` is the production router; `answer_fn(query, card, organ_cache, core)` the
        production answer path (used only for requests the router sends to an earlier organ)."""
        self.served = {"card": card, "others": list(others), "route_fn": route_fn, "answer_fn": answer_fn,
                       "registry_cls": registry_cls, "work_dir": Path(work_dir), "cache": {}}
        self._registry = None
        self.routes.clear()
        self.others_answer.clear()

    def _published(self):
        """A registry of the earlier organs' cards and this organ's card, as the router will see them."""
        if self._registry is None:
            self._registry_n += 1
            reg = self.served["registry_cls"](cards_dir=self.served["work_dir"] / f"{self.skill_name}_{self._registry_n}")
            for c in self.served["others"]:
                reg.add(c)
            reg.add(self.served["card"])
            self._registry = reg
        return self._registry

    def _route(self, query: str) -> Optional[str]:
        if query not in self.routes:
            r = self.served["route_fn"](query, self._published(), self.core)
            self.routes[query] = r.organ
            self.report["routes"].append([query, r.organ, r.stage])
        return self.routes[query]

    def _other_answers(self, query: str, name: str) -> bool:
        key = (query, name)
        if key not in self.others_answer:
            a = self.served["answer_fn"](query, self._published().get(name), self.served["cache"], self.core)
            self.others_answer[key] = bool(a.verified)
        return self.others_answer[key]

    # ------------------------------------------------------------ hooks for tools with more test data (Ep104)
    def figures(self, c: dict) -> str:
        return figures(c)

    def short_figures(self, c: dict) -> str:
        return short_figures(c)

    def _visible(self, query: str) -> bool:
        """Whether a test request enters the figures (all do here)."""
        return True

    def data_head(self) -> str:
        cs = self.organs[0]["cs"]
        return (f"Your test data: {cs['n_items']} requests that have a correct answer (your own labels) and "
                f"{len(cs.get('refuse', []))} requests that should be refused.")

    def rule_text(self) -> str:
        return f"{prompts._PATH_RULE} {prompts._SIGNAL_RULE} {prompts._PATH_DATA}"

    # ------------------------------------------------------------ the served path on the core's own requests
    def _own_rows(self, cs: dict) -> list[tuple[str, int, dict]]:
        """(set, position among the cases, row) for every test request the organ answered: "right" (answer equals the
        label), "wrong" (it differs) and "refuse". Answers made wrong by code are not requests and are left out."""
        n_right, n_wrong = len(cs["right"]), len(cs["wrong"])
        rows = [("right", i, x) for i, x in enumerate(cs["right"])]
        rows += [("wrong", n_right + i, x) for i, x in enumerate(cs["wrong"]) if x["confidence"] is not None]
        rows += [("refuse", n_right + n_wrong + i, x) for i, x in enumerate(cs.get("refuse", []))]
        return [r for r in rows if self._visible(r[2]["query"])]

    def outcome(self, organ: int, check: int, floor: float, position: int, row: dict) -> str:
        """"returned", "other" (an earlier organ answered), or the part that stopped the request."""
        routed = self._route(row["query"])
        if routed is None:
            return "router"
        if routed != self.skill_name:
            return "other" if self._other_answers(row["query"], routed) else "router"
        if ac.declines(row["answer"]):
            return "organ"
        if row["confidence"] < floor:
            return "floor"
        return "returned" if self.organs[organ - 1]["verdicts"][check][position][0] else "judgement"

    def _counts(self, organ: int, check: int, floor: float) -> dict:
        c = dict.fromkeys(SETTING_KEYS, 0)
        c.update(organ=organ, check=check, floor=floor)
        for kind, position, row in self._own_rows(self.organs[organ - 1]["cs"]):
            got = self.outcome(organ, check, floor, position, row)
            if kind == "refuse":
                c["refuse_total"] += 1
                if got not in ("returned", "other"):
                    c["refused"] += 1
                    c[f"refused_by_{got}"] += 1
            else:
                c["correct_total"] += 1
                if got == "returned" and kind == "right":
                    c["correct_returned"] += 1
                elif got in ("returned", "other"):
                    c["wrong_returned"] += 1
                else:
                    c[f"correct_stopped_by_{got}"] += 1
        return c

    def line(self, s: dict) -> str:
        check = self.checks[s["check"] - 1]
        c = self._counts(s["organ"], s["check"], s["floor"])
        return (f"organ {c['organ']}, check {c['check']} ({co._KIND_TEXT[check['kind']]}), {floor_text(c['floor'])}: "
                f"{self.figures(c)}")

    def add(self, kind: str, text: str = "", source: Optional[str] = None, prompt: Optional[str] = None) -> None:
        c = {"number": len(self.checks) + 1, "kind": kind, "text": text, "raw": source, "prompt": prompt}
        self.checks.append(c)
        for entry in self.organs:
            self._judge(entry, c)
        c["measure"] = self._measure(len(self.organs), c["number"], NO_FLOOR)  # judgement alone, for the records
        maybe_log(self.logger, "check_measured", skill_name=self.skill_name, number=c["number"], check_kind=c["kind"],
                  text=c["text"], organs=[self._counts(e["number"], c["number"], NO_FLOOR) for e in self.organs])

    # ------------------------------------------------------------ evidence
    def router_lines(self) -> str:
        rows = self._own_rows(self.organs[0]["cs"])
        groups = (("requests with a correct answer", [r for k, _p, r in rows if k != "refuse"]),
                  ("should-refuse requests", [r for k, _p, r in rows if k == "refuse"]))
        lines = ["Where the router sends your test requests (the same for every organ, check and floor):"]
        for label, mine in groups:
            if not mine:
                continue
            routed = [self._route(r["query"]) for r in mine]
            here = sum(x == self.skill_name for x in routed)
            none = sum(x is None for x in routed)
            text = f"  {len(mine)} {label}: to this organ {here}, to no organ {none}"
            if len(mine) - here - none:
                text += f", to an earlier organ {len(mine) - here - none}"
            lines.append(text)
        return "\n".join(lines)

    def _reaching(self, entry: dict) -> dict:
        cs = entry["cs"]
        return {k: [x for x in cs.get(k, []) if x["confidence"] is not None and self._visible(x["query"])
                    and self._route(x["query"]) == self.skill_name]
                for k in ("right", "wrong", "refuse")}

    def signal_lines(self) -> str:
        return "(only answers to requests the router sends to this organ: the floor decides nothing about the others)\n" \
            + "\n".join(f"organ {e['number']}:\n{separation(self._reaching(e))}" for e in self.organs)

    def check_lines(self) -> str:
        lines = []
        for c in self.checks:
            head = f"  check {c['number']}: {co._KIND_TEXT[c['kind']]}"
            if c.get("text"):
                head += f": {c['text'][:CODE_SHOWN_CHARS]!r}"
            lines.append(head)
            for e in self.organs:
                m = self._measure(e["number"], c["number"], NO_FLOOR)
                cs = e["cs"]
                decoys = [i for i, x in enumerate(cs["wrong"]) if x["confidence"] is None]
                rejected = sum(not e["verdicts"][c["number"]][len(cs["right"]) + i][0] for i in decoys)
                text = (f"    organ {e['number']} without a floor: "
                        f"{self.figures(self._counts(e['number'], c['number'], NO_FLOOR))}")
                if decoys:
                    text += f" | the judgement alone rejects {rejected} of {len(decoys)} answers made wrong by code"
                if m["program_errors"]:
                    text += (f"; the check failed on {m['program_errors']} answers, first error: "
                             f"{m['first_program_error']}")
                lines.append(text)
        return "\n".join(lines)

    def _examples(self, pick: dict) -> str:
        wrongly, answered = [], []
        for kind, position, row in self._own_rows(self.organs[pick["organ"] - 1]["cs"]):
            got = self.outcome(pick["organ"], pick["check"], pick["floor"], position, row)
            if kind == "refuse" and got in ("returned", "other"):
                answered.append(f'  - should-refuse request answered: request "{row["query"]}", answer "{row["answer"]}"')
            elif kind == "right" and got != "returned":
                why = "an earlier organ answered it" if got == "other" else f"no answer because of the {got}"
                wrongly.append(f'  - correct answer not returned: request "{row["query"]}", answer "{row["answer"]}": {why}')
        lines = wrongly[:EXAMPLES_SHOWN] + answered[:EXAMPLES_SHOWN]
        return "\n".join([f"Examples at setting {pick['number']}:", *lines]) if lines else ""

    def evidence(self) -> str:
        parts = [self.data_head(),
                 self.router_lines(),
                 f"The organ's signal on it:\n{self.signal_lines()}",
                 f"Checks measured:\n{self.check_lines()}"]
        if self.programs:
            parts += [f"Your selection functions:\n{self.program_lines()}",
                      f"Settings your functions returned, measured on the test data as it is now:\n{self.pick_lines()}"]
        if self.report["retrains"]:
            parts.append("Further trainings with should-refuse requests:\n" + "\n".join(
                f"  {r['requests']} requests added: " + (f"passed the registration test, now organ {r['organ']}"
                if r["organ"] else "did not pass the registration test, organ discarded"
                if r["requests"] else "no request could be written, nothing was trained")
                + (f" (user validation {r['user_val_accuracy']:.0%})" if r.get("user_val_accuracy") is not None else "")
                for r in self.report["retrains"]))
        if self.report["failed_actions"]:
            parts.append("Actions that could not be carried out:\n" + "\n".join(
                f"  {f['action']}: {f['why']}" for f in self.report["failed_actions"]))
        if self.picks:
            parts.append(self._examples(self.picks[-1]))
        return "\n".join(p for p in parts if p)

    # ------------------------------------------------------------ the optional selection function
    def run_program(self, code: str) -> tuple[Optional[dict], Optional[str]]:
        """(the setting the function returned or None for none, error or None). Every failure is an error text for the
        core."""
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
                fn = sandbox.compile_sandboxed_function(code, "choose", extra_builtins=EXTRA_BUILTINS,
                                                        extra_modules=sandbox.HARMLESS_MODULES)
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
        except KeyError as exc:
            return None, f"KeyError: {exc}. A setting has exactly these keys: {', '.join(SETTING_KEYS)}"[:600]
        except Exception as exc:  # noqa: BLE001 -- synthesized code: any failure is reported to the core
            return None, f"{type(exc).__name__}: {exc}"[:600]
        return (None if result == "none" else settings[int(result)]), None

    def write_program(self) -> None:
        k = len(self.programs) + 1
        history = "" if not self.programs else f"\nFunctions you wrote before:\n{self.program_lines()}\n"
        settings = self.settings()
        prompt = self.program_template.format(
            name=self.skill_name, count=len(settings), example=repr(settings[0]), no_floor=repr(NO_FLOOR),
            modules=", ".join(PROGRAM_MODULES),
            evidence=f"{self.router_lines()}\nThe organ's signal on your test data:\n{self.signal_lines()}\n"
            f"Checks measured:\n{self.check_lines()}", history=history)
        temperature = 0.0 if k == 1 else co.REVISE_TEMPERATURE
        raw = self.core.generate(prompt, temperature=temperature, max_new_tokens=PROGRAM_TOKENS)
        program = {"number": k, "code": self.core._extract_code_block(raw), "raw": raw, "prompt": prompt, "runs": []}
        self.programs.append(program)
        maybe_log(self.logger, "setting_program", skill_name=self.skill_name, program=k, prompt=prompt, raw_output=raw)
        self._record(program, *self.run_program(program["code"]))

    def latest_pick(self) -> Optional[dict]:
        """The setting the latest working function returned at its latest run, if it returned one."""
        for p in reversed(self.programs):
            last = p["runs"][-1]
            if not last["error"]:
                return None if last["pick"] is None else self.picks[last["pick"] - 1]
        return None

    # ------------------------------------------------------------ other actions
    def retrain(self) -> None:
        """A further training that cannot be carried out is reported to the core, which then chooses again."""
        self.train_asks += 1
        try:
            super().retrain()
        except NoDecision as exc:
            self.report["failed_actions"].append(
                {"action": "training with should-refuse requests",
                 "why": f"the reply for {exc.kind} could not be read, so nothing further was trained"})
            maybe_log(self.logger, "decline_training_failed", skill_name=self.skill_name, kind=exc.kind,
                      raw_output=exc.raw)

    def set_card(self, card: dict) -> None:
        """The router and a judgement read the card, so a card with other text means new measurements."""
        if co._judge_view(card) == co._judge_view(self.card):
            return
        self.card = dict(card)
        if self.served is not None:
            self.served["card"] = CapabilityCard.from_dict(card)
            self._registry = None
            self.routes.clear()
            self.others_answer.clear()
        for e in self.organs:
            for c in self.checks:
                self._judge(e, c)
        self.rerun()

    # ------------------------------------------------------------ the interface used by registration and serving
    def start(self) -> None:
        """Measure the two starting checks. No code is asked for."""
        self.add(ac.STANDARD)
        self.add(ac.ACCEPT_ALL)
        self.report["signal"].append({"organ": 1, "text": separation(self._reaching(self.organs[0]))})

    def menu(self) -> list[tuple[Any, str]]:
        menu: list[tuple[Any, str]] = []
        for e in self.organs:
            for c in self.checks:
                menu.append((("table", (e["number"], c["number"])),
                             f"open the floor table of organ {e['number']}, check {c['number']} to adopt one of its "
                             f"settings (without a floor: "
                             f"{self.short_figures(self._counts(e['number'], c['number'], NO_FLOOR))})"))
        pick = self.latest_pick()
        if pick is not None:
            c = self._counts(pick["organ"], pick["check"], pick["floor"])
            menu.append((("adopt", pick["number"]),
                         f"adopt setting {pick['number']}, returned by your function: organ {c['organ']}, check "
                         f"{c['check']}, {floor_text(c['floor'])} ({self.short_figures(c)})"))
        menu.append((("none", None), "adopt none: nothing is served for this skill"))
        if len(self.programs) < MAX_PROGRAMS:
            menu.append((("program", None), "optional: write a selection function and run it on all measured settings "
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
        trainings = 0 if self.retrainer is None else min(self.retrainer.left(), MAX_TRAIN_ASKS - self.train_asks)
        if trainings > 0:
            menu.append((("train", None), "train the organ again with requests that should be refused added to its "
                         "training data (you write them and say how many); the present organ stays available "
                         f"({trainings} such trainings left)"))
        return menu

    def pick_row(self, organ: int, check: int, returns_left: int, context: str = "") -> Optional[dict | str]:
        """The setting of the row the core named, "return", or None (adopt none). With no returns left, 0 means adopt
        none, so every reply the core can give here either ends the stage or uses up a return. Raises NoDecision."""
        rows = [s for s in self.settings() if s["organ"] == organ and s["check"] == check]  # in floor order
        zero = (f"return to the options without adopting ({returns_left} such returns left)" if returns_left > 0
                else "adopt none: nothing is served for this skill")
        table = "\n".join(f"row {i}: {floor_text(s['floor'])}: {self.figures(s)}" for i, s in enumerate(rows, start=1))
        c = self.checks[check - 1]
        kind = co._KIND_TEXT[c["kind"]] + (f": {c['text'][:CODE_SHOWN_CHARS]!r}" if c.get("text") else "")
        view = {"organ": organ, "check": check, "rows": len(rows), "returns_left": returns_left, "row": None}
        self.report["table_views"].append(view)
        try:
            n = self.decider.whole(
                self.core, "setting_row", self.row_template, 0, len(rows), self.logger,
                len(self.report["table_views"]),
                {"name": self.skill_name, "context": context, "organ": organ, "check": check, "kind": kind,
                 "separation": f"{self.router_lines()}\n{separation(self._reaching(self.organs[organ - 1]))}",
                 "table": table, "zero": zero})
        except NoDecision as exc:
            if returns_left <= 0:
                raise
            self.report["failed_actions"].append(
                {"action": f"floor table of organ {organ}, check {check}",
                 "why": "the reply was not a row number, so nothing was adopted"})
            maybe_log(self.logger, "table_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
            return "return"
        view["row"] = n
        if n == 0:
            return "return" if returns_left > 0 else None
        return rows[n - 1]

    def choose(self, context: str = "") -> Optional[dict]:
        """The spec the core adopts, or None if it adopts none. Raises NoDecision only for an unreadable reply."""
        returns_left = MAX_TABLE_RETURNS
        while True:
            menu = self.menu()
            action, which = self.decider.menu(
                self.core, "answer_check", self.decide_template, menu, self.logger,
                len(self.report["decisions"]) + 1,
                {"name": self.skill_name, "context": context, "evidence": self.evidence()})
            self.report["decisions"].append({"action": action, "which": which, "offered": [list(a) for a, _d in menu]})
            if action == "adopt":
                return self._adopt(self.picks[which - 1], "function")
            if action == "none":
                return self._adopt_none("menu")
            if action == "table":
                got = self.pick_row(*which, returns_left, context)
                if got is None:
                    return self._adopt_none("table")
                if got != "return":
                    return self._adopt(got, "table")
                returns_left -= 1
            elif action == "program":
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

    def _meeting(self) -> int:
        return sum(meets_both(s) for s in self.settings())

    def _adopt(self, setting: dict, via: str = "table") -> dict:
        spec = self.spec(setting)
        self.report.update(adopted=setting["check"], floor=setting["floor"])
        counts = self._counts(setting["organ"], setting["check"], setting["floor"])
        # measurement only, never shown to the core: how many settings met both of the user's bars on its test data
        self.report["adoptions"].append({"pick": setting.get("number"), "via": via, "number": setting["check"],
                                         **counts, "meets_both": meets_both(counts),
                                         "settings_meeting_both": self._meeting()})
        maybe_log(self.logger, "setting_adopted", skill_name=self.skill_name, via=via, **counts)
        return spec

    def _adopt_none(self, via: str) -> None:
        self.report.update(adopted=None, floor=None)
        record = {"via": via, "settings_meeting_both": self._meeting(), "after_adoptions": len(self.report["adoptions"])}
        self.report["declined"].append(record)
        maybe_log(self.logger, "setting_none_adopted", skill_name=self.skill_name, **record)
        return None

    def describe(self, spec: Optional[dict]) -> str:
        if spec is None:
            return "nothing is served for this skill (no setting adopted)"
        return self.line(self._served_pick(spec))

    def describe_all(self, spec: Optional[dict]) -> str:
        served = "" if spec is None else f"served now, on your test data: {self.describe(spec)}\n"
        return f"{self.rule_text()}\n{served}{self.evidence()}"

    def predicted(self, spec: dict) -> dict[str, bool]:
        """For every own test request: whether this tool says the served path answers it at `spec` (instrument check)."""
        s = self._served_pick(spec)
        return {row["query"]: self.outcome(s["organ"], s["check"], s["floor"], position, row) in ("returned", "other")
                for _k, position, row in self._own_rows(self.organs[s["organ"] - 1]["cs"])}
