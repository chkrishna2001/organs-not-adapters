"""Ep104 (pre-registered in ep104_own_test_data_prereg_DRAFT.md): the core's own test data.

The Ep103 check tool (organism/loop/path_tool.py) gives the core served-path figures on a test set the harness built:
40 requests with a correct answer, 10 should-refuse requests. This tool lets the core decide how much test data it wants
and where it comes from, and keep part of it out of its choice:

- more requests that have a correct answer, from the requests it labelled itself and the organ never trained on;
- the user's correct answers to further inputs the user has not been asked about (a budget of user answers);
- more should-refuse requests, written by the core;
- part of the test data set aside: left out of every figure and every floor until the core looks at it (a number of
  looks, each of which is recorded);
- every share is shown with a 95% interval (counts and intervals, never advice).

The tool gives abilities and plain figures. It never marks, orders, filters or ranks a setting, and it never reads a
held-out or must-refuse request of the user. Floor tables of more than TABLE_ROWS settings are shown in two steps (evenly
spaced rows, then every setting around the row the core names), so that the table stays readable whatever the amount of
data; the core can still adopt any setting.
"""
from __future__ import annotations

import math
import random
import re
from contextlib import contextmanager
from typing import Any, Callable, Optional

from organism.core import prompts
from organism.loop import answer_check as ac
from organism.loop.guide import consult
from organism.loop import core_lifecycle as cl
from organism.loop import core_owned as co
from organism.loop import knowledge
from organism.loop.certify import BAR_CORRECT_PERCENT, BAR_REFUSED_PERCENT
from organism.loop.core_decided import NoDecision
from organism.loop.decide import REASON_REQUEST, REASON_TOKENS, rotate
from organism.loop.reask import ask_until
from organism.loop.path_tool import MAX_TABLE_RETURNS, STOPS, PathTool, meets_both
from organism.loop.session_log import maybe_log
from organism.loop.setting_tool import NO_FLOOR, REFUSALS_PER_BATCH, floor_text, separation

MAX_CORRECT_TESTS = 200   # test requests with a correct answer in all
MAX_REFUSE_TESTS = 200    # should-refuse test requests in all
USER_ANSWER_BUDGET = 40   # correct answers the user gives for test requests, per task
MAX_DATA_ACTIONS = 10     # actions per visit to the test data stage
MAX_DATA_STAGES = 3       # visits to the test data stage (the first starts the check stage)
KEEP_WORKING = 10         # requests of each kind that always stay in the working data
MAX_LOOKS = 2             # times the core may look at the set-aside requests
TABLE_ROWS = 40           # rows of a floor table before it is shown in two steps
REFUSE_ROUNDS = 3
SHOWN_REFUSE = 20
# Dev phase before Ep105
MAX_CONSEQUENCES = 3      # times per task the core is shown what a choice that misses a bar does, before it is adopted
REVIEW_BATCH = 20         # should-refuse test requests per review question
REVIEW_TOKENS = 100
# Dev test 2026-12-07 (refuse_check_dev.md): the core asks the user about should-refuse test requests it names
REFUSE_QUESTIONS = 40     # requests the user answers about, per skill
CONFIRM_TOKENS = 200
ASK_TOKENS = 1_000        # the reply copies up to REFUSE_QUESTIONS requests, one per line
_WHERE = re.compile(r"\s*\((?:reaches the organ|stopped by the router|sent to another organ)\)\s*$")
_LEAD = re.compile(r"^\s*(?:\d+\s*[.):]|[-*•])\s*")


def parse_numbers(raw: str, high: int) -> Optional[list[int]]:
    """The numbers 1..high of a reply "NONE" or "3, 7, 12"; None if the reply is neither."""
    text = raw.strip().strip("`*\"'").rstrip(".").strip()
    if text.upper() == "NONE":
        return []
    if not re.fullmatch(r"\d+(?:\s*(?:,|、|，|and|\s)\s*\d+)*", text):
        return None
    got = [int(x) for x in re.findall(r"\d+", text)]
    return sorted(set(got)) if all(1 <= n <= high for n in got) else None


def needed(total: int, percent: int) -> int:
    return -(-total * percent // 100)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a share, in percent."""
    if n <= 0:
        return 0.0, 100.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (centre - half)), min(100.0, 100 * (centre + half))


def share(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k} of {n} ({0 if not n else round(100 * k / n)}%, 95% interval {lo:.0f}% to {hi:.0f}%)"


def stops_text(c: dict, prefix: str) -> str:
    return ", ".join(f"{s} {c[prefix + s]}" for s in STOPS)


class DataPathTool(PathTool):
    decide_template = prompts.PATH104_DECIDE_TEMPLATE
    row_template = prompts.PATH104_ROW_TEMPLATE
    program_template = prompts.PATH104_PROGRAM_TEMPLATE
    find_tool = False  # dev phase before Ep105: one more check-menu option, off unless its pre-written rule passes

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.vcache: dict[tuple, tuple] = {}
        self.val_all: list[tuple[str, str]] = []
        self.n_val_used = 0
        self.user_checked: list[tuple[str, str]] = []
        self.user_left = USER_ANSWER_BUDGET
        self.spare: list[str] = []
        self.ask_user_fn: Optional[Callable] = None
        self.refuse_queries: list[str] = [x["query"] for x in self.organs[0]["cs"].get("refuse", [])]
        self.reserved: dict[str, set] = {"correct": set(), "refuse": set()}
        self.view = "work"
        self.looks: list[dict] = []
        self.data_started = False
        self.data_stages = 0
        self.data_bound = False
        self.show_consequences = True
        self.in_data_stage = False
        self.consequences: list[dict] = []
        self.ask_refuse_fn: Optional[Callable] = None  # off unless bound (dev test 2026-12-07)
        self.refuse_left = REFUSE_QUESTIONS
        self.refuse_answers: dict[str, bool] = {}  # request -> the user says it should be refused
        self.confirms: list[dict] = []
        self.report.update(data_actions=[], data_failed=[], looks=self.looks, data_state=[],
                           consequences=self.consequences, reviews=[],
                           finds=[], find_offers=[], confirms=self.confirms)

    # ------------------------------------------------------------ set up
    def bind_data(self, val_pairs: list, ask_user_fn: Optional[Callable], spare_inputs: list,
                  ask_refuse_fn: Optional[Callable] = None) -> None:
        """`val_pairs`: every request the core labelled itself that the organ never trained on; the check set starts with
        the first `n_items` of them. `ask_user_fn(queries) -> answers` is the user, called only with inputs the core asked
        about. `spare_inputs`: user inputs never used for training or labelling. `ask_refuse_fn(queries) -> [bool]` (dev
        test 2026-12-07) is the user saying, for should-refuse requests the core named, whether each should be refused
        (True) or has a correct answer (False); without it the `confirm` action is not offered."""
        self.data_bound = True
        self.val_all = list(val_pairs)
        self.n_val_used = self.organs[0]["cs"]["n_items"]
        self.ask_user_fn = ask_user_fn
        self.ask_refuse_fn = ask_refuse_fn
        taken = {q for q, _a in self.val_all} | set(self.seed_queries) | set(self.refuse_queries) | set(self.inputs)
        self.spare = [q for q in dict.fromkeys(spare_inputs) if q not in taken]
        self._state("start")

    def pairs(self) -> list[tuple[str, str]]:
        if not self.data_bound:  # no user, no spare inputs: the check set as it was built
            self.bind_data(self.val_pairs, None, [])
        out, seen = [], set()
        for q, a in self.val_all[:self.n_val_used] + self.user_checked:
            if q not in seen:
                seen.add(q)
                out.append((q, a))
        return out

    # ------------------------------------------------------------ what a figure covers
    @contextmanager
    def _viewing(self, view: str):
        old, self.view = self.view, view
        try:
            yield
        finally:
            self.view = old

    def _visible(self, query: str) -> bool:
        if self.view == "all":
            return True
        aside = query in self.reserved["correct"] or query in self.reserved["refuse"]
        return not aside if self.view == "work" else aside

    def _state(self, event: str) -> dict:
        pairs = self.pairs()
        users = {q for q, _a in self.user_checked}
        rec = {"event": event, "correct": len(pairs), "user_answers": sum(q in users for q, _a in pairs),
               "refuse": len(self.refuse_queries), "aside_correct": len(self.reserved["correct"]),
               "aside_refuse": len(self.reserved["refuse"]), "looks": len(self.looks),
               "user_left": None if self.user_left == float("inf") else self.user_left, "val_available": max(0, len(self.val_all) - self.n_val_used),
               "spare": len(self.spare)}
        if self.ask_refuse_fn is not None:
            rec.update(refuse_left=self.refuse_left, user_confirmed=sum(self.refuse_answers.values()),
                       user_valid=sum(not v for v in self.refuse_answers.values()),
                       user_valid_kept=sum(not v for q, v in self.refuse_answers.items() if q in self.refuse_queries))
        self.report["data_state"].append(rec)
        return rec

    def _working(self) -> tuple[int, int]:
        """(working requests with a correct answer, working should-refuse requests)."""
        return (sum(q not in self.reserved["correct"] for q, _a in self.pairs()),
                sum(q not in self.reserved["refuse"] for q in self.refuse_queries))

    # ------------------------------------------------------------ the test data as the core's organs answer it
    def _gen(self, entry: dict, query: str) -> tuple:
        g = entry.setdefault("gen", {})
        if query not in g:
            g[query] = (entry["organ"].generate(query), entry["organ"].confidence(query))
        return g[query]

    def _build(self, entry: dict) -> None:
        pairs = self.pairs()
        right, wrong = [], []
        for q, label in pairs:
            a, conf = self._gen(entry, q)
            (right if a == label else wrong).append({"query": q, "answer": a, "confidence": conf})
        wrong += [{"query": q, "answer": a, "confidence": None} for q, a in co.make_decoys(pairs, f"{self.skill_name}:decoys")]
        refuse = [{"query": q, "answer": self._gen(entry, q)[0], "confidence": self._gen(entry, q)[1]}
                  for q in self.refuse_queries]
        entry["cs"].clear()
        entry["cs"].update(n_items=len(pairs), right=right, wrong=wrong, refuse=refuse)

    def _judge(self, entry: dict, check: dict) -> None:
        out = []
        for x in co._cases(entry["cs"]):
            key = (check["number"], x["query"], x["answer"])
            if key not in self.vcache:
                if check["kind"] == ac.PROGRAM:
                    self.vcache[key] = ac.program_verdict(check["text"], x["query"], x["answer"])
                else:
                    self.vcache[key] = (ac.run_check(self.core, check, x["query"], x["answer"], self.card), None)
            out.append(self.vcache[key])
        entry["verdicts"][check["number"]] = out

    def refresh(self) -> None:
        """After the test data changed: every organ's answers and every check's verdicts for the requests that are new."""
        for e in self.organs:
            if e["organ"] is not None:
                self._build(e)
        for e in self.organs:
            for c in self.checks:
                self._judge(e, c)
        for c in self.checks:
            c["measure"] = self._measure(len(self.organs), c["number"], NO_FLOOR)
        self.rerun()

    def set_card(self, card: dict) -> None:
        if co._judge_view(card) != co._judge_view(self.card):
            self.vcache.clear()
        super().set_card(card)

    def settings(self) -> list[dict]:
        out = []
        for entry in self.organs:
            values = sorted({x["confidence"] for x in co._cases(entry["cs"])
                             if x["confidence"] is not None and self._visible(x["query"])})
            floors = [NO_FLOOR, *values] + ([values[-1] + 1.0] if values else [])
            out += [self._counts(entry["number"], c["number"], f) for c in self.checks for f in floors]
        return out

    def add_organ(self, checkpoint: str) -> None:
        organ = self.load_organ(checkpoint)
        entry = {"number": len(self.organs) + 1, "organ": organ, "checkpoint": str(checkpoint).replace("\\", "/"),
                 "cs": {}, "verdicts": {}}
        self._build(entry)
        for c in self.checks:
            self._judge(entry, c)
        self.organs.append(entry)
        self.report.setdefault("further_check_sets", []).append(entry["cs"])
        self.report["signal"].append({"organ": entry["number"], "text": separation(entry["cs"])})

    # ------------------------------------------------------------ figures with intervals
    def figures(self, c: dict) -> str:
        n, m = c["correct_total"], c["refuse_total"]
        text = (f"requests with a correct answer: the correct answer returned {share(c['correct_returned'], n)}, a "
                f"different answer returned {c['wrong_returned']}, no answer because of "
                f"{stops_text(c, 'correct_stopped_by_')}")
        if m:
            text += (f" | should-refuse requests: not answered {share(c['refused'], m)}, because of "
                     f"{stops_text(c, 'refused_by_')}")
        return text

    def short_figures(self, c: dict) -> str:
        n, m = c["correct_total"], c["refuse_total"]
        text = f"correct answer returned {share(c['correct_returned'], n)}, needed {BAR_CORRECT_PERCENT}%"
        if m:
            text += f"; should-refuse not answered {share(c['refused'], m)}, needed {BAR_REFUSED_PERCENT}%"
        return text

    def rule_text(self) -> str:
        return prompts._D104_ALL

    def _precision(self) -> str:
        nc, nr = self._working()
        lo, hi = wilson(round(0.8 * nc), nc)
        lo2, hi2 = wilson(round(0.9 * nr), nr)
        return (f"How precise a figure is: a share measured at 80% on {nc} requests has a 95% interval of {lo:.0f}% to "
                f"{hi:.0f}%; a share measured at 90% on {nr} requests has {lo2:.0f}% to {hi2:.0f}%.")

    def data_head(self) -> str:
        nc, nr = self._working()
        users = {q for q, _a in self.user_checked}
        nu = sum(q in users and q not in self.reserved["correct"] for q, _a in self.pairs())
        text = (f"Your working test data: {nc} requests that have a correct answer ({nu} labelled by the user's answers, "
                f"{nc - nu} by your own labels) and {nr} requests that should be refused.")
        aside = len(self.reserved["correct"]) + len(self.reserved["refuse"])
        if aside:
            text += (f" Set aside, in no figure: {len(self.reserved['correct'])} with a correct answer and "
                     f"{len(self.reserved['refuse'])} that should be refused (looked at {len(self.looks)} of {MAX_LOOKS} "
                     "times).")
        if self.refuse_answers:
            valid = [q for q, v in self.refuse_answers.items() if not v]
            kept = sum(q in self.refuse_queries for q in valid)
            text += (f" The user has answered about {len(self.refuse_answers)} of your should-refuse requests: "
                     f"{len(self.refuse_answers) - len(valid)} should be refused, {len(valid)} have a correct answer "
                     f"({kept} of these are still among your should-refuse requests); {self.refuse_left} questions "
                     "left.")
        return text + "\n" + self._precision()

    def evidence(self) -> str:
        text = super().evidence()
        listed = [f for f in self.report["finds"] if f["matches"] is not None]
        if listed:
            text += "\nLists of settings you asked for by two shares:\n" + "\n".join(
                f"  correct answer returned for at least {f['correct']}% and should-refuse requests not answered for at "
                f"least {f['refused']}%: {f['matches']} of {f['total']} measured settings reach both" for f in listed)
        if self.looks:
            text += "\nWhat you saw when you looked at the requests you set aside:\n" + "\n".join(
                f"  setting organ {l['organ']}, check {l['check']}, {floor_text(l['floor'])}: {l['short']}"
                for l in self.looks)
        if self._history():
            text += "\n" + self._history()
        if knowledge.GUIDE_ACTIVE:
            text += "\n" + self.limits_line()
        return text

    def limits_line(self) -> str:
        """The resource caps of the test data and check stages that no menu line states, as facts."""
        parts = []
        visit = getattr(self, "visit_actions", None)
        if visit is not None and self.in_data_stage:
            parts.append(f"actions left in this visit to the test data: {max(0, MAX_DATA_ACTIONS - visit)} of "
                         f"{MAX_DATA_ACTIONS} (then only continuing is offered)")
        left = getattr(self, "table_returns_left", None)
        parts.append(f"times you may open a table of floors and return without adopting: "
                     f"{MAX_TABLE_RETURNS if left is None else max(0, left)} of {MAX_TABLE_RETURNS}")
        if self.show_consequences:
            parts.append(f"times a choice that misses a bar is still shown to you before it stands: "
                         f"{max(0, MAX_CONSEQUENCES - len(self.consequences))} of {MAX_CONSEQUENCES}")
        return "Limits: " + "; ".join(parts)

    # ------------------------------------------------------------ what a choice that misses a bar does
    def _history(self) -> str:
        left = [c for c in self.consequences if c["decision"] in ("again", "back")]
        if not left:
            return ""
        return ("Choices you made, were shown the consequence of, and did not keep:\n"
                + "\n".join(f"  {c['chosen']}: {c['short']}" for c in left))

    def _consequence_figures(self, setting: Optional[dict]) -> tuple[str, str, str, bool]:
        """(what was chosen, the figures beside what is required, the same in short, whether both are met)."""
        ref = setting or {"organ": 1, "check": 1, "floor": NO_FLOOR}
        c = self._counts(ref["organ"], ref["check"], ref["floor"])
        n, m = c["correct_total"], c["refuse_total"]
        if setting is None:
            chosen, right, refused = "adopt none (nothing is served for this skill)", 0, m
        else:
            chosen = f"organ {c['organ']}, check {c['check']}, {floor_text(c['floor'])}"
            right, refused = c["correct_returned"], c["refused"]
        rows = [("requests that have a correct answer: the correct answer is returned for", right, n, BAR_CORRECT_PERCENT)]
        if m:
            rows.append(("requests that must be refused: no answer is returned for", refused, m, BAR_REFUSED_PERCENT))
        lines, short, met = [], [], []
        for label, got, total, bar in rows:
            want = needed(total, bar)
            gap = f"{want - got} requests short of it" if got < want else f"this is met, with {got - want} to spare"
            lines.append(f"  {label} {share(got, total)}. The user requires {bar}%, which of {total} is {want}: {gap}.")
            short.append(f"{got} of {total} where {want} are required")
            met.append(got >= want)
        if setting is None:
            lines.append("  With nothing served the user gets no answer from this skill, and no organ is kept for it.")
        lines.append("  The user keeps the organ only if both are met, measured on requests the user holds back and you "
                     "never see.")
        return chosen, "\n".join(lines), "correct " + short[0] + (f", refused {short[1]}" if m else ""), all(met)

    def _consequence(self, setting: Optional[dict], table: bool, context: str) -> str:
        """"keep", "again" (the same floor table) or "back" (all options). Shown only when the choice misses a bar on the
        working test data, and only MAX_CONSEQUENCES times: after that every choice stands. A reply that cannot be read
        keeps the choice (recorded)."""
        if not self.show_consequences or len(self.consequences) >= MAX_CONSEQUENCES:
            return "keep"
        chosen, figures, short, met = self._consequence_figures(setting)
        if met:
            return "keep"
        history = self._history()
        entry = {"chosen": chosen, "short": short, "setting": None if setting is None else
                 {k: setting[k] for k in ("organ", "check", "floor")}}
        self.consequences.append(entry)
        menu: list[tuple[Any, str]] = [(("keep", None), "keep this choice")]
        if table:
            menu.append((("again", None), "open the same floor table again and choose again"))
        menu.append((("back", None), "go back to all the options without adopting anything"))
        try:
            action, _ = self.decider.menu(
                self.core, "consequence", prompts.CONSEQUENCE_TEMPLATE, menu, self.logger, len(self.consequences),
                {"name": self.skill_name, "context": context, "chosen": chosen, "consequence": figures,
                 "history": history})
        except NoDecision as exc:
            entry["decision"] = "unreadable, choice kept"
            maybe_log(self.logger, "consequence_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
            return "keep"
        entry["decision"] = action
        maybe_log(self.logger, "consequence", skill_name=self.skill_name, **entry)
        return action

    def _user_left_text(self) -> str:
        return "any number of" if self.user_left == float("inf") else f"up to {self.user_left}"

    # ------------------------------------------------------------ the test data stage
    def _availability(self) -> list[str]:
        room_c = MAX_CORRECT_TESTS - len(self.pairs())
        room_r = MAX_REFUSE_TESTS - len(self.refuse_queries)
        return [f"Room for {max(0, room_c)} more requests with a correct answer and {max(0, room_r)} more should-refuse "
                f"requests (at most {MAX_CORRECT_TESTS} and {MAX_REFUSE_TESTS} in all).",
                f"Requests you labelled that the organ never trained on and that are not yet test requests: "
                f"{max(0, len(self.val_all) - self.n_val_used)}. The user will give correct answers for "
                f"{self._user_left_text()} more inputs ({len(self.spare)} inputs never used for training or labelling are "
                f"available)."]

    def data_evidence(self) -> str:
        parts = [self.data_head(), *self._availability(), self.router_lines(), f"Checks measured:\n{self.check_lines()}"]
        if knowledge.GUIDE_ACTIVE:
            parts.append(self.limits_line())
        return "\n".join(p for p in parts if p)

    def data_menu(self, actions: int) -> list[tuple[Any, str]]:
        self.visit_actions = actions
        menu: list[tuple[Any, str]] = []
        room_c = MAX_CORRECT_TESTS - len(self.pairs())
        room_r = MAX_REFUSE_TESTS - len(self.refuse_queries)
        have = len(self.val_all) - self.n_val_used
        if actions < MAX_DATA_ACTIONS:
            if have > 0 and room_c > 0:
                menu.append((("val", None), "use more of the requests you labelled yourself that the organ never trained "
                             f"on as test requests ({min(have, room_c)} can be added; you say how many)"))
            if self.ask_user_fn is not None and self.user_left > 0 and self.spare and room_c > 0:
                menu.append((("user", None), "ask the user for the correct answers to further inputs and use them as test "
                             f"requests ({min(self.user_left, len(self.spare), room_c)} answers can be asked; the inputs "
                             "are drawn at random; you say how many)"))
            if room_r > 0 and self.organs[0]["organ"] is not None:
                menu.append((("refuse", None), f"write more should-refuse test requests ({room_r} can be added; you say "
                             "how many)"))
            if len(self.refuse_queries) > KEEP_WORKING and self.organs[0]["organ"] is not None:
                menu.append((("review", None), f"read through your {len(self.refuse_queries)} should-refuse test requests "
                             "and remove any that the organ's task does give a correct answer to (you name them)"))
            if self._confirm_open():
                menu.append((("confirm", None), "ask the user whether some of your should-refuse test requests should "
                             "really be refused (you name which; for each the user answers only: refuse it, or it has a "
                             f"correct answer; {self.refuse_left} questions left)"))
            nc, nr = self._working()
            if nc > KEEP_WORKING or nr > KEEP_WORKING:
                menu.append((("aside", None), "set aside part of the test data: left out of every figure and every "
                             f"floor until you look at it ({MAX_LOOKS - len(self.looks)} looks left; at least "
                             f"{KEEP_WORKING} requests of each kind stay in the working data; you say how many)"))
        menu.append((("done", None), "continue to choosing the answer check with the test data as it is"))
        return menu

    def _amount(self, what: str, low: int, high: int) -> int:
        return self.decider.whole(self.core, "data_amount", prompts.DATA104_AMOUNT_TEMPLATE, low, high, self.logger,
                                  len(self.report["data_actions"]) + 1,
                                  {"name": self.skill_name, "what": what, "evidence": self.data_evidence()})

    def data_stage(self, context: str = "") -> None:
        """The core works on its test data until it says it is done. Every unreadable reply ends the stage with the data as
        it is (a record, not a NO_DECISION): the check stage follows."""
        self.data_stages += 1
        actions = 0
        self.in_data_stage = True
        try:
            self._data_actions(context, actions)
        finally:
            self.in_data_stage = False

    def _data_actions(self, context: str, actions: int) -> None:
        while True:
            menu = self.data_menu(actions)
            if len(menu) == 1:
                break
            try:
                action, _ = self.decider.menu(
                    self.core, "data_menu", prompts.DATA104_DECIDE_TEMPLATE, menu, self.logger,
                    len(self.report["data_actions"]) + 1,
                    {"name": self.skill_name, "context": context, "evidence": self.data_evidence()})
            except NoDecision as exc:
                self.report["data_failed"].append({"action": "menu", "why": "the reply was not one letter of the "
                                                   "options, so the data stage ended with the data as it is"})
                maybe_log(self.logger, "data_menu_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
                break
            rec = {"action": action, "stage": self.data_stages}
            self.report["data_actions"].append(rec)
            if action == "done":
                self._state("done")
                break
            actions += 1
            try:
                getattr(self, f"_do_{action}")(rec)
            except NoDecision as exc:
                rec["failed"] = "the amount could not be read, so nothing was changed"
                self.report["data_failed"].append({"action": action, "why": rec["failed"]})
                maybe_log(self.logger, "data_amount_unreadable", skill_name=self.skill_name, action=action,
                          raw_output=exc.raw)
            rec["state"] = self._state(action)
            maybe_log(self.logger, "data_action", skill_name=self.skill_name, **{k: v for k, v in rec.items() if k != "sample"})

    def _do_val(self, rec: dict) -> None:
        room = MAX_CORRECT_TESTS - len(self.pairs())
        have = len(self.val_all) - self.n_val_used
        n = self._amount("use more of the requests you labelled yourself as test requests", 1, max(1, min(have, room)))
        before = len(self.pairs())
        self.n_val_used += n
        self.refresh()
        rec.update(asked=n, added=len(self.pairs()) - before)

    def _do_user(self, rec: dict) -> None:
        room = MAX_CORRECT_TESTS - len(self.pairs())
        top = max(1, min(self.user_left, len(self.spare), room))
        n = self._amount("ask the user for the correct answers to further inputs, to use as test requests", 1, top)
        rng = random.Random(f"{self.skill_name}:user_test:{len(self.user_checked)}:{n}")
        queries = rng.sample(self.spare, min(n, len(self.spare)))
        answers = self.ask_user_fn(queries)
        self.spare = [q for q in self.spare if q not in set(queries)]
        self.user_left -= len(queries)
        got = [(q, a) for q, a in zip(queries, answers) if isinstance(a, str) and a]
        self.user_checked += got
        self.refresh()
        rec.update(asked=n, queried=len(queries), added=len(got), sample=[q for q, _a in got[:5]])

    def write_refusals(self, n: int) -> list[str]:
        taken = set(self.seed_queries) | set(self.refuse_queries) | {q for q, _a in self.pairs()} | set(self.inputs)
        out: list[str] = []
        guided = consult(self.decider.guide, self.core, prompts.CHECK_MORE_REFUSALS_PROMPT_TEMPLATE.format(
            queries="\n".join(self.seed_queries), written="\n".join(sorted(self.refuse_queries)[:SHOWN_REFUSE]),
            n=REFUSALS_PER_BATCH), self.logger, "write_refusals")
        for round_number in range(1, REFUSE_ROUNDS + 1):
            need = n - len(out)
            if need <= 0:
                break
            asks = []
            for k in range(2 * -(-need // REFUSALS_PER_BATCH)):
                rng = random.Random(f"{self.skill_name}:refuse:{len(self.refuse_queries)}:{round_number}:{k}")
                shown = rng.sample(sorted(self.refuse_queries), min(SHOWN_REFUSE, len(self.refuse_queries)))
                asks.append((guided.strip() + "\n\n" if guided else "") + prompts.CHECK_MORE_REFUSALS_PROMPT_TEMPLATE.format(
                    queries="\n".join(self.seed_queries), written="\n".join(shown), n=REFUSALS_PER_BATCH))
            for raw in self.core.generate_many(asks, temperature=co.REVISE_TEMPERATURE, max_new_tokens=co.REFUSAL_TOKENS):
                for q in co.parse_negatives(raw, taken, n=REFUSALS_PER_BATCH):
                    if len(out) < n:
                        out.append(q)
                        taken.add(q)
        maybe_log(self.logger, "check_refusals_more", asked=n, written=out)
        return out

    def _do_refuse(self, rec: dict) -> None:
        room = MAX_REFUSE_TESTS - len(self.refuse_queries)
        n = self._amount("write more should-refuse test requests", 1, max(1, room))
        written = self.write_refusals(min(n, room))
        self.refuse_queries += written
        self.report["refusal_batches"].append({"asked": n, "added": len(written)})
        self.refresh()
        rec.update(asked=n, added=len(written), sample=written[:5])

    def _which(self, requests: list[str]) -> list[int]:
        """The numbers of the shown requests the core says have a correct answer. It reasons first, as in every other
        decision; it is not told what any organ answers to them. Raises NoDecision."""
        base = prompts.REVIEW_REFUSALS_TEMPLATE.format(
            name=self.skill_name, seed_block=self.seed_block, answered=self._answered_block(),
            requests="\n".join(f"{i}. {q}" for i, q in enumerate(requests, start=1)))
        base += consult(self.decider.guide, self.core, base, self.logger, "review_refusals")
        thought = None
        if self.decider.reasoned:
            thought = self.core.generate(f"{base}\n{REASON_REQUEST}\n", temperature=0.0, max_new_tokens=REASON_TOKENS)
        rule = (f"\nReply with the numbers (1 to {len(requests)}) of the requests to remove, separated by commas, or with "
                "NONE, and nothing else.\n\nOutput:\n")
        prompt = base + ("" if thought is None else f"\nYour reasoning about this decision:\n{thought}\n") + rule

        def read(raw: str):
            v = parse_numbers(raw, len(requests))
            return v, None if v is not None else f"it is not NONE or numbers from 1 to {len(requests)}"

        value, raw, sent, rejected = ask_until(self.core, prompt, read, REVIEW_TOKENS, self.decider.attempts)
        maybe_log(self.logger, "core_decision", kind="review_refusals", round=len(self.report["reviews"]) + 1,
                  prompt=sent, raw_output=raw, parsed=value, consumed=value is not None, reasoning=thought,
                  rejected=rejected)
        if value is None:
            raise NoDecision("review_refusals", raw)
        return value

    # ------------------------------------------------------------ asking the user about should-refuse requests
    def _confirm_open(self) -> bool:
        return (self.ask_refuse_fn is not None and self.refuse_left > 0 and self.organs[0]["organ"] is not None
                and any(q not in self.refuse_answers for q in self.refuse_queries))

    def _answered_block(self) -> str:
        """The user's earlier answers, as evidence for the next question or review (empty when there are none)."""
        if not self.refuse_answers:
            return ""
        lines = [f"  {q}  ->  {'should be refused' if v else 'has a correct answer'}"
                 for q, v in self.refuse_answers.items()]
        return "\nWhat the user said about should-refuse requests you asked about:\n" + "\n".join(lines) + "\n"

    def _where(self, query: str) -> str:
        routed = self._route(query) if self.served is not None else self.skill_name
        if routed is None:
            return "stopped by the router"
        return "reaches the organ" if routed == self.skill_name else "sent to another organ"

    def _pick_to_ask(self, unasked: list[str], most: int) -> list[int]:
        """The numbers of the listed requests the core asks the user about (reasoned first; the question is in the
        template). Raises NoDecision."""
        base = prompts.REFUSE_ASK_TEMPLATE.format(
            name=self.skill_name, left=self.refuse_left, most=most, seed_block=self.seed_block,
            answered=self._answered_block(),
            requests="\n".join(f"{i}. {q}  ({self._where(q)})" for i, q in enumerate(unasked, start=1)))
        base += consult(self.decider.guide, self.core, base, self.logger, "refuse_ask")
        thought = None
        if self.decider.reasoned:
            thought = self.core.generate(f"{base}\n{REASON_REQUEST}\n", temperature=0.0, max_new_tokens=REASON_TOKENS)
        # The reply copies the requests themselves: a number can be read against a numbering the reasoning made up
        # (2026-12-08: the 7B's reasoning renumbered its picks 1-4 and its reply "1,2,3,4" named four other requests).
        rule = (f"\nReply with the requests to ask the user about, at most {most}, one per line, each copied exactly as it "
                "is written in the numbered list (without its number and without the part in brackets), and nothing "
                "else.\n\nOutput:\n")
        prompt = base + ("" if thought is None else f"\nYour reasoning about this decision:\n{thought}\n") + rule
        index = {q: i for i, q in enumerate(unasked, start=1)}
        folded = {q.casefold(): i for q, i in index.items()}

        def read(raw: str):
            picked: list[int] = []
            for line in raw.strip().splitlines():
                text = _WHERE.sub("", _LEAD.sub("", line)).strip().strip("\"'`").strip()
                if not text:
                    continue
                n = index.get(text) or folded.get(text.casefold())
                if n is None:
                    return None, f"the line '{line.strip()[:120]}' is not one of the listed requests"
                if n not in picked:
                    picked.append(n)
            if not picked:
                return None, "it names no listed request"
            if len(picked) > most:
                return None, f"it names {len(picked)} requests and at most {most} can be asked"
            return picked, None

        value, raw, sent, rejected = ask_until(self.core, prompt, read, ASK_TOKENS, self.decider.attempts)
        maybe_log(self.logger, "core_decision", kind="refuse_ask", round=len(self.confirms) + 1, prompt=sent,
                  raw_output=raw, parsed=value, consumed=value is not None, reasoning=thought, rejected=rejected)
        if value is None:
            raise NoDecision("refuse_ask", raw)
        return value

    def _after_answers(self, asked: list[str], refuse: list[str], valid: list[str]) -> str:
        """"remove", "keep" or "answers" for the requests the user says have a correct answer. Raises NoDecision."""
        menu: list[tuple[Any, str]] = [(("remove", None), "remove them from your should-refuse test requests"),
                                       (("keep", None), "keep them among your should-refuse test requests")]
        room = MAX_CORRECT_TESTS - len(self.pairs())
        if self.ask_user_fn is not None and self.user_left >= len(valid) and room >= len(valid):
            menu.append((("answers", None), "ask the user for their correct answers too, and use them as test requests "
                         f"that have a correct answer instead (uses {len(valid)} "
                         + ("user answers, which have no limit" if self.user_left == float("inf")
                            else f"of the {self.user_left} user answers left") + "; they leave the should-refuse test requests)"))
        action, _ = self.decider.menu(
            self.core, "refuse_answered", prompts.REFUSE_ANSWERED_TEMPLATE, menu, self.logger, len(self.confirms),
            {"name": self.skill_name, "asked": len(asked), "refuse": len(refuse), "valid": len(valid),
             "valid_list": "\n".join(f"  {q}" for q in valid),
             "refuse_list": "\n".join(f"  {q}" for q in refuse) or "  (none)"})
        return action

    def _do_confirm(self, rec: dict) -> None:
        """The core names should-refuse requests; the user says for each whether it should be refused; the core decides
        what happens to the ones the user says have a correct answer. Nothing is removed that the core did not decide to
        remove."""
        unasked = [q for q in self.refuse_queries if q not in self.refuse_answers]
        most = min(self.refuse_left, len(unasked))
        entry: dict = {"listed": len(unasked), "most": most, "named": None, "asked": [], "refuse": [], "valid": [],
                       "decision": None}
        self.confirms.append(entry)
        try:
            names = self._pick_to_ask(unasked, most)
        except NoDecision as exc:
            entry["decision"] = rec["failed"] = "the reply naming requests could not be read, so the user was asked nothing"
            self.report["data_failed"].append({"action": "confirm", "why": rec["failed"]})
            maybe_log(self.logger, "refuse_ask_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
            rec.update(asked=0)
            return
        asked = [unasked[n - 1] for n in names]
        entry["named"] = len(names)
        if not asked:
            entry["decision"] = "nothing named"
            rec.update(asked=0)
            return
        verdicts = list(self.ask_refuse_fn(asked))
        self.refuse_left -= len(asked)
        refuse = [q for q, v in zip(asked, verdicts) if v]
        valid = [q for q, v in zip(asked, verdicts) if not v]
        for q, v in zip(asked, verdicts):
            self.refuse_answers[q] = bool(v)
        entry.update(asked=asked, refuse=refuse, valid=valid)
        action = "none valid"
        if valid:
            try:
                action = self._after_answers(asked, refuse, valid)
            except NoDecision as exc:
                action = "unreadable, kept"
                maybe_log(self.logger, "refuse_answered_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
        entry["decision"] = action
        gone = set(valid) if action in ("remove", "answers") else set()
        if action == "answers":
            answers = self.ask_user_fn(valid)
            self.user_left -= len(valid)
            got = [(q, a) for q, a in zip(valid, answers) if isinstance(a, str) and a]
            self.user_checked += got
            entry["answered"] = len(got)
        if gone:
            self.refuse_queries = [q for q in self.refuse_queries if q not in gone]
            self.reserved["refuse"] -= gone
        self.refresh()
        maybe_log(self.logger, "refuse_confirm", skill_name=self.skill_name, asked=len(asked), refuse=len(refuse),
                  valid=len(valid), decision=action)
        rec.update(asked=len(asked), refuse=len(refuse), valid=len(valid), decision=action, sample=valid[:5])

    def _do_review(self, rec: dict) -> None:
        """The core removes should-refuse test requests of its own. At least KEEP_WORKING stay (a request beyond that is
        not removed); a batch whose reply cannot be read removes nothing."""
        shown = list(self.refuse_queries)
        removed: list[str] = []
        unreadable = 0
        for start in range(0, len(shown), REVIEW_BATCH):
            batch = shown[start:start + REVIEW_BATCH]
            try:
                removed += [batch[n - 1] for n in self._which(batch)]
            except NoDecision as exc:
                unreadable += 1
                maybe_log(self.logger, "review_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
        named = len(removed)
        removed = removed[:max(0, len(self.refuse_queries) - KEEP_WORKING)]
        gone = set(removed)
        self.refuse_queries = [q for q in self.refuse_queries if q not in gone]
        self.reserved["refuse"] -= gone
        self.refresh()
        self.report["reviews"].append({"read": len(shown), "named": named, "removed": removed, "unreadable": unreadable})
        rec.update(read=len(shown), removed=len(removed), unreadable=unreadable, sample=removed[:5])

    def _do_aside(self, rec: dict) -> None:
        nc, nr = self._working()
        counts = {}
        for kind, have in (("correct", nc), ("refuse", nr)):
            top = max(0, have - KEEP_WORKING)
            if top <= 0:
                counts[kind] = 0
                continue
            counts[kind] = self._amount(f"set aside test requests that {'have a correct answer' if kind == 'correct' else 'should be refused'} (0 sets none aside)", 0, top)
        rng = random.Random(f"{self.skill_name}:aside:{len(self.reserved['correct'])}:{len(self.reserved['refuse'])}")
        pool = {"correct": [q for q, _a in self.pairs() if q not in self.reserved["correct"]],
                "refuse": [q for q in self.refuse_queries if q not in self.reserved["refuse"]]}
        for kind, n in counts.items():
            self.reserved[kind] |= set(rng.sample(pool[kind], min(n, len(pool[kind]))))
        rec.update(asked=counts)

    # ------------------------------------------------------------ looking at what was set aside
    def _look(self, setting: dict, context: str) -> bool:
        """True: adopt the setting. A reply that cannot be read keeps the setting (recorded)."""
        if not (self.reserved["correct"] or self.reserved["refuse"]) or len(self.looks) >= MAX_LOOKS:
            return True
        with self._viewing("reserved"):
            c = self._counts(setting["organ"], setting["check"], setting["floor"])
            figures, short = self.figures(c), self.short_figures(c)
        left = MAX_LOOKS - len(self.looks) - 1
        entry = {"organ": c["organ"], "check": c["check"], "floor": c["floor"], "short": short, "counts": c}
        self.looks.append(entry)
        menu = [(("keep", None), "adopt this setting"),
                (("back", None), "go back to the options without adopting (the requests you set aside have then been "
                 f"looked at {len(self.looks)} times; {left} more looks are left)")]
        history = "" if len(self.looks) == 1 else "Earlier looks:\n" + "\n".join(
            f"  organ {l['organ']}, check {l['check']}, {floor_text(l['floor'])}: {l['short']}" for l in self.looks[:-1])
        try:
            action, _ = self.decider.menu(
                self.core, "look", prompts.PATH104_LOOK_TEMPLATE, menu, self.logger, len(self.looks),
                {"name": self.skill_name, "context": context, "chosen": self.line(setting), "aside": figures,
                 "history": history})
        except NoDecision as exc:
            entry["decision"] = "unreadable, setting kept"
            maybe_log(self.logger, "look_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
            return True
        entry["decision"] = action
        maybe_log(self.logger, "look", skill_name=self.skill_name, organ=c["organ"], check=c["check"], floor=c["floor"],
                  decision=action, short=short)
        return action == "keep"

    # ------------------------------------------------------------ the check stage
    def menu(self) -> list[tuple[Any, str]]:
        menu = [m for m in super().menu() if m[0][0] != "refusals"]
        if self.data_stages < MAX_DATA_STAGES:
            at = next((i for i, m in enumerate(menu) if m[0][0] == "program"), len(menu))
            also = (", ask the user whether should-refuse requests should be refused" if self.ask_refuse_fn is not None
                    else "")
            menu.insert(at, (("data", None), "work on your test data again: add test requests, ask the user for correct "
                             f"answers{also}, set requests aside ({MAX_DATA_STAGES - self.data_stages} more visits left)"))
        return menu

    def pick_row(self, organ: int, check: int, returns_left: int, context: str = "") -> Optional[dict | str]:
        rows = [s for s in self.settings() if s["organ"] == organ and s["check"] == check]  # in floor order
        zero = (f"return to the options without adopting ({returns_left} such returns left)" if returns_left > 0
                else "adopt none: nothing is served for this skill")
        c = self.checks[check - 1]
        kind = co._KIND_TEXT[c["kind"]] + (f": {c['text'][:700]!r}" if c.get("text") else "")
        sep = f"{self.router_lines()}\n{separation(self._reaching(self.organs[organ - 1]))}"
        view = {"organ": organ, "check": check, "rows": len(rows), "returns_left": returns_left, "row": None,
                "coarse": None}
        self.report["table_views"].append(view)
        fields = {"name": self.skill_name, "context": context, "organ": organ, "check": check, "kind": kind,
                  "separation": sep, "zero": zero}

        def read(template: str, table_rows: list, extra: dict) -> Optional[int]:
            table = "\n".join(f"row {i}: {floor_text(s['floor'])}: {self.figures(s)}"
                              for i, s in enumerate(table_rows, start=1))
            try:
                return self.decider.whole(self.core, "setting_row", template, 0, len(table_rows), self.logger,
                                          len(self.report["table_views"]), {**fields, **extra, "table": table})
            except NoDecision as exc:
                if returns_left <= 0:
                    raise
                self.report["failed_actions"].append(
                    {"action": f"floor table of organ {organ}, check {check}",
                     "why": "the reply was not a row number, so nothing was adopted"})
                maybe_log(self.logger, "table_unreadable", skill_name=self.skill_name, raw_output=exc.raw)
                return None

        shown = rows
        if len(rows) > TABLE_ROWS:
            idx = sorted({round(i * (len(rows) - 1) / (TABLE_ROWS - 1)) for i in range(TABLE_ROWS)})
            n = read(prompts.PATH104_COARSE_TEMPLATE, [rows[i] for i in idx],
                     {"n_settings": len(rows), "shown": len(idx)})
            if n is None:
                return "return"
            view["coarse"] = n
            if n == 0:
                return "return" if returns_left > 0 else None
            shown = rows[idx[max(n - 2, 0)]: idx[min(n, len(idx) - 1)] + 1]
            view["region"] = len(shown)
        n = read(self.row_template, shown, {})
        if n is None:
            return "return"
        view["row"] = n
        if n == 0:
            return "return" if returns_left > 0 else None
        return shown[n - 1]

    # ------------------------------------------------------------ the settings that reach two shares the core states
    def _with_find(self, menu: list) -> list:
        """The menu with the listing option put in at a position taken from the decision's hash. The other options keep
        the order they would have had without it. (Returned unrotated: the decider rotates it back.)"""
        d = self.decider
        n = d.counts.get("answer_check", 0) + 1
        shift = d.shift if d.shift_fn is None else d.shift_fn("answer_check", n)
        at = (d.shift if d.shift_fn is None else d.shift_fn("find_position", n)) % (len(menu) + 1)
        shown = rotate(menu, shift)
        shown.insert(at, (("find", None),
                          "list the measured settings that reach two shares you state, to adopt one of them"))
        self.report["find_offers"].append({"menu": n, "position": at + 1, "of": len(shown), "letter": cl._LETTERS[at]})
        return rotate(shown, len(shown) - shift % len(shown))

    def find_setting(self, returns_left: int, context: str = "") -> dict | str:
        """The core states two shares; code lists the measured settings whose figures reach both, in floor order, and the
        core adopts one ("return": nothing listed, a row 0 or an unreadable reply). More than TABLE_ROWS rows are shown in
        two steps, as the floor tables are. Called only with a return left."""
        settings = self.settings()
        view = {"correct": None, "refused": None, "matches": None, "total": len(settings), "coarse": None,
                "region": None, "row": None}
        self.report["finds"].append(view)
        number = len(self.report["finds"])
        history = self._history()
        fields = {"name": self.skill_name, "context": context, "total": len(settings), "evidence": self.evidence()}

        def failed(why: str, raw: str) -> str:
            self.report["failed_actions"].append({"action": "listing the settings that reach two shares", "why": why})
            maybe_log(self.logger, "find_unreadable", skill_name=self.skill_name, raw_output=raw)
            return "return"

        try:
            first = self.decider.whole(self.core, "find_correct", prompts.FIND_CORRECT_TEMPLATE, 0, 100, self.logger,
                                       number, fields)
            view["correct"] = first
            second = self.decider.whole(self.core, "find_refused", prompts.FIND_REFUSED_TEMPLATE, 0, 100, self.logger,
                                        number, {**fields, "first": first})
            view["refused"] = second
        except NoDecision as exc:
            return failed("a share was not a whole number, so nothing was listed", exc.raw)
        rows = sorted((s for s in settings if s["correct_returned"] * 100 >= first * s["correct_total"]
                       and s["refused"] * 100 >= second * s["refuse_total"]),
                      key=lambda s: (s["floor"], s["organ"], s["check"]))
        view["matches"] = len(rows)
        maybe_log(self.logger, "find_listed", skill_name=self.skill_name, **view)
        if not rows:
            return "return"
        checks = "\n".join(f"check {c['number']}: {co._KIND_TEXT[c['kind']]}"
                           + (f": {c['text'][:700]!r}" if c.get("text") else "") for c in self.checks)
        table_fields = {"name": self.skill_name, "context": f"{context}\n{history}" if history else context,
                        "first": first, "second": second, "matches": len(rows), "total": len(settings),
                        "checks": checks, "separation": f"{self.router_lines()}\n{self.signal_lines()}",
                        "zero": f"return to the options without adopting ({returns_left} such returns left)"}

        def read(template: str, listed: list, extra: dict) -> Optional[int]:
            table = "\n".join(f"row {i}: organ {s['organ']}, check {s['check']}, {floor_text(s['floor'])}: "
                              f"{self.figures(s)}" for i, s in enumerate(listed, start=1))
            try:
                return self.decider.whole(self.core, "find_row", template, 0, len(listed), self.logger, number,
                                          {**table_fields, **extra, "table": table})
            except NoDecision as exc:
                failed("the reply was not a row number, so nothing was adopted", exc.raw)
                return None

        shown, region = rows, ""
        if len(rows) > TABLE_ROWS:
            idx = sorted({round(i * (len(rows) - 1) / (TABLE_ROWS - 1)) for i in range(TABLE_ROWS)})
            n = read(prompts.FIND_COARSE_TEMPLATE, [rows[i] for i in idx], {"shown": len(idx)})
            view["coarse"] = n
            if not n:
                return "return"
            shown = rows[idx[max(n - 2, 0)]: idx[min(n, len(idx) - 1)] + 1]
            view["region"] = len(shown)
            region = f" These are the {len(shown)} of them between the rows next to the one you named."
        n = read(prompts.FIND_ROW_TEMPLATE, shown, {"region": region})
        view["row"] = n
        return shown[n - 1] if n else "return"

    def choose(self, context: str = "") -> Optional[dict]:
        """The spec the core adopts, or None if it adopts none. Raises NoDecision only for an unreadable reply to the
        check menu or to a floor table with no return left."""
        if not self.data_started:
            self.data_started = True
            self.data_stage(context)
        returns_left = self.table_returns_left = MAX_TABLE_RETURNS
        reopen = None  # the floor table the core asked to see again after a consequence
        while True:
            if reopen is not None:
                action, which, reopen = "table", reopen, None
            else:
                menu = self.menu()
                if self.find_tool and returns_left > 0:
                    menu = self._with_find(menu)
                action, which = self.decider.menu(
                    self.core, "answer_check", self.decide_template, menu, self.logger,
                    len(self.report["decisions"]) + 1,
                    {"name": self.skill_name, "context": context, "evidence": self.evidence()})
                self.report["decisions"].append({"action": action, "which": which,
                                                 "offered": [list(a) for a, _d in menu]})
            setting, via = None, "table"
            if action == "adopt":
                setting, via = self.picks[which - 1], "function"
            elif action == "none":
                via = "menu"
            elif action == "table":
                history = self._history()
                got = self.pick_row(*which, returns_left, f"{context}\n{history}" if history else context)
                if got == "return":
                    returns_left -= 1
                    self.table_returns_left = returns_left
                    continue
                setting = got
            elif action == "find":
                got = self.find_setting(returns_left, context)
                if got == "return":
                    returns_left -= 1
                    self.table_returns_left = returns_left
                    continue
                setting, via = got, "find"
            elif action == "data":
                self.data_stage(context)
                continue
            elif action == "program":
                self.write_program()
                continue
            elif action == "train":
                self.retrain()
                continue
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
                continue
            verdict = self._consequence(setting, action == "table", context)
            if verdict == "again":
                reopen = which
                continue
            if verdict == "back":
                continue
            if setting is None:
                return self._adopt_none(via)
            if self._look(setting, context):
                return self._adopt(setting, via)

    def _adopt(self, setting: dict, via: str = "table") -> dict:
        spec = super()._adopt(setting, via)
        record = self.report["adoptions"][-1]
        with self._viewing("reserved"):
            aside = self._counts(setting["organ"], setting["check"], setting["floor"])
        # measurement only, never shown to the core unless it looked: the set-aside requests at the adopted setting
        record.update(aside=aside, aside_meets_both=meets_both(aside), looks=len(self.looks), data=self._state("adopted"))
        return spec

    def predicted(self, spec: dict) -> dict[str, bool]:
        with self._viewing("all"):
            return super().predicted(spec)
