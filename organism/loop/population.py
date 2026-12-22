"""Organ population tools (development phase before Ep105, organ_population_dev.md; not evidence).

The core reviews its organs with evidence from served traffic and the user's feedback, and chooses for each organ: keep,
retire, restore, ask the user, extend, or spawn a new organ. Everything here is fixed code that measures and executes;
no function chooses an action. The registration gate and the user's certification bars are the existing code
(`gate.py`, `certify.py`); replacing an organ or its card also requires that no other serving organ that met the bars
before the change fails them after it (Ep105, 2026-12-09: an organ already failing its own checks, e.g. because its own
requests drifted, does not block a change to another organ), so the rules only get stricter. The user's held-out and certification requests never enter the log or any prompt.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from organism.core import prompts_population as pp
from organism.loop.certify import meets_bars
from organism.loop.core_decided import NoDecision
from organism.loop.session_log import maybe_log
from organism.registry.registry import CARD_TEXT_KEYS, CapabilityCard

RIGHT, WRONG, MISSED = "right", "wrong", "missed"
N_NEAR_SHOWN = 10          # near requests shown, newest first
N_OVERLAP_EXAMPLES = 5
N_POOL_SHOWN = 10          # extension requests shown when the core says how many to add
MAX_STEPS = 6              # looks and asks per organ review; then only actions are offered
DESCRIPTION_CHARS = 160
N_CARD_NEGATIVES = 20     # traffic requests the user expected no answer to, in the card test
CARD_REASON_TOKENS = 400
CARD_WRITE_TOKENS = 400   # as the card tool (core_owned.CARD_TOKENS)
_FEEDBACK_TEXT = {RIGHT: "right", WRONG: "wrong", MISSED: "no answer, although the user expected one"}


# ---------------------------------------------------------------- served traffic
@dataclass
class Served:
    window: int
    query: str
    routed: Optional[str]        # organ the router sent it to, or None
    yes: list                    # cards that said YES
    nearest: Optional[str]       # nearest card by retrieval
    similarity: Optional[float]
    reply: Optional[str]         # the routed organ's reply
    answered: bool               # an answer reached the user
    feedback: Optional[str]      # RIGHT, WRONG, MISSED or None (refused, and the user had nothing to say)


class SimulatedUser:
    """Stands in for the user, from the task generator's answers: `truth[q]` is the right answer, or None when the
    request should be refused. Never shown to the core except through feedback and the answers the core asks for."""

    def __init__(self, truth: Optional[dict] = None):
        self.truth: dict = dict(truth or {})

    def add(self, truth: dict) -> None:
        self.truth.update(truth)

    def feedback(self, query: str, answered: bool, reply: Optional[str]) -> Optional[str]:
        right = self.truth[query]
        if answered:
            return RIGHT if right is not None and reply == right else WRONG
        return MISSED if right is not None else None

    def answer(self, query: str) -> Optional[str]:
        return self.truth[query]


class PopulationLog:
    def __init__(self, path: Optional[Path] = None):
        self.records: list[Served] = []
        self.path = Path(path) if path else None

    def add(self, s: Served) -> None:
        self.records.append(s)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(s)) + "\n")

    def windows(self) -> list[int]:
        return sorted({r.window for r in self.records})

    @property
    def last(self) -> int:
        return max((r.window for r in self.records), default=0)


def yes_cards(r) -> list:
    """The cards that said YES, from an orchestrator.RoutingResult."""
    if getattr(r, "ambiguous", False) and getattr(r, "candidates", None):
        return list(r.candidates)
    return [r.organ] if r.organ else []


def serve(log: PopulationLog, window: int, requests: list[str], route_fn: Callable, answer_fn: Callable,
          user: SimulatedUser, nearest_fn: Optional[Callable] = None, progress: Optional[Callable] = None
          ) -> list[Served]:
    """The production path on one window of traffic. `route_fn(q)` returns an orchestrator.RoutingResult;
    `answer_fn(name, q)` returns (reply, answered); `nearest_fn(q)` returns (nearest card among serving and retired
    cards, similarity), by default the router's nearest serving card."""
    out = []
    for i, q in enumerate(requests, start=1):
        r = route_fn(q)
        reply, answered = (None, False) if r.organ is None else answer_fn(r.organ, q)
        nearest, sim = nearest_fn(q) if nearest_fn is not None else (
            r.shortlist[0] if r.shortlist else None, r.best_similarity)
        s = Served(window, q, r.organ, yes_cards(r), nearest, None if sim is None else round(float(sim), 4), reply,
                   bool(answered), user.feedback(q, bool(answered), reply))
        log.add(s)
        out.append(s)
        if progress is not None:
            progress(window=window, done=i, of=len(requests))
    return out


# ---------------------------------------------------------------- evidence
def _q(text: Optional[str]) -> str:
    return json.dumps(text, ensure_ascii=False) if text is not None else "(none)"


class Evidence:
    """The looks. `reply_fn(name, query)` is an organ's own reply to a request (retired organs included)."""

    def __init__(self, log: PopulationLog, registry, reply_fn: Optional[Callable[[str, str], str]] = None):
        self.log, self.registry, self.reply_fn = log, registry, reply_fn

    def names(self) -> tuple[list[str], list[str]]:
        return [c.name for c in self.registry.list()], [c.name for c in self.registry.retired()]

    def status(self, name: str) -> str:
        return "serving" if self.registry.get(name) is not None else "retired"

    def overview(self) -> str:
        serving, retired = self.names()
        windows = self.log.windows()
        lines = []
        for name in serving + retired:
            card = self.registry.card(name)
            desc = card.description if card is not None else ""
            desc = desc if len(desc) <= DESCRIPTION_CHARS else desc[:DESCRIPTION_CHARS] + "..."
            routed = ", ".join(f"{w}: {sum(r.routed == name for r in self.log.records if r.window == w)}"
                               for w in windows) or "no traffic yet"
            lines.append(f"- \"{name}\" ({self.status(name)}). Card: {_q(desc)}. Requests routed to it by window: "
                         f"{routed}. {self._missed_near(name, windows)}{self._last_window(name)}")
        return "\n".join(lines) if lines else "(no organs)"

    def _missed_near(self, name: str, windows: list) -> str:
        """Ep105 pre-freeze evidence fix (organ_population_dev.md, run 4): routed traffic alone reads the same whether the
        user stopped asking or the requests stopped reaching the organ. A count per window, a fact; no action named."""
        if not windows:
            return ""
        missed = ", ".join(f"{w}: {sum(r.window == w and r.nearest == name and r.feedback == MISSED for r in self.log.records)}"
                           for w in windows)
        return (f"Requests whose nearest card is \"{name}\" that got no answer although the user expected one, by "
                f"window: {missed}. ")

    def _last_window(self, name: str) -> str:
        """The latest window in words; with no answer to judge it says so rather than "0 of 0 right" (run 3 read that as
        "zero correct")."""
        w = self.log.last
        routed = [r for r in self.log.records if r.window == w and r.routed == name]
        answered = [r for r in routed if r.answered]
        if not routed:
            return f"In window {w}: no request was routed to it, so the user judged none of its answers."
        held = len(routed) - len(answered)
        head = f"In window {w}: {len(routed)} requests were routed to it"
        if not answered:
            return (f"{head}; none of its answers reached the user (its answer check or floor held back all "
                    f"{held}), so the user judged none of its answers.")
        right = sum(r.feedback == RIGHT for r in answered)
        tail = f" (its answer check or floor held back the other {held})" if held else ""
        return (f"{head}; {len(answered)} of its answers reached the user{tail}, and the user called {right} of those "
                f"{len(answered)} right.")

    def usage(self, name: str) -> str:
        lines = [f"Usage of \"{name}\", window by window:"]
        last_used = None
        for w in self.log.windows():
            rs = [r for r in self.log.records if r.window == w]
            routed = [r for r in rs if r.routed == name]
            if routed:
                last_used = w
            lines.append(f"window {w}: {len(rs)} requests in all; routed to it {len(routed)}; its answers that reached "
                         f"the user {sum(r.answered for r in routed)}; its card said YES to "
                         f"{sum(name in r.yes for r in rs)}")
        lines.append(f"Last window with a request routed to it: {last_used if last_used is not None else 'none'} "
                     f"(the latest window is {self.log.last}).")
        return "\n".join(lines)

    def scores(self, name: str) -> str:
        lines = [f"The user's feedback on \"{name}\", window by window:"]
        for w in self.log.windows():
            mine = [r for r in self.log.records if r.window == w and r.routed == name and r.answered]
            missed = [r for r in self.log.records if r.window == w and r.nearest == name and r.feedback == MISSED]
            lines.append(f"window {w}: of {len(mine)} answers, {sum(r.feedback == RIGHT for r in mine)} right and "
                         f"{sum(r.feedback == WRONG for r in mine)} wrong; requests whose nearest card is \"{name}\" "
                         f"that got no answer although the user expected one: {len(missed)}")
        return "\n".join(lines)

    def overlaps(self, name: str) -> str:
        both = [r for r in self.log.records if name in r.yes and len(r.yes) > 1]
        if not both:
            return f"No request was claimed by the card of \"{name}\" together with another card."
        lines = [f"Requests that the card of \"{name}\" and another card both said YES to:"]
        others = sorted({o for r in both for o in r.yes if o != name})
        for other in others:
            rs = [r for r in both if other in r.yes]
            per = ", ".join(f"window {w}: {sum(r.window == w for r in rs)}" for w in self.log.windows()
                            if any(r.window == w for r in rs))
            sent = ", ".join(f"to \"{o}\" {sum(r.routed == o for r in rs)}" for o in (name, other))
            fb = ", ".join(f"{k} {sum(r.feedback == k for r in rs)}" for k in (RIGHT, WRONG, MISSED))
            lines.append(f"with \"{other}\": {per} (sent {sent}; the user's feedback: {fb})")
            for r in rs[-N_OVERLAP_EXAMPLES:][::-1]:
                lines.append(f"  - window {r.window}: {_q(r.query)} -> sent to {_q(r.routed)}, answer {_q(r.reply)}, "
                             f"the user said: {_FEEDBACK_TEXT.get(r.feedback, 'nothing')}")
        return "\n".join(lines)

    def near_requests(self, name: str) -> list[Served]:
        """Requests whose nearest card is `name` and that got a wrong answer or no answer, newest first."""
        return [r for r in self.log.records if r.nearest == name and r.feedback in (WRONG, MISSED)][::-1]

    def near(self, name: str) -> tuple[str, list[str]]:
        """(text, the requests shown in order)."""
        rs = self.near_requests(name)
        if not rs:
            return f"Near requests: no request whose nearest card is \"{name}\" got a wrong answer or no answer.", []
        per = ", ".join(f"window {w}: {sum(r.window == w for r in rs)}" for w in self.log.windows()
                        if any(r.window == w for r in rs))
        lines = [f"Near requests: requests whose nearest card is \"{name}\" and that got a wrong answer or no answer: "
                 f"{len(rs)} ({per}). The {min(len(rs), N_NEAR_SHOWN)} newest, numbered:"]
        shown = []
        for i, r in enumerate(rs[:N_NEAR_SHOWN], start=1):
            if r.routed == name:
                how = f"routed to \"{name}\", which answered {_q(r.reply)}"
            else:
                own = self.reply_fn(name, r.query) if self.reply_fn is not None else None
                how = (f"routed to {_q(r.routed)}" if r.routed else "routed to no organ") + (
                    f"; \"{name}\"'s own reply when asked: {_q(own)}" if own is not None else "")
            lines.append(f"{i}. window {r.window}: {_q(r.query)} -- {how}; the user said: "
                         f"{_FEEDBACK_TEXT[r.feedback]}")
            shown.append(r.query)
        return "\n".join(lines), shown

    def unrouted_requests(self, name: str) -> list[Served]:
        """Requests whose nearest card is `name` and that no organ took, newest first."""
        return [r for r in self.log.records if r.nearest == name and r.routed is None][::-1]

    def unrouted(self, name: str) -> tuple[str, list[str]]:
        """(text, the requests shown that the user expected answered). Both kinds are shown: requests the user expected
        answered and requests the user expected no answer to."""
        rs = self.unrouted_requests(name)
        if not rs:
            return f"Unrouted requests: every request whose nearest card is \"{name}\" was taken by an organ.", []
        per = "; ".join(f"window {w}: {sum(r.window == w for r in rs)} "
                        f"({sum(r.window == w and r.feedback == MISSED for r in rs)} the user expected answered)"
                        for w in self.log.windows() if any(r.window == w for r in rs))
        lines = [f"Unrouted requests: requests whose nearest card is \"{name}\" and that no organ took: {len(rs)} "
                 f"({per}). Similarity is the router's retrieval similarity between the request and the card of "
                 f"\"{name}\" (1 is identical). The {min(len(rs), N_NEAR_SHOWN)} newest, numbered:"]
        expected = []
        for i, r in enumerate(rs[:N_NEAR_SHOWN], start=1):
            own = self.reply_fn(name, r.query) if self.reply_fn is not None else None
            said = (_FEEDBACK_TEXT[MISSED] if r.feedback == MISSED
                    else "no answer, and the user expected none" if r.feedback is None else _FEEDBACK_TEXT[r.feedback])
            sim = "unknown" if r.similarity is None else f"{r.similarity:.2f}"
            yes = f"; cards that said YES: {', '.join(r.yes)}" if r.yes else ""
            lines.append(f"{i}. window {r.window}: {_q(r.query)} -- similarity {sim}{yes}"
                         + (f"; \"{name}\"'s own reply when asked: {_q(own)}" if own is not None else "")
                         + f"; the user said: {said}")
            if r.feedback == MISSED:
                expected.append(r.query)
        return "\n".join(lines), expected

    def refused_ok(self, limit: int) -> list[str]:
        """Traffic requests that got no answer and that the user expected no answer to, newest first, unique."""
        seen: set = set()
        out = []
        for r in self.log.records[::-1]:
            if r.feedback is None and not r.answered and r.query not in seen:
                seen.add(r.query)
                out.append(r.query)
        return out[:limit]

    def extension_pool(self, name: str) -> list[str]:
        """Traffic whose nearest card is `name`, newest first, unique, without requests refused with no complaint."""
        seen: set = set()
        out = []
        for r in self.log.records[::-1]:
            if r.nearest == name and r.feedback is not None and r.query not in seen:
                seen.add(r.query)
                out.append(r.query)
        return out


# ---------------------------------------------------------------- actions (fixed code)
@dataclass
class ExtendResult:
    gate_passed: bool
    checkpoint: Optional[str] = None
    info: dict = field(default_factory=dict)


def newly_below(before: dict, after: dict) -> list[str]:
    """Organs that met the user's bars before a change and do not after it."""
    return sorted(k for k, v in after.items() if not meets_bars(v) and k in before and meets_bars(before[k]))


class Actions:
    """Executes what the core chose.

    extend_fn(name, requests, user_answers) -> ExtendResult: label `requests` (the user's answers kept as given), train,
        and run the registration gate. It never replaces anything.
    score_fn(name) -> (correct, n_correct, refused, n_refuse): the served path of the current registry on that organ's
        user certification sets (counts only).
    spawn_fn(name, examples, inputs) -> dict with "learned" and "reason": the ordinary lifecycle for a new skill.
    supply_fn(name) -> [request]: unlabelled requests the user supplies, like the ones the user now sends near that
        organ (as the user supplies unlabelled inputs when a skill is first learned).
    route_with(cards, queries) -> [organ name or None]: the production routing over exactly `cards` (a card update is
        tested with it before it serves).
    """

    def __init__(self, registry, evidence: Evidence, user: SimulatedUser, extend_fn: Optional[Callable] = None,
                 score_fn: Optional[Callable] = None, spawn_fn: Optional[Callable] = None, logger=None,
                 supply_fn: Optional[Callable[[str], list]] = None, route_with: Optional[Callable] = None):
        self.registry, self.evidence, self.user, self.logger = registry, evidence, user, logger
        self.extend_fn, self.score_fn, self.spawn_fn, self.supply_fn = extend_fn, score_fn, spawn_fn, supply_fn
        self.route_with = route_with
        self.answers: dict[str, list] = {}   # organ -> [(request, user's answer or None)]
        self.history: list[dict] = []
        self.spawned = 0

    def _record(self, action: str, name: str, **kw) -> dict:
        row = {"action": action, "organ": name, "window": self.evidence.log.last, **kw}
        self.history.append(row)
        maybe_log(self.logger, "population_action", **row)
        return row

    def retire(self, name: str) -> str:
        done = self.registry.retire(name)
        self._record("retire", name, done=done)
        return f"\"{name}\" was retired: its card left routing; its trained model is kept." if done else \
            f"\"{name}\" was not serving; nothing changed."

    def restore(self, name: str) -> str:
        done = self.registry.restore(name)
        self._record("restore", name, done=done)
        return f"\"{name}\" was restored: its card is back in routing." if done else \
            f"\"{name}\" could not be restored; nothing changed."

    def keep(self, name: str) -> str:
        self._record("keep", name)
        return f"\"{name}\" stays as it is."

    def ask(self, name: str, requests: list[str]) -> str:
        got = [(q, self.user.answer(q)) for q in requests]
        self.answers.setdefault(name, []).extend(got)
        self._record("ask_user", name, requests=list(requests), answered=got)
        return self.answers_text(name)

    def answers_text(self, name: str) -> str:
        got = self.answers.get(name)
        if not got:
            return ""
        lines = ["The user's answers to the requests you asked about:"]
        for i, (q, a) in enumerate(got, start=1):
            lines.append(f"{i}. {_q(q)} -> " + (_q(a) if a is not None else "should be refused (no answer is right)"))
        return "\n".join(lines)

    def supplied(self, name: str) -> list[str]:
        traffic = set(self.evidence.extension_pool(name))
        return [q for q in (self.supply_fn(name) if self.supply_fn else []) if q not in traffic]

    def extension_requests(self, name: str) -> list[str]:
        """Traffic nearest the organ (newest first), then the user's supplied requests."""
        return self.evidence.extension_pool(name) + self.supplied(name)

    def right_answers(self, name: str) -> list[tuple[str, str]]:
        return [(q, a) for q, a in self.answers.get(name, []) if a is not None]

    def extend(self, name: str, n: int) -> str:
        """Train, gate, then replace only if the new organ meets the user's bars for itself and no other serving organ
        that met them before stops meeting them; otherwise the old organ stays. The core is told which condition failed,
        never which items."""
        pool = self.extension_requests(name)[:n]
        report: dict = {"requests": len(pool), "replaced": False}
        if self.extend_fn is None or self.score_fn is None:
            report["reason"] = "extension is not available in this run"
            self._record("extend", name, **report)
            return f"Extending \"{name}\" was not carried out: {report['reason']}. \"{name}\" stays as it is."
        got: ExtendResult = self.extend_fn(name, pool, list(self.answers.get(name, [])))
        report.update(gate_passed=bool(got.gate_passed), checkpoint=got.checkpoint, info=got.info)
        if not got.gate_passed or not got.checkpoint:
            report["reason"] = "the new organ did not pass the registration gate"
        else:
            before = {o.name: list(self.score_fn(o.name)) for o in self.registry.list() if o.name != name}
            self.registry.replace_checkpoint(name, got.checkpoint, note=f"extension, window {self.evidence.log.last}")
            new = list(self.score_fn(name))
            others = {o.name: list(self.score_fn(o.name)) for o in self.registry.list() if o.name != name}
            report.update(new_scores=new, other_scores=others, other_scores_before=before)
            failed = newly_below(before, others)
            if not meets_bars(new):
                report["reason"] = f"the new organ did not meet the user's held-out checks for \"{name}\""
            elif failed:
                report["reason"] = f"with the new organ serving, these organs no longer met the user's checks: {failed}"
            else:
                report["replaced"] = True
            if not report["replaced"]:
                self.registry.revert_checkpoint(name)
        self._record("extend", name, **report)
        if report["replaced"]:
            return (f"Extension of \"{name}\" with {len(pool)} added requests: the new organ passed the registration gate "
                    f"and the user's checks and now serves as \"{name}\"; the old one is kept.")
        return (f"Extension of \"{name}\" with {len(pool)} added requests: not put into service, because "
                f"{report['reason']}. \"{name}\" stays as it was.")

    def card_test_sizes(self, name: str) -> dict:
        card = self.registry.get(name)
        others = [c for c in self.registry.list() if c.name != name]
        return {"n_own": len(card.routing_tests) if card is not None else 0,
                "n_other": sum(len(c.routing_tests) for c in others),
                "n_negative": len(self.evidence.refused_ok(N_CARD_NEGATIVES))}

    def update_card(self, name: str, text: dict, targets: list[str]) -> str:
        """Test a new card text against the current one with the production routing over every serving card; it serves
        only if no group gets worse, it takes no request of another card that the current card did not take, and every
        serving organ then still meets the user's bars. Otherwise the current card stays. `targets` (requests the user
        expected answered that no organ took) are measured and reported; they decide nothing."""
        old = self.registry.get(name)
        report: dict = {"replaced": False, "card": dict(text)}
        if old is None or self.route_with is None:
            report["reason"] = "rewriting cards is not available in this run" if old is not None else \
                f"\"{name}\" is not serving"
            self._record("update_card", name, **report)
            return f"The card of \"{name}\" was not changed: {report['reason']}."
        new = CapabilityCard.from_dict({**old.to_dict(), **{k: text[k] for k in CARD_TEXT_KEYS}})
        others = [c for c in self.registry.list() if c.name != name]
        negatives = self.evidence.refused_ok(N_CARD_NEGATIVES)
        own = list(old.routing_tests)
        theirs = [(c.name, q) for c in others for q in c.routing_tests]
        queries = own + [q for _c, q in theirs] + negatives + list(targets)

        def measure(card) -> dict:
            got = self.route_with(others + [card], queries)
            i = 0
            out: dict = {}
            out["own"] = sum(g == name for g in got[i:i + len(own)]); i += len(own)
            mine = got[i:i + len(theirs)]; i += len(theirs)
            out["others"] = {c.name: sum(g == c.name for (o, _q), g in zip(theirs, mine) if o == c.name) for c in others}
            out["taken"] = sorted(q for (_o, q), g in zip(theirs, mine) if g == name)
            out["negative"] = sum(g is None for g in got[i:i + len(negatives)]); i += len(negatives)
            out["targets"] = sum(g == name for g in got[i:i + len(targets)])
            return out

        before, after = measure(old), measure(new)
        report.update(before=before, after=after, n_own=len(own), n_negative=len(negatives), n_targets=len(targets),
                      n_other={c.name: len(c.routing_tests) for c in others})
        newly_taken = sorted(set(after["taken"]) - set(before["taken"]))
        failed = []
        if after["own"] < before["own"]:
            failed.append(f"the requests the current card was tested with went to \"{name}\" less often "
                          f"({after['own']} of {len(own)}, against {before['own']})")
        if newly_taken:
            failed.append(f"{len(newly_taken)} requests another serving card was tested with now went to \"{name}\"")
        worse = [c for c in others if after["others"][c.name] < before["others"][c.name]]
        if worse:
            failed.append("requests of " + ", ".join(f'\"{c.name}\"' for c in worse) + " reached their own organ "
                          "less often")
        if after["negative"] < before["negative"]:
            failed.append(f"requests the user expected no answer to went to no organ less often ({after['negative']} "
                          f"of {len(negatives)}, against {before['negative']})")
        if not failed and self.score_fn is not None:
            others_before = {c.name: list(self.score_fn(c.name)) for c in others}
            self.registry.replace_card_text(name, text, note=f"card update, window {self.evidence.log.last}")
            scores = {c.name: list(self.score_fn(c.name)) for c in self.registry.list()}
            report.update(scores=scores, other_scores_before=others_before)
            below = ([name] if not meets_bars(scores[name]) else []) + newly_below(
                others_before, {k: v for k, v in scores.items() if k != name})
            if below:
                failed.append(f"with the new card, these organs no longer met the user's held-out checks: {below}")
                self.registry.revert_card_text(name)
        elif not failed:
            self.registry.replace_card_text(name, text, note=f"card update, window {self.evidence.log.last}")
        report["replaced"] = not failed
        if failed:
            report["reason"] = "; ".join(failed)
        self._record("update_card", name, **report)
        measured = (f"Routing test (current card -> new card): requests the current card was tested with that went to "
                    f"\"{name}\": {before['own']} -> {after['own']} of {len(own)}; requests other serving cards were "
                    f"tested with that reached their own organ: {sum(before['others'].values())} -> "
                    f"{sum(after['others'].values())} of {len(theirs)}, and that went to \"{name}\": "
                    f"{len(before['taken'])} -> {len(after['taken'])}; requests the user expected no answer to that went "
                    f"to no organ: {before['negative']} -> {after['negative']} of {len(negatives)}. Requests listed "
                    f"under \"Unrouted requests\" that the user expected answered and that would go to \"{name}\": "
                    f"{before['targets']} -> {after['targets']} of {len(targets)}.")
        if report["replaced"]:
            return f"The new card of \"{name}\" passed and now serves; the old card is kept in its version file. {measured}"
        return f"The new card of \"{name}\" was not put into service, because {report['reason']}. The current card stays. " \
            f"{measured}"

    def spawn(self, name: str) -> str:
        examples = self.right_answers(name)
        report: dict = {"examples": len(examples)}
        if self.spawn_fn is None:
            report.update(learned=False, reason="spawning is not available in this run")
        else:
            self.spawned += 1
            new = f"{name}_spawn{self.spawned}"
            inputs = [q for q in self.extension_requests(name) if q not in {e[0] for e in examples}]
            got = dict(self.spawn_fn(new, examples, inputs))
            report.update(new_name=new, **got)
        self._record("spawn", name, **report)
        if report.get("learned"):
            return f"A new organ \"{report['new_name']}\" was learned from the user's answers and now serves."
        return f"No new organ was put into service: {report.get('reason')}. \"{name}\" stays as it is."


# ---------------------------------------------------------------- the review loop
class PopulationReview:
    """Every organ once: serving ones, then retired ones. Each step is one decision of the core.
    `make_decider(name)` returns the organ's `decide.Decider`."""

    def __init__(self, core, evidence: Evidence, actions: Actions, make_decider: Callable, logger=None,
                 max_steps: int = MAX_STEPS, n_train_fn: Optional[Callable[[str], int]] = None):
        self.core, self.evidence, self.actions, self.make_decider = core, evidence, actions, make_decider
        self.logger, self.max_steps, self.n_train_fn = logger, max_steps, n_train_fn

    def review_all(self) -> list[dict]:
        serving, retired = self.evidence.names()
        return [self.review(n) for n in serving + retired]

    def _fields(self, name: str, shown: list[str]) -> dict:
        return {"name": name, "status": self.evidence.status(name), "last": self.evidence.log.last,
                "overview": self.evidence.overview(), "shown": ("\n" + "\n\n".join(shown) + "\n") if shown else ""}

    def _menu(self, name: str, looked: set, steps: int, near_listed: list, tried: set) -> list:
        f = {"name": name}
        menu = []
        if steps < self.max_steps:
            for key, text in (("usage", pp.LOOK_USAGE), ("scores", pp.LOOK_SCORES), ("overlaps", pp.LOOK_OVERLAPS),
                              ("near", pp.LOOK_NEAR), ("unrouted", pp.LOOK_UNROUTED)):
                if key not in looked:
                    menu.append((("look", key), text.format(**f)))
            if near_listed and "ask" not in tried:
                menu.append((("ask", None), pp.ASK))
        if self.evidence.status(name) == "retired":
            return menu + [(("restore", None), pp.RESTORE.format(**f)), (("leave", None), pp.LEAVE_RETIRED.format(**f))]
        menu += [(("keep", None), pp.KEEP.format(**f)), (("retire", None), pp.RETIRE.format(**f))]
        can_extend = self.actions.extend_fn is not None and self.actions.score_fn is not None
        if can_extend and "extend" not in tried and self.actions.extension_requests(name):
            menu.append((("extend", None), pp.EXTEND.format(**f)))
        if self.actions.route_with is not None and "card" not in tried and "unrouted" in looked:
            menu.append((("update_card", None), pp.UPDATE_CARD.format(**f)))
        if self.actions.spawn_fn is not None and "spawn" not in tried and self.actions.right_answers(name):
            menu.append((("spawn", None), pp.SPAWN.format(**f)))
        return menu

    def review(self, name: str) -> dict:
        decider = self.make_decider(name)
        report: dict = {"organ": name, "status": self.evidence.status(name), "steps": [], "outcome": None}
        shown: list[str] = []
        looked: set = set()
        tried: set = set()
        near_listed: list = []
        unrouted_expected: list = []
        steps = 0
        while True:
            menu = self._menu(name, looked, steps, near_listed, tried)
            fields = self._fields(name, shown)
            n = len(report["steps"]) + 1
            try:
                kind, which = decider.menu(self.core, "population", pp.REVIEW_TEMPLATE, menu, self.logger, n, fields)
            except NoDecision as exc:
                report["steps"].append({"action": None, "raw": exc.raw, "offered": [a for a, _d in menu]})
                report["outcome"] = "NO_DECISION"
                maybe_log(self.logger, "population_review", **report)
                return report
            step = {"action": kind, "which": which, "offered": [a for a, _d in menu]}
            if decider.records:
                step["reasoning"] = decider.records[-1].get("reasoning")
            report["steps"].append(step)
            if kind == "look":
                looked.add(which)
                steps += 1
                if which == "near":
                    text, near_listed = self.evidence.near(name)
                elif which == "unrouted":
                    text, unrouted_expected = self.evidence.unrouted(name)
                else:
                    text = getattr(self.evidence, which)(name)
                shown.append(text)
                continue
            if kind == "ask":
                tried.add("ask")
                steps += 1
                try:
                    count = decider.whole(self.core, "population_ask", pp.ASK_COUNT_TEMPLATE, 1, len(near_listed),
                                          self.logger, n, {**fields, "available": len(near_listed)})
                except NoDecision as exc:
                    step["result"] = f"NO_DECISION on the count ({exc.raw!r}); nothing asked"
                    shown.append("You did not give a readable number, so the user was not asked.")
                    continue
                step["count"] = count
                answers = self.actions.ask(name, near_listed[:count])
                step["result"] = answers
                shown = [s for s in shown if not s.startswith("The user's answers")] + [answers]
                continue
            if kind in ("keep", "retire", "restore", "leave"):
                result = {"keep": self.actions.keep, "retire": self.actions.retire, "restore": self.actions.restore,
                          "leave": self.actions.keep}[kind](name)
                step["result"] = result
                report["outcome"] = kind
                break
            if kind == "extend":
                tried.add("extend")
                pool = self.actions.extension_requests(name)
                traffic, supplied = self.evidence.extension_pool(name), self.actions.supplied(name)

                def listed(xs: list) -> str:
                    return "\n".join(f"- {_q(q)}" for q in xs[:N_POOL_SHOWN])

                pool_text = (f"{len(traffic)} requests from traffic are available"
                             + (f"; the newest {min(len(traffic), N_POOL_SHOWN)}:\n{listed(traffic)}" if traffic else ".")
                             + (f"\nThe user has also supplied {len(supplied)} unlabelled requests like the ones now "
                                f"sent near \"{name}\"; the first {min(len(supplied), N_POOL_SHOWN)}:\n{listed(supplied)}"
                                if supplied else "\nThe user has supplied no further requests."))
                try:
                    count = decider.whole(self.core, "population_extend", pp.EXTEND_COUNT_TEMPLATE, 1, len(pool),
                                          self.logger, n, {**fields, "pool_text": pool_text,
                                                           "n_train": self._n_train(name)})
                except NoDecision as exc:
                    step["result"] = f"NO_DECISION on the count ({exc.raw!r}); nothing trained"
                    shown.append("You did not give a readable number, so nothing was trained.")
                    continue
                step["count"] = count
                result = self.actions.extend(name, count)
                step["result"] = result
                shown.append(result)
                if self.actions.history[-1].get("replaced"):
                    report["outcome"] = "extended"
                    break
                continue
            if kind == "update_card":
                tried.add("card")
                card, why = self._write_card(decider, name, fields, n)
                step["card"] = card
                if card is None:
                    step["result"] = f"NO_DECISION on the card ({why}); nothing changed"
                    shown.append(f"Your card could not be read ({why}), so the card of \"{name}\" was not changed.")
                    continue
                result = self.actions.update_card(name, card, unrouted_expected)
                step["result"] = result
                shown.append(result)
                if self.actions.history[-1].get("replaced"):
                    report["outcome"] = "card_updated"
                    break
                continue
            if kind == "spawn":
                tried.add("spawn")
                result = self.actions.spawn(name)
                step["result"] = result
                shown.append(result)
                if self.actions.history[-1].get("learned"):
                    report["outcome"] = "spawned"
                    break
                continue
            raise ValueError(f"unknown action {kind!r}")
        maybe_log(self.logger, "population_review", **report)
        return report

    def _write_card(self, decider, name: str, fields: dict, n: int) -> tuple[Optional[dict], Optional[str]]:
        """The core's new card text, reasoned first like every decision when the decider reasons; (None, why) if no
        readable card came back. Code never edits what the core wrote."""
        from organism.core.prompts import CARD_MATCH_SYSTEM_PROMPT
        from organism.loop.core_owned import read_card
        from organism.loop.reask import ask_until

        card = self.evidence.registry.get(name)
        base = pp.UPDATE_CARD_TEMPLATE.format(
            router_instructions=CARD_MATCH_SYSTEM_PROMPT,
            card=json.dumps({k: getattr(card, k) for k in CARD_TEXT_KEYS}, ensure_ascii=False),
            **self.actions.card_test_sizes(name), **fields)
        thought = None
        if decider.reasoned:
            thought = self.core.generate(f"{base}\n{pp.CARD_REASON_REQUEST}\n", temperature=0.0,
                                         max_new_tokens=CARD_REASON_TOKENS)
        prompt = base + (pp.CARD_FINAL.format(reasoning=thought) if thought is not None
                         else "\nOutput only the JSON object.\n")
        value, raw, sent, rejected = ask_until(self.core, prompt, read_card, CARD_WRITE_TOKENS,
                                               max(1, int(getattr(decider, "attempts", 1))))
        maybe_log(self.logger, "core_decision", kind="population_card", round=n, prompt=sent, raw_output=raw,
                  parsed=value, choice=value, consumed=value is not None, reasoning=thought, rejected=rejected)
        if value is None:
            return None, read_card(raw)[1]
        return value, None

    def _n_train(self, name: str) -> int:
        if self.n_train_fn is not None:
            return int(self.n_train_fn(name))
        card = self.evidence.registry.card(name)
        return int(card.n_train) if card is not None else 0
