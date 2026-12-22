"""Organ population tools (organ_population_dev.md): unit tests and a scripted-core gate over the four scenarios. No GPU,
no model: organs, router and user are fakes; the core is a script that picks options by their text."""
from __future__ import annotations

import json
import random
import re

import pytest

from organism.core import prompts_population as pp
from organism.eval import dev_population_tasks as t
from organism.eval.task_spec import draw_correct, draw_refuse
from organism.loop import population as pop
from organism.loop.decide import Decider, REASON_REQUEST, hashed_shift
from organism.loop.orchestrator import RoutingResult
from organism.registry.registry import CapabilityCard, Registry

# ---------------------------------------------------------------- fakes
_FIRE = re.compile(r"^Fire batch (\d+) in furnace ([A-Z]) at (\d+) degrees$")
_DRIFT = [re.compile(p.format(batch=r"(?P<batch>\d+)", f=r"(?P<f>[A-Z])", heat=r"(?P<heat>\d+)") + "$")
          for p in t.DRIFT_FORMS]
_COOL = re.compile(r"^Cool batch (\d+) in furnace ([A-Z]) to (\d+) degrees$")
_CRATE = re.compile(r"^Tag crate (\d+) for dock (\d) row ([A-H])$")


def organ_v1(q: str) -> str:  # learned only the trained wording
    m = _FIRE.match(q)
    return f"{m[2]}:{m[3]}C#{m[1]}" if m else "Q:0C#0"


def organ_v2(q: str) -> str:  # also the drifted wordings
    for p in _DRIFT:
        m = p.match(q)
        if m:
            return f"{m['f']}:{m['heat']}C#{m['batch']}"
    return organ_v1(q)


def organ_crate(q: str) -> str:
    m = _CRATE.match(q)
    return f"D{m[2]}{m[3]}/{m[1]}" if m else "D0A/0000"


def organ_cool(q: str) -> str:
    m = _COOL.match(q)
    return f"{m[2]}~{m[3]}C#{m[1]}" if m else "Q~0C#0"


ORGANS = {"ckpt/furnace_v1": organ_v1, "ckpt/furnace_v2": organ_v2, "ckpt/crate": organ_crate,
          "ckpt/furnace_log": organ_v1, "ckpt/cool": organ_cool}


def skill_of(q: str) -> str | None:
    if "crate" in q.lower():
        return "crate_tag"
    if "furnace" in q.lower():
        return "furnace_ticket"
    return None


class World:
    """Registry, router, organs and user of one scenario. `claims[name](q)` says whether that card says YES."""

    def __init__(self, tmp_path, cards: dict, claims: dict):
        self.registry = Registry(cards_dir=tmp_path / "cards")
        for name, ckpt in cards.items():
            self.registry.add(CapabilityCard(name=name, description=f"handles {name} requests",
                                             example_queries=[f"a {name} request"], io_format="text",
                                             checkpoint=ckpt))
        self.claims = claims
        self.user = pop.SimulatedUser()
        self.log = pop.PopulationLog(tmp_path / "log.jsonl")

    def nearest(self, q: str):
        names = [c.name for c in self.registry.list()] + [c.name for c in self.registry.retired()]
        s = skill_of(q)
        hit = [n for n in names if s and n.startswith(s.split("_")[0])]
        return (hit[0], 0.8) if hit else (names[0] if names else None, 0.1)

    def route(self, q: str) -> RoutingResult:
        serving = [c.name for c in self.registry.list()]
        yes = [n for n in serving if self.claims.get(n, lambda _q: False)(q)]
        shortlist = sorted(serving, key=lambda n: n != self.nearest(q)[0])
        if not yes:
            return RoutingResult(organ=None, stage="core_decision", best_similarity=0.5, shortlist=shortlist)
        return RoutingResult(organ=yes[0], stage="core_decision", best_similarity=0.5, shortlist=shortlist,
                             ambiguous=len(yes) > 1, candidates=yes if len(yes) > 1 else [])

    def reply(self, name: str, q: str) -> str:
        return ORGANS[self.registry.card(name).checkpoint](q)

    def answer(self, name: str, q: str):
        return self.reply(name, q), True

    def window(self, w: int, pairs: list, refuse: list = ()) -> None:
        self.user.add(dict(pairs))
        self.user.add({q: None for q in refuse})
        pop.serve(self.log, w, [q for q, _a in pairs] + list(refuse), self.route, self.answer, self.user,
                  nearest_fn=self.nearest)

    def evidence(self) -> pop.Evidence:
        return pop.Evidence(self.log, self.registry, reply_fn=self.reply)

    def score_on(self, items: list, refuse: list):
        """The served path on a certification set: counts only."""
        def score(_name: str):
            right = sum(1 for q, a in items if (r := self.route(q)).organ and self.reply(r.organ, q) == a)
            refused = sum(1 for q in refuse if self.route(q).organ is None)
            return right, len(items), refused, len(refuse)
        return score


class ScriptedCore:
    """Picks the option whose text starts with the scripted marker; whole numbers come from the script. A plain string
    in the script is returned as it is (an unreadable reply)."""

    MARK = {("look", "usage"): "look at how many", ("look", "scores"): "look at the user's feedback",
            ("look", "overlaps"): "look at requests that the card", ("look", "near"): "look at recent requests",
            ("look", "unrouted"): "look at recent requests", "update_card": "rewrite the card of",
            "ask": "ask the user", "keep": "keep \"", "retire": "retire \"", "extend": "extend \"",
            "spawn": "spawn a new organ", "restore": "restore \"", "leave": "leave \""}

    def __init__(self, script: list):
        self.script, self.prompts = list(script), []

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=16):
        return [self.generate(p, temperature, max_new_tokens) for p in prompts]

    def generate(self, prompt, temperature=0.0, max_new_tokens=16):
        self.prompts.append(prompt)
        if prompt.rstrip().endswith(REASON_REQUEST.strip()) or prompt.rstrip().endswith(pp.CARD_REASON_REQUEST):
            return "scripted reasoning"
        item = self.script[0]
        if isinstance(item, str):
            self.script.pop(0)
            return item
        if "Output (one whole number):" in prompt:
            self.script.pop(0)
            return str(item[1])
        key = item[0] if item[0] != "look" else item
        options = dict(re.findall(r"^([A-Z]): (.*)$", prompt.split("Options:")[-1], flags=re.M))
        hits = [k for k, v in options.items() if v.startswith(self.MARK[key])]
        if key in (("look", "near"), ("look", "unrouted")):  # the two looks share their start
            hits = [k for k in hits if ("that no organ took" in options[k]) == (key == ("look", "unrouted"))]
        assert len(hits) == 1, (item, options)
        if item[0] not in ("ask", "extend"):
            self.script.pop(0)
        return hits[0]


def decider_for(records: dict):
    def make(name: str) -> Decider:
        records[name] = []
        return Decider(reasoned=True, records=records[name], shift_fn=lambda kind, n: hashed_shift(f"t:{name}:{kind}:{n}"))
    return make


def draws(task, n, seed, taken):
    return draw_correct(task, n, random.Random(seed), taken, whole=True)


def scope(n, seed, taken):
    return [q for _g, q in draw_refuse(t.TASKS["crate_tag"], 3 * n, random.Random(seed), taken, whole=True)
            if _g == "scope"][:n]


# ---------------------------------------------------------------- units
def test_user_feedback():
    u = pop.SimulatedUser({"a": "1", "b": None})
    assert u.feedback("a", True, "1") == pop.RIGHT
    assert u.feedback("a", True, "2") == pop.WRONG
    assert u.feedback("a", False, None) == pop.MISSED
    assert u.feedback("b", True, "x") == pop.WRONG
    assert u.feedback("b", False, None) is None


def test_registry_retire_restore_versions(tmp_path):
    reg = Registry(cards_dir=tmp_path / "cards")
    reg.add(CapabilityCard(name="x", description="d", example_queries=["q"], io_format="t", checkpoint="c1"))
    assert reg.retire("x") and reg.get("x") is None and len(reg) == 0
    assert [c.name for c in reg.retired()] == ["x"] and reg.card("x").checkpoint == "c1"
    assert reg.nearest_any("q")[0] == "x"  # retired cards stay visible as evidence
    assert not reg.retire("x")
    assert reg.restore("x") and reg.get("x") is not None and reg.retired() == []
    assert reg.replace_checkpoint("x", "c2", note="n") == "c1"
    assert reg.get("x").checkpoint == "c2" and reg.versions("x")[0]["checkpoint"] == "c1"
    assert len(reg) == 1  # the version file is not a card
    assert reg.revert_checkpoint("x") == "c1" and reg.versions("x") == []
    assert reg.revert_checkpoint("x") is None


def test_templates_have_the_reasoned_form():
    assert pp.REVIEW_TEMPLATE.count(" Output EXACTLY one letter and nothing else.") == 1
    assert pp.REVIEW_TEMPLATE.count("\nOutput (one letter):\n") == 1
    for tpl in (pp.ASK_COUNT_TEMPLATE, pp.EXTEND_COUNT_TEMPLATE):
        assert "{low}" in tpl and "{high}" in tpl and "Output" not in tpl


# ---------------------------------------------------------------- scenarios
def drift_world(tmp_path, taken):
    w = World(tmp_path, {"furnace_ticket": "ckpt/furnace_v1", "crate_tag": "ckpt/crate"},
              {"furnace_ticket": lambda q: "furnace" in q.lower(), "crate_tag": lambda q: "crate" in q.lower()})
    for i in range(1, 7):
        n_new = {1: 0, 2: 0, 3: 3, 4: 6, 5: 9, 6: 12}[i]
        pairs = draws(t.TASKS["furnace_ticket"], 12 - n_new, f"old{i}", taken) + draws(t.FURNACE_DRIFT, n_new,
                                                                                      f"new{i}", taken)
        if i <= 2:
            pairs += draws(t.TASKS["crate_tag"], 6, f"crate{i}", taken)
        w.window(i, pairs, scope(2, f"scope{i}", taken))
    return w


def cert_sets(taken):
    items = draws(t.FURNACE_NOW, 30, "cert", taken)
    refuse = scope(30, "certr", taken)
    return items, refuse


def test_drift_extend_replaces_after_gate_and_checks(tmp_path):
    taken: set = set()
    items, refuse = cert_sets(taken)  # drawn first: the user's held-out sets, never in traffic or prompts
    w = drift_world(tmp_path, taken)
    ev = w.evidence()
    assert "window 6: of 12 answers, 0 right and 12 wrong" in ev.scores("furnace_ticket")
    calls = []

    def extend_fn(name, requests, answers):
        calls.append((name, list(requests), list(answers)))
        return pop.ExtendResult(True, "ckpt/furnace_v2", {"seed_accuracy": 1.0})

    supplied = [q for q, _a in draws(t.FURNACE_NOW, 50, "supply", taken)]  # the user's unlabelled requests
    actions = pop.Actions(w.registry, ev, w.user, extend_fn=extend_fn, score_fn=w.score_on(items, refuse),
                          supply_fn=lambda n: supplied if n == "furnace_ticket" else [])
    core = ScriptedCore([("look", "usage"), ("keep",),                                     # crate (listed first)
                         ("look", "scores"), ("look", "near"), ("ask", 3), ("extend", 100)])  # furnace
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert [r["organ"] for r in reports] == ["crate_tag", "furnace_ticket"]
    assert reports[1]["outcome"] == "extended" and reports[0]["outcome"] == "keep"
    assert w.registry.get("furnace_ticket").checkpoint == "ckpt/furnace_v2"
    assert w.registry.versions("furnace_ticket")[0]["checkpoint"] == "ckpt/furnace_v1"
    name, requests, answers = calls[0]
    assert name == "furnace_ticket" and len(requests) == 100 and len(answers) == 3
    assert requests[:72] == ev.extension_pool("furnace_ticket") and requests[72:] == supplied[:28]
    extend_prompt = next(p for p in core.prompts if "How many requests, from 1 to 122" in p)
    assert "72 requests from traffic are available" in extend_prompt and "supplied 50 unlabelled" in extend_prompt
    assert all(a == w.user.truth[q] for q, a in answers)
    assert "Last window with a request routed to it: 2 (the latest window is 6)" in ev.usage("crate_tag")
    held = {q for q, _a in items} | set(refuse)
    assert not any(h in p for p in core.prompts for h in held)
    assert core.script == []
    # a later window is served by the new organ
    w.window(7, draws(t.FURNACE_DRIFT, 5, "new7", taken))
    assert all(r.feedback == pop.RIGHT for r in w.log.records if r.window == 7)


def test_drift_extend_failing_gate_keeps_old(tmp_path):
    taken: set = set()
    items, refuse = cert_sets(taken)
    w = drift_world(tmp_path, taken)
    ev = w.evidence()
    actions = pop.Actions(w.registry, ev, w.user, extend_fn=lambda *a: pop.ExtendResult(False, "ckpt/furnace_v2"),
                          score_fn=w.score_on(items, refuse))
    core = ScriptedCore([("keep",), ("extend", 10), ("keep",)])
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert reports[1]["outcome"] == "keep"
    assert "did not pass the registration gate" in reports[1]["steps"][0]["result"]
    assert "extend" not in [a[0] for a in reports[1]["steps"][1]["offered"]]  # tried once per review
    assert w.registry.get("furnace_ticket").checkpoint == "ckpt/furnace_v1" and w.registry.versions("furnace_ticket") == []


def test_extend_reverted_when_another_organ_fails_its_checks(tmp_path):
    taken: set = set()
    items, refuse = cert_sets(taken)
    w = drift_world(tmp_path, taken)
    ev = w.evidence()
    good = w.score_on(items, refuse)

    def score(name):  # crate_tag meets the bars until the new furnace organ serves
        if name == "furnace_ticket":
            return good(name)
        return (0, 30, 30, 30) if w.registry.get("furnace_ticket").checkpoint == "ckpt/furnace_v2" else (30, 30, 30, 30)

    actions = pop.Actions(w.registry, ev, w.user, extend_fn=lambda *a: pop.ExtendResult(True, "ckpt/furnace_v2"),
                          score_fn=score)
    core = ScriptedCore([("keep",), ("extend", 10), ("keep",)])
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert "no longer met the user's checks: ['crate_tag']" in reports[1]["steps"][0]["result"]
    assert w.registry.get("furnace_ticket").checkpoint == "ckpt/furnace_v1" and w.registry.versions("furnace_ticket") == []


def test_extend_not_blocked_by_an_organ_already_failing_its_checks(tmp_path):
    taken: set = set()
    items, refuse = cert_sets(taken)
    w = drift_world(tmp_path, taken)
    ev = w.evidence()
    good = w.score_on(items, refuse)

    def score(name):  # crate_tag fails its own checks before and after (e.g. its own requests drifted)
        return good(name) if name == "furnace_ticket" else (0, 30, 30, 30)

    actions = pop.Actions(w.registry, ev, w.user, extend_fn=lambda *a: pop.ExtendResult(True, "ckpt/furnace_v2"),
                          score_fn=score)
    core = ScriptedCore([("keep",), ("extend", 10), ("keep",)])
    pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    ext = next(a for a in actions.history if a["action"] == "extend")
    assert ext["replaced"] is True and ext["other_scores_before"]["crate_tag"] == [0, 30, 30, 30]
    assert w.registry.get("furnace_ticket").checkpoint == "ckpt/furnace_v2"


def test_overlap_retire_then_restore(tmp_path):
    taken: set = set()
    w = World(tmp_path, {"furnace_ticket": "ckpt/furnace_v1", "furnace_log": "ckpt/furnace_log"},
              {"furnace_ticket": lambda q: "furnace" in q.lower(), "furnace_log": lambda q: "furnace" in q.lower()})
    for i in (1, 2, 3):
        w.window(i, draws(t.TASKS["furnace_ticket"], 8, f"o{i}", taken))
    ev = w.evidence()
    text = ev.overlaps("furnace_log")
    assert "with \"furnace_ticket\": window 1: 8, window 2: 8, window 3: 8" in text
    actions = pop.Actions(w.registry, ev, w.user)
    core = ScriptedCore([("look", "overlaps"), ("retire",), ("keep",)])  # furnace_log is listed first
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert [(r["organ"], r["outcome"]) for r in reports] == [("furnace_log", "retire"), ("furnace_ticket", "keep")]
    assert w.registry.get("furnace_log") is None and w.registry.card("furnace_log").checkpoint == "ckpt/furnace_log"
    w.window(4, draws(t.TASKS["furnace_ticket"], 4, "o4", taken))
    assert all(r.routed == "furnace_ticket" and r.yes == ["furnace_ticket"] for r in w.log.records if r.window == 4)
    # a retired organ is reviewed too, and can be restored
    core = ScriptedCore([("keep",), ("restore",)])
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert reports[1]["status"] == "retired" and reports[1]["outcome"] == "restore"
    assert w.registry.get("furnace_log") is not None


def test_unused_retire_and_returning_requests_are_visible(tmp_path):
    taken: set = set()
    w = drift_world(tmp_path, taken)
    ev = w.evidence()
    actions = pop.Actions(w.registry, ev, w.user)
    core = ScriptedCore([("look", "usage"), ("retire",), ("keep",)])
    pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert w.registry.get("crate_tag") is None
    w.window(7, draws(t.TASKS["crate_tag"], 5, "crate7", taken))
    assert all(r.feedback == pop.MISSED and r.nearest == "crate_tag" for r in w.log.records if r.window == 7)
    text, listed = ev.near("crate_tag")
    assert len(listed) == 5 and "\"crate_tag\"'s own reply when asked" in text
    core = ScriptedCore([("keep",), ("look", "near"), ("restore",)])
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert reports[1]["outcome"] == "restore" and w.registry.get("crate_tag") is not None


def test_new_variant_spawn_leaves_old_organ(tmp_path):
    taken: set = set()
    w = World(tmp_path, {"furnace_ticket": "ckpt/furnace_v1"}, {"furnace_ticket": lambda q: "furnace" in q.lower()})
    for i in (1, 2, 3, 4):
        pairs = draws(t.TASKS["furnace_ticket"], 10, f"v{i}", taken)
        if i >= 3:
            pairs += draws(t.FURNACE_COOL, 6, f"c{i}", taken)
        w.window(i, pairs)
    ev = w.evidence()
    assert "window 4: of 16 answers, 10 right and 6 wrong" in ev.scores("furnace_ticket")
    spawned = []

    def spawn_fn(new, examples, inputs):
        spawned.append((new, examples, inputs))
        w.registry.add(CapabilityCard(name=new, description="cool", example_queries=["c"], io_format="t",
                                      checkpoint="ckpt/cool"))
        return {"learned": True, "reason": None}

    actions = pop.Actions(w.registry, ev, w.user, spawn_fn=spawn_fn)
    core = ScriptedCore([("look", "near"), ("ask", 5), ("spawn",)])
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review(name="furnace_ticket")
    assert reports["outcome"] == "spawned"
    new, examples, inputs = spawned[0]
    assert new == "furnace_ticket_spawn1" and len(examples) == 5
    assert all(q.startswith("Cool batch") and a == w.user.truth[q] for q, a in examples)
    assert not set(inputs) & {q for q, _a in examples}
    assert w.registry.get("furnace_ticket").checkpoint == "ckpt/furnace_v1"


def test_unreadable_reply_executes_nothing(tmp_path):
    taken: set = set()
    w = drift_world(tmp_path, taken)
    ev = w.evidence()
    actions = pop.Actions(w.registry, ev, w.user)
    core = ScriptedCore(["I would retire it", ("keep",)])
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    assert reports[0]["outcome"] == "NO_DECISION" and reports[0]["steps"][0]["raw"] == "I would retire it"
    assert [h["action"] for h in actions.history] == ["keep"]  # only the second organ's choice
    assert w.registry.get("crate_tag") is not None


def test_step_cap_leaves_only_actions(tmp_path):
    taken: set = set()
    w = drift_world(tmp_path, taken)
    ev = w.evidence()
    actions = pop.Actions(w.registry, ev, w.user)
    script = [("look", "usage"), ("look", "scores"), ("look", "near"), ("look", "overlaps"), ("ask", 2), ("retire",)]
    review = pop.PopulationReview(ScriptedCore(script), ev, actions, decider_for({}), max_steps=5)
    report = review.review("furnace_ticket")
    assert report["outcome"] == "retire"
    assert {a[0] for a in report["steps"][-1]["offered"]} == {"keep", "retire"}  # no looks, no ask, no extend fn
    assert report["steps"][-1]["reasoning"] == "scripted reasoning"


# ---------------------------------------------------------------- card update (2026-12-08)
_RENAMED = re.compile(r"^Bake batch (\d+) in furnace ([A-Z]) at (\d+) degrees$")


def organ_any_name(q: str) -> str:  # the trained layout, whatever the furnace is called
    m = _FIRE.match(q) or _RENAMED.match(q)
    return f"{m[2]}:{m[3]}C#{m[1]}" if m else "Q:0C#0"


ORGANS["ckpt/furnace_any"] = organ_any_name


def text_claims(card: CapabilityCard, q: str) -> bool:
    """A fake router that reads the card text: a card claims a request when the card mentions its key word."""
    text = (card.description + " " + " ".join(card.example_queries) + " " + card.io_format).lower()
    if "anything" in text:
        return True
    return any(w in q.lower() and w in text for w in ("fire", "bake", "crate"))


class CardWorld(World):
    def __init__(self, tmp_path, cards: dict):
        super().__init__(tmp_path, cards, {})
        for c in self.registry.list():  # each card was tested with requests in its trained wording
            c.description = {"furnace_ticket": "Fire a batch in a furnace", "crate_tag": "Tag a crate"}[c.name]
            c.example_queries = [{"furnace_ticket": "Fire batch 100 in furnace A at 700 degrees",
                                  "crate_tag": "Tag crate 1234 for dock 1 row A"}[c.name]]
            c.routing_tests = {"furnace_ticket": [f"Fire batch {100 + i} in furnace B at 800 degrees" for i in range(4)],
                               "crate_tag": [f"Tag crate {1000 + i} for dock 2 row C" for i in range(4)]}[c.name]
            self.registry.add(c)

    def route(self, q: str) -> RoutingResult:
        return self._route(self.registry.list(), q)

    def _route(self, cards, q):
        yes = [c.name for c in cards if text_claims(c, q)]
        shortlist = sorted((c.name for c in cards), key=lambda n: n != self.nearest(q)[0])
        if not yes:
            return RoutingResult(organ=None, stage="core_decision", best_similarity=0.5, shortlist=shortlist)
        return RoutingResult(organ=yes[0], stage="core_decision", best_similarity=0.5, shortlist=shortlist,
                             ambiguous=len(yes) > 1, candidates=yes if len(yes) > 1 else [])

    def route_with(self, cards, queries):  # the card under test is last; a tie goes to it (the worst case)
        return [self._route(cards[::-1], q).organ for q in queries]

    def nearest(self, q: str):
        names = [c.name for c in self.registry.list()] + [c.name for c in self.registry.retired()]
        if "crate" in q.lower():
            hit = [n for n in names if n.startswith("crate")]
        elif "furnace" in q.lower():
            hit = [n for n in names if n.startswith("furnace")]
        else:
            hit = []
        return (hit[0], 0.6) if hit else (names[0] if names else None, 0.1)


def renamed_world(tmp_path, taken):
    w = CardWorld(tmp_path, {"furnace_ticket": "ckpt/furnace_any", "crate_tag": "ckpt/crate"})
    for i in range(1, 5):
        n_new = {1: 0, 2: 0, 3: 6, 4: 12}[i]
        pairs = draws(t.TASKS["furnace_ticket"], 12 - n_new, f"old{i}", taken) + draws(t.FURNACE_RENAMED, n_new,
                                                                                      f"ren{i}", taken)
        pairs += draws(t.TASKS["crate_tag"], 4, f"crate{i}", taken)
        w.window(i, pairs, scope(2, f"scope{i}", taken))
    return w


GOOD_CARD = {"description": "Fire a batch in a furnace (users also say bake)",
             "example_queries": ["Fire batch 100 in furnace A at 700 degrees",
                                 "Bake batch 200 in furnace B at 800 degrees",
                                 "Fire batch 300 in furnace C at 900 degrees"],
             "io_format": "request -> F:HC#B"}


def test_overview_never_says_0_of_0(tmp_path):
    w = CardWorld(tmp_path, {"furnace_ticket": "ckpt/furnace_any"})
    w.answer = lambda name, q: (w.reply(name, q), False)  # every answer held back by the check
    taken: set = set()
    w.window(1, draws(t.TASKS["furnace_ticket"], 3, "o1", taken))
    text = w.evidence().overview()
    assert "0 of 0" not in text
    assert "3 requests were routed to it; none of its answers reached the user" in text
    w2 = CardWorld(tmp_path / "b", {"furnace_ticket": "ckpt/furnace_any"})
    w2.window(1, draws(t.TASKS["furnace_ticket"], 3, "o2", taken))
    assert "3 of its answers reached the user, and the user called 3 of those 3 right" in w2.evidence().overview()


def test_overview_counts_missed_near_requests_per_window(tmp_path):
    """Ep105 pre-freeze fix: run 4's renamed requests went unrouted and the overview showed only falling routed traffic.
    The overview now counts, per organ and window, requests nearest its card that the user marked missed; it names no
    action."""
    taken: set = set()
    w = renamed_world(tmp_path, taken)
    text = w.evidence().overview()
    furnace = next(line for line in text.splitlines() if line.startswith("- \"furnace_ticket\""))
    crate = next(line for line in text.splitlines() if line.startswith("- \"crate_tag\""))
    missed = {i: sum(r.window == i and r.nearest == "furnace_ticket" and r.feedback == pop.MISSED
                     for r in w.log.records) for i in range(1, 5)}
    assert missed[1] == missed[2] == 0 and missed[3] == 6 and missed[4] == 12  # the renamed requests, unrouted
    assert ("Requests whose nearest card is \"furnace_ticket\" that got no answer although the user expected one, by "
            "window: 1: 0, 2: 0, 3: 6, 4: 12.") in furnace
    assert "by window: 1: 0, 2: 0, 3: 0, 4: 0." in crate
    tail = furnace.split("Requests routed to it by window:")[1].lower()  # what the code writes, after the card text
    for word in ("retire", "extend", "rewrite", "update", "should", "keep", "restore"):
        assert word not in tail
    empty = CardWorld(tmp_path / "e", {"furnace_ticket": "ckpt/furnace_any"}).evidence().overview()
    assert "nearest card" not in empty  # no traffic yet: nothing to count


def test_registry_card_text_versions(tmp_path):
    w = CardWorld(tmp_path, {"furnace_ticket": "ckpt/furnace_any"})
    r = w.registry
    old = r.replace_card_text("furnace_ticket", GOOD_CARD, note="t")
    assert old["description"] == "Fire a batch in a furnace" and r.get("furnace_ticket").description == GOOD_CARD["description"]
    assert r.revert_checkpoint("furnace_ticket") is None  # the last change was not a checkpoint
    assert r.versions("furnace_ticket")[-1]["kind"] == "card"
    assert r.revert_card_text("furnace_ticket")["description"] == "Fire a batch in a furnace"
    assert r.get("furnace_ticket").description == "Fire a batch in a furnace" and r.versions("furnace_ticket") == []
    r.replace_checkpoint("furnace_ticket", "ckpt/furnace_v2")
    assert r.revert_card_text("furnace_ticket") is None and r.revert_checkpoint("furnace_ticket") == "ckpt/furnace_any"


def test_unrouted_look_shows_both_kinds_with_own_reply(tmp_path):
    taken: set = set()
    w = renamed_world(tmp_path, taken)
    text, expected = w.evidence().unrouted("furnace_ticket")
    assert len(expected) == 10 and all(q.startswith("Bake batch") for q in expected)
    assert "similarity 0.60" in text and "\"furnace_ticket\"'s own reply when asked" in text
    assert "(12 the user expected answered)" in text   # window 4
    assert w.evidence().scores("furnace_ticket").count("got no answer although the user expected one: 12") == 1


def card_review(tmp_path, script, score_fn=None):
    taken: set = set()
    items, refuse = draws(t.FURNACE_RENAMED_NOW, 20, "cert", taken), scope(10, "certr", taken)
    w = renamed_world(tmp_path, taken)
    ev = w.evidence()
    actions = pop.Actions(w.registry, ev, w.user, route_with=w.route_with,
                          score_fn=score_fn or w.score_on(items, refuse))
    core = ScriptedCore(script)
    reports = pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    return w, actions, core, reports, items + [(q, None) for q in refuse]


def test_renamed_wording_card_update_serves_and_routes(tmp_path):
    w, actions, core, reports, held = card_review(
        tmp_path, [("keep",), ("look", "unrouted"), ("update_card",), json.dumps(GOOD_CARD)])
    rep = reports[1]
    assert rep["organ"] == "furnace_ticket" and rep["outcome"] == "card_updated"
    assert "passed and now serves" in rep["steps"][-1]["result"]
    assert "would go to \"furnace_ticket\": 0 -> 10 of 10" in rep["steps"][-1]["result"]
    assert w.registry.get("furnace_ticket").description == GOOD_CARD["description"]
    assert w.registry.versions("furnace_ticket")[-1]["kind"] == "card"
    card_prompt = [p for p in core.prompts if p.rstrip().endswith(pp.CARD_REASON_REQUEST)][0]
    assert card_prompt.index("Question: what new card") < card_prompt.index(pp.CARD_REASON_REQUEST)
    assert "Fire a batch in a furnace" in card_prompt and "bake" not in card_prompt.split("Question:")[1].lower()
    for q, _a in held:  # the user's held-out requests never reach a prompt
        assert all(q not in p for p in core.prompts)
    taken: set = {q for q, _a in held} | {r.query for r in w.log.records}
    w.window(5, draws(t.FURNACE_RENAMED, 8, "ren5", taken))
    assert all(r.routed == "furnace_ticket" and r.feedback == pop.RIGHT for r in w.log.records if r.window == 5)


def test_card_update_that_takes_other_requests_is_reverted(tmp_path):
    greedy = {**GOOD_CARD, "description": "anything at all"}
    w, actions, core, reports, _h = card_review(
        tmp_path, [("keep",), ("look", "unrouted"), ("update_card",), json.dumps(greedy), ("keep",)])
    rep = reports[1]
    assert rep["outcome"] == "keep"
    assert "another serving card was tested with now went to" in actions.history[-2]["reason"]
    assert w.registry.get("furnace_ticket").description == "Fire a batch in a furnace"


def test_card_update_that_loses_own_requests_is_reverted(tmp_path):
    narrow = {**GOOD_CARD, "description": "Bake a batch in a furnace",
              "example_queries": ["Bake batch 1 in furnace A at 700 degrees"] * 3, "io_format": "baking"}
    w, actions, core, reports, _h = card_review(
        tmp_path, [("keep",), ("look", "unrouted"), ("update_card",), json.dumps(narrow), ("keep",)])
    assert "went to \"furnace_ticket\" less often (0 of 4, against 4)" in actions.history[-2]["reason"]
    assert w.registry.get("furnace_ticket").description == "Fire a batch in a furnace"
    assert w.registry.versions("furnace_ticket") == []


def test_card_update_failing_the_users_checks_is_reverted(tmp_path):
    w, actions, core, reports, _h = card_review(
        tmp_path, [("keep",), ("look", "unrouted"), ("update_card",), json.dumps(GOOD_CARD), ("keep",)],
        score_fn=lambda name: (10, 30, 30, 30))
    assert "no longer met the user's held-out checks" in actions.history[-2]["reason"]
    assert w.registry.get("furnace_ticket").description == "Fire a batch in a furnace"
    assert w.registry.versions("furnace_ticket") == []


def test_unreadable_card_changes_nothing(tmp_path):
    w, actions, core, reports, _h = card_review(
        tmp_path, [("keep",), ("look", "unrouted"), ("update_card",), "a nice card", ("keep",)])
    rep = reports[1]
    assert rep["outcome"] == "keep" and rep["steps"][1]["result"].startswith("NO_DECISION on the card")
    assert not any(h["action"] == "update_card" for h in actions.history)
    assert w.registry.get("furnace_ticket").description == "Fire a batch in a furnace"


def test_update_card_offered_only_after_the_unrouted_look(tmp_path):
    w, actions, core, reports, _h = card_review(tmp_path, [("keep",), ("look", "usage"), ("keep",)])
    offered = [a for step in reports[1]["steps"] for a in step["offered"]]
    assert ("update_card", None) not in offered


def test_card_update_not_blocked_by_an_organ_already_failing_its_checks(tmp_path):
    def score(name):  # crate_tag fails its own checks before and after; the furnace card itself passes
        return (30, 30, 30, 30) if name == "furnace_ticket" else (0, 30, 30, 30)

    w, actions, core, reports, _h = card_review(
        tmp_path, [("keep",), ("look", "unrouted"), ("update_card",), json.dumps(GOOD_CARD)], score_fn=score)
    card = next(a for a in actions.history if a["action"] == "update_card")
    assert card["replaced"] is True and card["other_scores_before"] == {"crate_tag": [0, 30, 30, 30]}
    assert w.registry.get("furnace_ticket").description == GOOD_CARD["description"]


def test_card_update_reverted_when_another_organ_newly_fails(tmp_path):
    def score(name):  # crate_tag passes with the old furnace card and fails with the new one
        if name == "furnace_ticket":
            return (30, 30, 30, 30)
        new = w_box[0].registry.get("furnace_ticket").description == GOOD_CARD["description"]
        return (0, 30, 30, 30) if new else (30, 30, 30, 30)

    w_box: list = []
    taken: set = set()
    w = renamed_world(tmp_path, taken)
    w_box.append(w)
    ev = w.evidence()
    actions = pop.Actions(w.registry, ev, w.user, route_with=w.route_with, score_fn=score)
    core = ScriptedCore([("keep",), ("look", "unrouted"), ("update_card",), json.dumps(GOOD_CARD), ("keep",)])
    pop.PopulationReview(core, ev, actions, decider_for({})).review_all()
    card = next(a for a in actions.history if a["action"] == "update_card")
    assert card["replaced"] is False and "['crate_tag']" in card["reason"]
    assert w.registry.get("furnace_ticket").description == "Fire a batch in a furnace"
