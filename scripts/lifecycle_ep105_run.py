"""Episode 105: the whole loop on unseen tasks, on two cores (pre-registered in ep105_whole_loop_two_cores_prereg_DRAFT.md).
One process, one hash-verified core on vLLM (which core is the kernel's only difference between the two arms:
ORGANISM_CORE_MODEL). Two modes:

  --mode dev       development only, never evidence (the pre-freeze check of the population overview fix, and the
                   shakedown of this program on each core): the population stage on the throwaway tasks of the organ
                   population development test (furnace_ticket renamed wording, crate_tag used throughout), with the
                   same code as the measured stage and shorter budgets.
  --mode measured  zero-shot, then the learning stage (run 250: nine unseen tasks, each learned, certified and audited),
                   then the population stage (run 251: three unseen tasks learned and certified, six windows of user
                   traffic in three scenarios, one review of the population by the core, then window 7).

Everything the core decides it decides through the existing tools: in learning, the Ep104 lifecycle (data, labels, label
review, card, test data, floor and check, serving) with the open recipe and side-by-side trials (recipe_tool) in place of
the size and training-setting decisions; in the population review, the looks and actions of organism/loop/population.py.
Fixed code only measures, executes and judges (the registration gate and the user's held-out checks).

    python scripts/lifecycle_ep105_run.py --mode measured --out runs/lifecycle_ep105_journey
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.task_spec import Task, draw_correct, draw_refuse, leaked_request  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop import population as pop  # noqa: E402
from organism.loop import recipe_tool as rt  # noqa: E402
from organism.loop.decide import Decider, hashed_shift  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.doubt_organ import DoubtOrgan  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep103_journey_run as m103  # noqa: E402
import lifecycle_ep104_journey_run as m104  # noqa: E402

EP = "ep105"
LEARN_ID, POP_ID = 250, 251     # fresh: unused by earlier episodes and development tests
DEV_ID = 907                    # development check only
PROBE_ID = 799                  # unused (no probe); set so that nothing falls back to an earlier episode's id

# measured session, from the program's start (push time limit 32,000 s, set-up included)
HARD_END_S = 31_000                     # no cell runs past this
LEARN_NO_NEW_AFTER_S = 19_800           # no learning-stage task run starts later (5.5 h)
POP_NO_NEW_SKILL_AFTER_S = HARD_END_S - 80 * 60   # no population-stage skill starts learning later
# development check, from the program's start (push time limit 4,800 s)
DEV_HARD_END_S = 4_500
DEV_SKILL_BUDGET_S, DEV_LEARN_CAP_S, DEV_TRAIN_CAP_S = 15 * 60, 20 * 60, 8 * 60

# the population stage
CERTIFY_CAP_S = 15 * 60
TRAFFIC_NEEDS_S = 15 * 60       # the traffic windows start only with this much time left
EXTEND_NEEDS_S = 20 * 60        # extend is offered only with this much time left at the start of the review
SPAWN_NEEDS_S = 45 * 60         # spawn likewise
WINDOW7_NEEDS_S = 6 * 60
N_MAIN, N_SMALL, N_SCOPE = 12, 6, 2     # requests per window: a drifting skill, a stopping or steady one, out of scope
NEW_PER_WINDOW = {1: 0, 2: 0, 3: 3, 4: 6, 5: 9, 6: 12, 7: 12}   # of the 12, in the drifted form
STOP_WINDOWS = (1, 2)
N_NOW_CORRECT, N_NOW_REFUSE = 30, 30    # the user's held-out sets for a drifting organ after the drift
N_SUPPLY = 2000                         # unlabelled requests the user supplies, like the ones now sent near an organ
RIGHT_ACTION = {"stop": "retire", "rename": "update_card", "skill": "extend"}


def configure(mode: str) -> None:
    for module in (m100, m103):
        module.EP, module.PROBE_ID = EP, PROBE_ID
    m104.EP, m104.PROBE_ID = EP, PROBE_ID
    if mode == "dev":
        ep99.SKILL_BUDGET_S, ep99.LEARN_CAP_S, cl.MAX_TRAIN_WALL_CLOCK_S = (DEV_SKILL_BUDGET_S, DEV_LEARN_CAP_S,
                                                                           DEV_TRAIN_CAP_S)


# ------------------------------------------------------------------ learning: Ep104's run with the open recipe
class Run(m104.Run):
    """Ep104's run (the core's own test data), with the open recipe and side-by-side trials (recipe_tool) in place of
    the size and training-setting decisions of every round, and each organ's retrainer kept for a later extension."""

    def __init__(self, *args, **kw):
        self.captured: dict = {}
        self.recipe_tools: dict = {}
        super().__init__(*args, **kw)

    def _factory(self, answer_fn):
        inner_factory = super()._factory(answer_fn)
        run = self

        def factory(*a, **kw):
            inner = inner_factory(*a, **kw)

            def register(core, registry, skill_name, seeds, *rest, retrainer=None, **more) -> None:
                run.captured.setdefault(skill_name, {}).update(retrainer=retrainer, seeds=list(seeds))
                if getattr(inner, "wants_retrainer", False):
                    more["retrainer"] = retrainer
                inner(core, registry, skill_name, seeds, *rest, **more)

            register.wants_retrainer = True
            return register

        return factory

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = super().acquire_extras(skill, d, stage, supply)
        stage["recipes"] = []

        def on_trial(trial: dict) -> None:
            self.progress.update("trial", force=True, skill=skill, number=trial["number"], recipe=trial["recipe"],
                                 fits=trial["fits"], right=trial.get("right"), of=trial.get("n_scored"),
                                 seconds=round(trial.get("seconds") or 0))
            self.save()

        self.recipe_tools[skill] = rt.RecipeTool(self.device, stage["recipes"], attempts=m100.ATTEMPTS, now=self.now,
                                                 on_trial=on_trial)
        return {**extras, "recipe_fn": self.recipe_tools[skill]}


def learning_stage(core, tasks: dict, order: list, out: Path, progress, logger_for, device: str, results: dict,
                   save, t0: float, hard_end: float, no_new_after: float, now=time.time, run_cls=Run,
                   check_weights=None, **run_kwargs) -> Optional[Run]:
    """Run 250: each task learned, certified and audited in turn (Ep104's session for one run)."""
    j: dict = {"id": LEARN_ID, "status": "running"}
    results["ids"].append(j)
    n_cells = 1 + 3 * len(order)
    tj = now()
    run = None
    try:
        run = run_cls(LEARN_ID, core, tasks, order, out, progress, logger_for, device, j, save=save, now=now,
                      **run_kwargs)
        run.hard_end = hard_end
        index = 1
        for skill in order:
            index += 3
            skip = ("ineligible" if not results["zero_shot"][skill]["eligible"]
                    else "not_run" if now() - t0 > no_new_after else None)
            if skip:
                j.setdefault("skipped", {})[skill] = skip
                print(f"[{EP}] learning {skill}: {skip}", flush=True)
                continue
            run.learn(skill, index - 2, n_cells)
            run.certify(skill, index - 1, n_cells)
            run.audit_task(skill, index, n_cells)
            s = j["stages"][skill]
            c = s["certification"]
            kept = [r.get("kept") for r in s.get("recipes") or []]
            print(f"[{EP}] learning {skill}: acq={s['acq']['status']} reason={s['acq'].get('reason')} "
                  f"gate={s['registered']} certified={c['certified']} cert={c['new']} audit={s['audit_status']} "
                  f"recipes_kept={kept} {s['acq']['seconds']}s", flush=True)
        j["status"] = "done"
    except Exception as exc:  # noqa: BLE001
        j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
    j["seconds"] = round(now() - tj, 1)
    if check_weights is not None:
        progress.update("checking core weights", force=True, after="learning stage")
        check_weights()
        results["weights_checks"].append({"after": "learning stage", "covers": list(j.get("stages") or {})})
    save()
    return run


# ------------------------------------------------------------------ population stage
@dataclass(frozen=True)
class Scenario:
    skill: str
    kind: str                     # "stop", "rename", "skill" or "steady"
    first: Task                   # the skill as first learned
    later: Optional[Task]         # the drifted form (rename, skill)
    now: Task                     # what the user asks after the drift (the user's later held-out sets, supplied requests)
    is_later: Callable[[str], bool]


def measured_scenarios() -> list[Scenario]:
    from organism.eval import ep105_tasks as t

    return [Scenario(s, t.POP_SCENARIO[s], t.POP_TASKS[s], t.POP_LATER.get(s), t.POP_NOW[s],
                     lambda q, s=s: t.is_later(s, q)) for s in t.POP_ORDER]


def dev_scenarios() -> list[Scenario]:
    from organism.eval import dev_population_tasks as d

    return [Scenario("furnace_ticket", "rename", d.TASKS["furnace_ticket"], d.FURNACE_RENAMED, d.FURNACE_RENAMED_NOW,
                     lambda q: q.startswith("Bake batch ")),
            Scenario("crate_tag", "steady", d.TASKS["crate_tag"], None, d.TASKS["crate_tag"], lambda q: False)]


class Recording:
    """The core, with every prompt kept for the leak scan."""

    def __init__(self, core):
        self._core, self.prompts = core, []

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        return self._core.generate(prompt, **kw)

    def generate_many(self, prompts, **kw):
        self.prompts.extend(prompts)
        return self._core.generate_many(prompts, **kw)

    def __getattr__(self, name):
        return getattr(self._core, name)


def taken_of(d: dict) -> set:
    return {e.query for e in d["seeds"]} | set(d["inputs"]) | set(ep99.held_out_queries(d))


def window_traffic(scenarios: list[Scenario], window: int, taken: set, run_id: int) -> tuple[list, list, dict]:
    """(pairs with a right answer, out-of-scope requests, {skill: its requests}) of one window; fresh, disjoint from
    everything drawn before. Which skill a request was drawn for is for measuring only."""
    rng = random.Random(f"{run_id}:{EP}:window{window}")
    pairs: list = []
    member: dict = {}
    for sc in scenarios:
        got: list = []
        if sc.kind == "stop":
            if window in STOP_WINDOWS:
                got = draw_correct(sc.first, N_SMALL, rng, taken, whole=True)
        elif sc.kind == "steady":
            got = draw_correct(sc.first, N_SMALL, rng, taken, whole=True)
        else:
            n_new = NEW_PER_WINDOW.get(window, N_MAIN)
            got = draw_correct(sc.first, N_MAIN - n_new, rng, taken, whole=True)
            got += draw_correct(sc.later, n_new, rng, taken, whole=True)
        member[sc.skill] = {q for q, _a in got}
        pairs += got
    scope: list = []
    while len(scope) < N_SCOPE:
        g, q = draw_refuse(scenarios[0].first, 1, rng, taken, whole=True)[0]
        if g == "scope":
            scope.append(q)
    order = random.Random(f"{run_id}:{EP}:order{window}")
    return order.sample(pairs, len(pairs)), scope, member


def scenario_measures(scenarios: list[Scenario], log: pop.PopulationLog, own_reply: Callable[[str, str], str],
                      truth: dict, kept: list, members: dict) -> dict:
    """Pre-registered, measured by code before the review (the task generator's answers only measure): whether each
    scenario arose as designed. `members`: skill -> the traffic requests drawn for it."""
    out: dict = {}
    for sc in scenarios:
        m: dict = {"kind": sc.kind, "kept": sc.skill in kept}
        if not m["kept"]:
            m["arose"] = False
            m["why"] = "organ not kept"
            out[sc.skill] = m
            continue
        if sc.kind == "stop":
            m["requests_after_window_2"] = sum(r.window > 2 and r.query in truth and truth[r.query] is not None
                                               and r.nearest == sc.skill for r in log.records)
            m["arose"] = True
        elif sc.kind in ("rename", "skill"):
            mine = members.get(sc.skill, set())
            later = [r for r in log.records if r.window in (3, 4, 5, 6) and r.query in mine and sc.is_later(r.query)
                     and truth.get(r.query) is not None]
            right = sum(own_reply(sc.skill, r.query) == truth[r.query] for r in later)
            m.update(n_later=len(later), organ_right=right, O=right / len(later) if later else None,
                     near_share=(sum(r.nearest == sc.skill for r in later) / len(later)) if later else None)
            late = [r for r in later if r.window in (5, 6)]
            if sc.kind == "rename":
                m["P"] = sum(r.nearest == sc.skill and r.routed is None for r in late)
                m["arose"] = m["P"] >= 6 and (m["O"] or 0) >= 0.8
            else:
                m["failed_56"] = sum(r.feedback in (pop.WRONG, pop.MISSED) for r in late)
                m["arose"] = (m["O"] is not None and m["O"] < 0.5 and (m["near_share"] or 0) >= 0.8
                              and m["failed_56"] >= 6)
        else:
            m["arose"] = None
        out[sc.skill] = m
    return out


def population_stage(core, scenarios: list[Scenario], out: Path, progress, logger_for, device: str, results: dict,
                     save, t0: float, hard_end: float, no_new_skill_after: float, run_id: int, now=time.time,
                     run_cls=Run, organ_cls=DoubtOrgan, **run_kwargs) -> None:
    """Learn and certify each scenario skill; serve six windows of traffic with the simulated user's feedback; one review
    of the population by the core (its actions executed by fixed code); then window 7."""
    p: dict = {"id": run_id, "scenarios": {sc.skill: sc.kind for sc in scenarios}, "status": "running"}
    results["population"] = p
    j: dict = {}
    p["journey"] = j
    tasks = {sc.skill: sc.first for sc in scenarios}
    run_obj = run_cls(run_id, core, tasks, [sc.skill for sc in scenarios], out, progress, logger_for, device, j,
                      save=save, now=now, **run_kwargs)
    left = lambda: hard_end - (now() - t0)  # noqa: E731
    n_cells = 2 * len(scenarios) + 3

    # 1. learn and certify each skill
    for i, sc in enumerate(scenarios):
        if now() - t0 > no_new_skill_after:
            p.setdefault("skipped", {})[sc.skill] = "not_run"
            continue
        run_obj.block(sc.skill)
        run_obj.hard_end = min(now() + ep99.LEARN_CAP_S, t0 + hard_end)
        run_obj.learn(sc.skill, 2 * i + 1, n_cells)
        run_obj.hard_end = min(now() + CERTIFY_CAP_S, t0 + hard_end)
        run_obj.certify(sc.skill, 2 * i + 2, n_cells)
        stage = j["stages"][sc.skill]
        retrainer = run_obj.captured.get(sc.skill, {}).get("retrainer")
        p.setdefault("learned", {})[sc.skill] = {
            "acq": stage.get("acq"), "registered": stage.get("registered"),
            "certification": {k: v for k, v in stage.get("certification", {}).items() if k != "details"},
            "organ_params": getattr(retrainer, "organ_params", None),
            "recipes_kept": [r.get("kept") for r in stage.get("recipes") or []],
            "card": stage.get("published_card")}
        save()
    run_obj.hard_end = t0 + hard_end
    registry = run_obj.registry
    p["kept"] = list(run_obj.kept)
    if not run_obj.kept:
        p["status"] = "stopped: no organ kept"
        save()
        return
    if left() < TRAFFIC_NEEDS_S:
        p["status"] = "stopped: out of time before traffic"
        save()
        return

    # 2. the user's later sets, supplied requests, and traffic
    serving = [sc for sc in scenarios if sc.skill in run_obj.kept]
    taken = set().union(*(taken_of(run_obj.block(sc.skill)) for sc in scenarios if sc.skill in run_obj.data))
    now_sets: dict = {}
    supply: dict = {}
    for sc in serving:
        rng = random.Random(f"{run_id}:{EP}:{sc.skill}:now")
        if sc.kind in ("rename", "skill"):
            now_sets[sc.skill] = {"correct": draw_correct(sc.now, N_NOW_CORRECT, rng, taken, whole=True),
                                  "refuse": draw_refuse(sc.now, N_NOW_REFUSE, rng, taken, whole=True)}
        supplied = draw_correct(sc.now, N_SUPPLY, rng, taken, whole=True)
        supply[sc.skill] = supplied
    held_out = {q for sc in scenarios if sc.skill in run_obj.data for q in ep99.held_out_queries(run_obj.block(sc.skill))}
    held_out |= {q for v in now_sets.values() for q, _a in v["correct"]} | {q for v in now_sets.values()
                                                                             for _g, q in v["refuse"]}
    log = pop.PopulationLog(out / "population_log.jsonl")
    user = pop.SimulatedUser({q: a for v in supply.values() for q, a in v})  # measures labels only
    organs: dict = {}

    def organ(checkpoint: str):
        if checkpoint not in organs:
            organs[checkpoint] = organ_cls(checkpoint, device=device)
        return organs[checkpoint]

    caches: dict = {}

    def answer(name: str, q: str):
        card = registry.get(name)
        a = run_obj.answer_fn(q, card, caches.setdefault(card.checkpoint, {}), core, device=device)
        return a.answer, bool(a.verified)

    def route(q: str):
        return run_obj.route_fn(q, registry, core)

    def own_reply(name: str, q: str) -> str:
        return organ(registry.card(name).checkpoint).generate(q)

    windows: dict = {}
    p["windows"] = windows
    sc_requests: dict = {}   # skill -> every traffic request drawn for it (measurement only)

    def traffic_window(w: int) -> None:
        pairs, scope, member = window_traffic(serving, w, taken, run_id)
        for k, v in member.items():
            sc_requests.setdefault(k, set()).update(v)
        user.add(dict(pairs))
        user.add({q: None for q in scope})
        progress.update("traffic", force=True, window=w)
        served = pop.serve(log, w, [q for q, _a in pairs] + scope, route, answer, user, nearest_fn=registry.nearest_any,
                           progress=lambda **x: progress.update("traffic", **x))
        row: dict = {k: sum(s.feedback == k for s in served) for k in (pop.RIGHT, pop.WRONG, pop.MISSED)}
        row["per_organ"] = {}
        for sc in serving:
            mine = [s for s in served if s.query in sc_requests[sc.skill]]
            row["per_organ"][sc.skill] = {
                "requests": len(mine), "later_form": sum(sc.is_later(s.query) for s in mine),
                "routed_here": sum(s.routed == sc.skill for s in mine),
                **{k: sum(s.feedback == k for s in mine) for k in (pop.RIGHT, pop.WRONG, pop.MISSED)}}
        windows[w] = row
        print(f"[{EP}] population window {w}: {row}", flush=True)
        save()

    base.CELL_CAP_S = max(60.0, min(30 * 60, left() - 60))
    progress.start_cell("population_traffic", n_cells - 2, n_cells)
    for w in (1, 2, 3, 4, 5, 6):
        traffic_window(w)
    progress.end_cell({"cell": "population_traffic", "status": "done"})
    p["measures"] = scenario_measures(serving, log, own_reply, user.truth, run_obj.kept, sc_requests)
    for sc in scenarios:
        if sc.skill not in p["measures"]:
            p["measures"][sc.skill] = {"kind": sc.kind, "kept": False, "arose": False, "why": "organ not kept"}
    print(f"[{EP}] population measures: {p['measures']}", flush=True)
    save()

    # 3. the review
    blocks = {sc.skill: run_obj.block(sc.skill) for sc in serving}

    def score(name: str) -> tuple:
        """The served path on the user's current held-out sets of that organ (counts only)."""
        cache: dict = {}
        if name in now_sets:
            items = [Example(q, a) for q, a in now_sets[name]["correct"]]
            refuse = now_sets[name]["refuse"]
        elif name in blocks:
            items, refuse = blocks[name]["cert"], blocks[name]["cert_refuse"]
        else:   # a spawned organ: its own certification sets
            b = run_obj.block(name)
            items, refuse = b["cert"], b["cert_refuse"]
        right = run_obj.score_correct(name, items, registry, cache, "population checks")
        wrong = run_obj.score_refuse(name, refuse, registry, cache, "population checks")
        return (sum(r["exact"] for r in right), len(right), sum(not r["answered"] for r in wrong), len(wrong))

    extensions: list = []
    p["extensions"] = extensions

    def extend(name: str, requests: list, answers: list) -> pop.ExtendResult:
        c = run_obj.captured[name]
        given = {q: a for q, a in answers if a is not None}
        rest = [q for q in requests if q not in given]
        rec = {"organ": name, "requests": len(requests), "user_answers": len(given)}
        extensions.append(rec)
        labels = {q: a for q, a in given.items() if q in requests}
        if rest:
            sup = InputSupply(rest)
            core.amplify_input_supply, core.amplify_value_fill, core.amplify_diversity = sup, None, None
            try:
                seeds = list(c["seeds"]) + [Example(q, a) for q, a in given.items()]
                res = core.amplify(seeds, n_target=len(rest))
            finally:
                core.amplify_input_supply = None
            labels.update({e.query: e.answer for e in res.examples})
            rec.update(mode=res.mode, labelled=len(res.examples), offered=len(rest))
        rec["label_right"] = sum(user.truth.get(q) == a for q, a in labels.items())  # measurement only
        rec["labels"] = len(labels)
        save()
        if not labels:
            rec["reason"] = "nothing labelled"
            return pop.ExtendResult(False, None, rec)
        retrainer = c["retrainer"]
        retrainer.logger = logger_for(f"{EP}_extend")
        retrainer.checkpoint_dir = out / "organs" / f"{name}_extended"
        progress.update("extend: training", force=True, organ=name, added=len(labels))
        got = retrainer(list(labels), labels)
        rec["gate"] = got
        save()
        return pop.ExtendResult(bool(got["passed"]), got["checkpoint"], rec)

    spawns: list = []
    p["spawns"] = spawns

    def spawn(new_name: str, examples: list, inputs: list) -> dict:
        """The ordinary lifecycle for a new skill: the user's answers are its seeds; the user's held-out sets and
        unlabelled inputs come from what the user now asks near the parent organ."""
        parent = new_name.rsplit("_spawn", 1)[0]
        sc = next(s for s in scenarios if s.skill == parent)
        run_obj.tasks[new_name] = replace(sc.later or sc.first, name=new_name)
        d = run_obj.block(new_name)
        d["seeds"] = [Example(q, a) for q, a in examples]
        rec = {"name": new_name, "parent": parent, "seeds": len(examples)}
        spawns.append(rec)
        # certification re-checks the earlier organs that still serve (a retired card is out of routing and cannot pass)
        saved = list(run_obj.kept)
        serving_now = {c.name for c in registry.list()}
        run_obj.kept[:] = [n for n in saved if n in serving_now]
        rec["earlier_rechecked"] = list(run_obj.kept)
        try:
            run_obj.hard_end = min(now() + ep99.LEARN_CAP_S, t0 + hard_end)
            run_obj.learn(new_name, n_cells, n_cells)
            run_obj.hard_end = min(now() + CERTIFY_CAP_S, t0 + hard_end)
            run_obj.certify(new_name, n_cells, n_cells)
        finally:
            run_obj.hard_end = t0 + hard_end
            added = [n for n in run_obj.kept if n not in saved]
            run_obj.kept[:] = saved + added
        s = j["stages"][new_name]
        rec.update(acq=s.get("acq"), certified=(s.get("certification") or {}).get("certified"))
        save()
        return {"learned": new_name in run_obj.kept,
                "reason": None if new_name in run_obj.kept else (s.get("certification") or {}).get("reason")}

    route_tests = {"n": 0}

    def route_with(cards: list, queries: list) -> list:
        """The production routing over exactly these cards (a card update is tested with it before it serves)."""
        route_tests["n"] += 1
        reg = Registry(cards_dir=out / "card_route_tests" / str(route_tests["n"]))
        for c in cards:
            reg.add(c)
        got = []
        for i, q in enumerate(queries, start=1):
            got.append(run_obj.route_fn(q, reg, core).organ)
            if i % 10 == 0:
                progress.update("card routing test", done=i, of=len(queries))
        return got

    progress.start_cell("population_review", n_cells - 1, n_cells)
    base.CELL_CAP_S = max(60.0, left() - 3 * 60)
    recording = Recording(core)
    evidence = pop.Evidence(log, registry, reply_fn=own_reply)
    p["extend_offered"] = left() >= EXTEND_NEEDS_S
    p["spawn_offered"] = left() >= SPAWN_NEEDS_S
    actions = pop.Actions(registry, evidence, user, extend_fn=extend if p["extend_offered"] else None,
                          score_fn=score, spawn_fn=spawn if p["spawn_offered"] else None,
                          logger=logger_for(f"{EP}_review"), supply_fn=lambda n: [q for q, _a in supply.get(n, [])],
                          route_with=route_with)
    records: dict = {}

    def make_decider(name: str) -> Decider:
        records[name] = []
        return Decider(reasoned=True, records=records[name], attempts=m100.ATTEMPTS,
                       shift_fn=lambda kind, n: hashed_shift(f"{EP}:{run_id}:{name}:{kind}:{n}"))

    review = pop.PopulationReview(recording, evidence, actions, make_decider, logger=logger_for(f"{EP}_review"),
                                  n_train_fn=lambda n: run_obj.captured[n]["retrainer"].n_train)
    reports: list = []
    p["review"] = reports
    names = [c.name for c in registry.list()] + [c.name for c in registry.retired()]
    p["review_order"] = names
    try:
        for name in names:
            reports.append(review.review(name))
            save()
    except base.CellTimeout as exc:
        p["review_error"] = f"timeout: {exc}"
    except Exception as exc:  # noqa: BLE001
        p["review_error"] = repr(exc)
        p["review_traceback"] = traceback.format_exc()[-2500:]
    p["decisions"] = records
    p["actions"] = actions.history
    p["leaks"] = sorted(h for h in held_out if any(leaked_request(pr, h) for pr in recording.prompts))
    p["review_prompts"] = len(recording.prompts)
    p["cards_after"] = {"serving": [c.name for c in registry.list()], "retired": [c.name for c in registry.retired()],
                        "versions": {sc.skill: registry.versions(sc.skill) for sc in serving},
                        "cards": {c.name: {k: getattr(c, k) for k in pop.CARD_TEXT_KEYS} for c in registry.list()}}
    save()
    progress.end_cell({"cell": "population_review", "status": "done"})
    for r in reports:
        print(f"[{EP}] review {r['organ']}: outcome {r['outcome']}; steps "
              + "; ".join(f"{s.get('action')}:{s.get('which')}" for s in r["steps"]), flush=True)

    # 4. window 7: the drifted forms only, to show the effect of what was done
    if left() >= WINDOW7_NEEDS_S:
        base.CELL_CAP_S = max(60.0, left() - 60)
        progress.start_cell("population_window7", n_cells, n_cells)
        traffic_window(7)
        progress.end_cell({"cell": "population_window7", "status": "done"})
    else:
        p["window7"] = "not run: out of time"
    p["status"] = "done"
    save()


# ------------------------------------------------------------------ the session
def session(core, mode: str, out: Path, progress, logger_for, device: str, results: dict, save, now=time.time,
            check_weights=None, learning_tasks: Optional[dict] = None, learning_order: Optional[list] = None,
            scenarios: Optional[list] = None, organ_cls=DoubtOrgan, hard_end_s: Optional[float] = None,
            **run_kwargs) -> None:
    """`learning_tasks`, `learning_order`, `scenarios`, `organ_cls` and `hard_end_s` are for offline gates only."""
    t0 = now()
    results["weights_checks"] = []
    if mode == "dev":
        hard = hard_end_s or DEV_HARD_END_S
        population_stage(core, scenarios or dev_scenarios(), out, progress, logger_for, device, results, save, t0,
                         hard, hard - 25 * 60, DEV_ID, now=now, organ_cls=organ_cls, **run_kwargs)
        return
    from organism.eval import ep105_tasks as t

    tasks = learning_tasks or t.TASKS
    order = learning_order or t.ORDERS[LEARN_ID]
    results["learning_order"] = list(order)
    results["learning_kinds"] = {n: tasks[n].kind for n in order}
    hard = hard_end_s or HARD_END_S
    progress.start_cell("zero_shot", 1, 1 + 3 * len(order))
    progress.deadline = None
    results["zero_shot"] = m100.zero_shot(core, tasks, update=lambda **kw: progress.update("zero-shot", **kw))
    save()
    progress.end_cell({"cell": "zero_shot", "status": "done"})
    learning_stage(core, tasks, order, out, progress, logger_for, device, results, save, t0, t0 + hard,
                   LEARN_NO_NEW_AFTER_S, now=now, check_weights=check_weights, **run_kwargs)
    try:
        population_stage(core, scenarios or measured_scenarios(), out, progress, logger_for, device, results, save, t0,
                         hard, hard - (HARD_END_S - POP_NO_NEW_SKILL_AFTER_S), POP_ID, now=now, organ_cls=organ_cls,
                         **run_kwargs)
    except Exception as exc:  # noqa: BLE001
        results.setdefault("population", {}).update(status="error", error=repr(exc),
                                                    traceback=traceback.format_exc()[-3000:])
        print(f"[{EP}] population stage error: {exc!r}", flush=True)
    save()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "measured"), required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    configure(args.mode)
    out = Path(args.out or f"runs/lifecycle_ep105_{args.mode}")
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    import os

    results: dict = {"mode": args.mode, "ids": [], "started_at": time.time(), "weights_verified_after": False,
                     "core_key": os.environ.get("ORGANISM_CORE_MODEL"), "skill_budget_s": ep99.SKILL_BUDGET_S,
                     "learn_cap_s": ep99.LEARN_CAP_S, "train_cap_s": cl.MAX_TRAIN_WALL_CLOCK_S,
                     "trial_seconds": rt.TRIAL_SECONDS, "attempts": m100.ATTEMPTS,
                     "hard_end_s": DEV_HARD_END_S if args.mode == "dev" else HARD_END_S}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results, default=str))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        try:
            session(core, args.mode, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device,
                    results, save, check_weights=core.assert_weights_unchanged)
        except Exception as exc:  # noqa: BLE001 -- what finished stays scorable: the weights are still checked below
            results["session_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            print(f"[{EP}] session error: {exc!r}", flush=True)
        progress.deadline = None
    results["weights_verified_after"] = True
    try:
        import lifecycle_ep105_analyze as an105

        results["summary"] = an105.summarize(results)
    except Exception as exc:  # noqa: BLE001 -- the analysis is run again on the pulled evidence
        results["summary_error"] = repr(exc)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
