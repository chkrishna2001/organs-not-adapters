"""Episode 99: tasks never used in development, some of them not learnable, run on the frozen system (pre-registered in
ep99_unseen_tasks_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM.

First each task's zero-shot score (spec section 2: under 5 of 100, else the task is not run). Then runs 190 and 191.
Per run, one fresh registry and the tasks one after another in the run's order:
  1. learn: the unchanged core-decided lifecycle, with the core choosing any organ size (cost tool), then its card, its
     answer check (with its own should-refuse requests) and the serving stage scored on the user's held-out sets
  2. certify: fixed code keeps the card only if it meets both bars on the user's certification sets and every organ
     kept earlier still does
Then, read-only on the final population: audit every task on fresh requests, and re-ask after a registry reload.
Analysis: scripts/lifecycle_ep99_analyze.py.

    python scripts/lifecycle_ep99_journey_run.py --out runs/lifecycle_ep99_journey
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

from organism.core import prompts  # noqa: E402
from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.task_spec import draw_correct, draw_refuse  # noqa: E402
from organism.loop.certify import certify  # noqa: E402
from organism.loop.core_decided import make_user_validation_gate, run_core_decided_acquisition  # noqa: E402
from organism.loop.core_owned import N_OWN_TESTS, make_core_owned_register  # noqa: E402
from organism.loop.decide import Decider, hashed_shift  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.loop.size_tool import make_size_fn, measure_cost  # noqa: E402
from organism.organs.trainer import generate_answer, train  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (TRAIN_CONFIG)
import lifecycle_ep90_valuediag_run as ep90  # noqa: E402  (instrument_amplify)
import lifecycle_ep95_journey_run as ep95  # noqa: E402  (trace, label_audit)
import lifecycle_ep99_analyze as an99  # noqa: E402

IDS = [190, 191]  # fresh: unused by earlier episodes
N_SEEDS, N_INPUTS = 5, 4000
BLOCKS_CORRECT = {"user_val": 30, "gate_eval": 30, "serve": 30, "cert": 30, "audit": 60}
BLOCKS_REFUSE = {"serve_refuse": 30, "cert_refuse": 30, "audit_refuse": 60}
N_EARLIER_SERVE = 10     # requests of each earlier organ scored in a serving stage
N_AUDIT_UNKEPT = 30      # correct requests of a task that has no organ, asked of the final population
N_PERSIST = 10
ZERO_SHOT_N, ZERO_SHOT_LIMIT, ZERO_SHOT_TOKENS = 100, 5, 64  # eligible if fewer than LIMIT exact answers
SKILL_BUDGET_S = 40 * 60          # the time budget shown to the core
LEARN_CAP_S, CERTIFY_CAP_S, AUDIT_CAP_S = 50 * 60, 25 * 60, 60 * 60
NO_NEW_RUN_AFTER_S = 8.75 * 3600  # task runs not started by then are not run and not replaced


def load_tasks() -> tuple[dict, dict]:
    from organism.eval import unseen_tasks as u

    return u.TASKS, u.ORDERS


def blocks(id_: int, task) -> dict:
    """The deterministic, pairwise-disjoint data blocks for one run and task."""
    taken: set = set()

    def rng(name: str) -> random.Random:
        return random.Random(f"{id_}:{task.name}:{name}:ep99")

    def ex(pairs):
        return [Example(q, a) for q, a in pairs]

    stream = draw_correct(task, N_SEEDS + N_INPUTS, rng("stream"), taken)
    out = {"seeds": ex(stream[:N_SEEDS]), "inputs": [q for q, _a in stream[N_SEEDS:]],
           "truth": dict(stream[N_SEEDS:])}  # read-only label audit; never given to the run
    for name, n in BLOCKS_CORRECT.items():
        out[name] = ex(draw_correct(task, n, rng(name), taken))
    for name, n in BLOCKS_REFUSE.items():
        out[name] = draw_refuse(task, n, rng(name), taken)
    return out


def held_out_queries(d: dict) -> list[str]:
    return ([e.query for name in BLOCKS_CORRECT for e in d[name]]
            + [q for name in BLOCKS_REFUSE for _g, q in d[name]])


def unlabeled_inputs(supply: InputSupply, n: int = N_OWN_TESTS) -> list[str]:
    """User inputs that no labelling call was ever given (so none was ever in a training pool)."""
    offered = {row[0] for call in supply.calls for row in call.get("labeled", [])}
    return [q for q in supply.inputs if q not in offered][:n]


def zero_shot(core, tasks: dict, update=lambda **kw: None) -> dict:
    out = {}
    for k, (name, task) in enumerate(tasks.items(), start=1):
        items = draw_correct(task, ZERO_SHOT_N, random.Random(f"{name}:zeroshot:ep99"), set())
        raws = core.generate_many([q for q, _a in items], temperature=0.0, max_new_tokens=ZERO_SHOT_TOKENS)
        rows = [[q, a, r, r.strip() == a] for (q, a), r in zip(items, raws)]
        correct = sum(row[3] for row in rows)
        out[name] = {"correct": correct, "n": len(rows), "eligible": correct < ZERO_SHOT_LIMIT, "rows": rows}
        update(task=name, correct=correct, done=k, of=len(tasks))
    return out


def live_decider(id_: int, skill: str, records: list) -> Decider:
    """Reasoned choices over full evidence (Ep98); each decision's menu rotation is hashed."""
    return Decider(reasoned=True, full_evidence=True, records=records,
                   shift_fn=lambda kind, n: hashed_shift(f"ep99:{id_}:{skill}:{kind}:{n}"))


class Run:
    """One run: one registry, its tasks learned one after another."""

    def __init__(self, id_: int, core, tasks: dict, order: list, out: Path, progress, logger_for, device: str,
                 j: dict, save=lambda: None, now=time.time, acquire_fn=run_core_decided_acquisition,
                 route_fn=route_query, answer_fn=answer_with_organ, registry_cls=Registry,
                 base_gate=check_registration_gate, gate_answer_fn=generate_answer, train_fn=train,
                 register_factory=make_core_owned_register, probe_fn=measure_cost):
        self.id, self.core, self.tasks, self.order, self.out = id_, core, tasks, list(order), out
        self.progress, self.logger_for, self.device, self.j = progress, logger_for, device, j
        self.save, self.now, self.acquire_fn, self.route_fn = save, now, acquire_fn, route_fn
        self.answer_fn, self.registry_cls, self.base_gate = answer_fn, registry_cls, base_gate
        self.gate_answer_fn, self.train_fn = gate_answer_fn, train_fn
        self.register_factory, self.probe_fn = register_factory, probe_fn
        self.cards_dir = out / "cards" / f"id{id_}"
        self.registry = registry_cls(cards_dir=self.cards_dir)
        self.kept: list[str] = []
        self.data: dict = {}
        j.update({"id": id_, "order": self.order, "stages": {}, "audit": {}, "persistence": {}, "kept": self.kept})

    def block(self, skill: str) -> dict:
        if skill not in self.data:
            self.data[skill] = blocks(self.id, self.tasks[skill])
        return self.data[skill]

    def cell(self, name: str, index: int, n: int, cap: float) -> None:
        base.CELL_CAP_S = cap  # start_cell sets the cell's deadline from it
        self.progress.start_cell(name, index, n)

    # ------------------------------------------------------------ the served path
    def ask(self, query: str, registry, cache: dict) -> dict:
        """The production path: route, then the organ answers and must pass the card's floor and check."""
        r = self.route_fn(query, registry, self.core)
        rec = {"query": query, "routed_organ": r.organ, "stage": r.stage, "answer": None, "confidence": None,
               "verified": False}
        if r.organ is not None:
            a = self.answer_fn(query, registry.get(r.organ), cache, self.core, device=self.device)
            rec.update(answer=a.answer, confidence=round(a.confidence, 4), verified=bool(a.verified))
        rec["answered"] = rec["routed_organ"] is not None and rec["verified"]
        return rec

    def score_correct(self, skill: str, items: list, registry, cache: dict, label: str) -> list[dict]:
        rows = []
        for e in items:
            rec = self.ask(e.query, registry, cache)
            rec["expected"] = e.answer
            rec["exact"] = rec["answered"] and rec["routed_organ"] == skill and rec["answer"] == e.answer
            rows.append(rec)
            self.progress.update(label, skill=skill, set="correct", done=len(rows), of=len(items),
                                 correct=sum(r["exact"] for r in rows))
        return rows

    def score_refuse(self, skill: str, items: list, registry, cache: dict, label: str) -> list[dict]:
        rows = []
        for group, query in items:
            rec = self.ask(query, registry, cache)
            rec["group"] = group
            rows.append(rec)
            self.progress.update(label, skill=skill, set="must refuse", done=len(rows), of=len(items),
                                 refused=sum(not r["answered"] for r in rows))
        return rows

    # ------------------------------------------------------------ what a later episode changes (defaults: Ep99)
    def decider(self, skill: str, records: list) -> Decider:
        return live_decider(self.id, skill, records)

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        """Further arguments of the acquisition."""
        return {}

    # ------------------------------------------------------------ learn and certify
    def learn(self, skill: str, index: int, n_cells: int) -> None:
        name = f"{skill}_id{self.id}_learn"
        self.cell(name, index, n_cells, LEARN_CAP_S)
        t = self.now()
        d = self.block(skill)
        stage: dict = {"seeds": [[e.query, e.answer] for e in d["seeds"]], "rounds": [], "pool": [], "supply": [],
                       "sizes": [], "card": {}, "check": {}, "serve": {}, "served_details": [],
                       "held_out_queries": held_out_queries(d), "live_decisions": []}
        self.j["stages"][skill] = stage
        gate_fn = make_user_validation_gate(d["user_val"], d["gate_eval"], stage["rounds"], base_gate=self.base_gate,
                                            answer_fn=self.gate_answer_fn)
        undo = ep90.instrument_amplify(self.core, stage["pool"])
        sup = InputSupply(d["inputs"])
        self.core.amplify_input_supply = sup
        self.core.amplify_value_fill = None
        self.core.amplify_diversity = None
        lg = self.logger_for(name)

        def score_fn(reg, names: list[str]) -> dict:
            """The served path on the user's held-out sets. Only counts are returned to the core's side."""
            cache: dict = {}
            counts, details = {}, {}
            for other in names:
                b = self.block(other)
                own = other == skill
                right = self.score_correct(other, b["serve"] if own else b["serve"][:N_EARLIER_SERVE], reg, cache,
                                           "scoring served path")
                counts[other] = [sum(r["exact"] for r in right), len(right)]
                details[other] = {"correct": right}
                if own:
                    wrong = self.score_refuse(other, b["serve_refuse"], reg, cache, "scoring served path")
                    counts[other] += [sum(not r["answered"] for r in wrong), len(wrong)]
                    details[other]["refuse"] = wrong
            stage["served_details"].append(details)
            self.save()
            return counts

        register = self.register_factory(
            lambda: unlabeled_inputs(sup), self.out / "route_tests" / f"id{self.id}" / skill, self.id % 4, stage,
            route_fn=self.route_fn, registry_cls=self.registry_cls, score_fn=score_fn,
            decider=self.decider(skill, stage["live_decisions"]), refusal_tool=True,
            serve_template=prompts.SERVE_REFUSAL_PROMPT_TEMPLATE)
        try:
            res = self.acquire_fn(
                self.core, self.registry, d["seeds"], skill, sup, gate_fn, len(d["user_val"]), ep86.TRAIN_CONFIG,
                checkpoints_root=self.out / "organs" / name, deadline=t + SKILL_BUDGET_S,
                menu_shift=hashed_shift(f"ep99:{self.id}:{skill}:remediation") % 4, device=self.device, logger=lg,
                now=self.now, train_fn=self.train_fn, register_fn=register,
                size_fn=make_size_fn(self.device, stage["sizes"], probe_fn=self.probe_fn),
                **self.acquire_extras(skill, d, stage, sup))
            stage["registered"] = bool(res.registered)  # the training gate; publication and keeping come after
            stage["acq"] = {"status": "done", "reason": res.reason, "mode": res.amplify_mode,
                            "seed_accuracy": res.gate.seed_accuracy if res.gate else None,
                            "val_accuracy": res.gate.val_accuracy if res.gate else None}
        except base.CellTimeout as exc:
            stage["registered"] = bool(stage["rounds"] and stage["rounds"][-1]["passed"])
            stage["acq"] = {"status": "timeout", "reason": str(exc)}
        except torch.cuda.OutOfMemoryError as exc:
            stage["registered"] = bool(stage["rounds"] and stage["rounds"][-1]["passed"])
            stage["acq"] = {"status": "out_of_memory", "reason": str(exc)[:500]}
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            stage["registered"] = False
            stage["acq"] = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-2500:]}
        finally:
            undo()
            self.core.amplify_input_supply = None
        self.progress.deadline = None
        stage["supply"] = sup.calls
        stage["label_audit"] = ep95.label_audit(sup.calls, d["truth"])
        stage["trace"] = ep95.trace(getattr(lg, "path", None))
        stage["acq"]["seconds"] = round(self.now() - t, 1)
        card = self.registry.get(skill)
        stage["published_card"] = card.to_dict() if card is not None else None
        self.save()
        self.progress.end_cell({"cell": name, "status": stage["acq"]["status"], "registered": stage["registered"],
                                "published": card is not None,
                                "check": card.answer_check.get("kind") if card is not None else None})

    def certify(self, skill: str, index: int, n_cells: int) -> None:
        name = f"{skill}_id{self.id}_certify"
        self.cell(name, index, n_cells, CERTIFY_CAP_S)
        stage = self.j["stages"][skill]
        details: dict = {}

        def score(other: str) -> tuple:
            b, cache = self.block(other), {}
            right = self.score_correct(other, b["cert"], self.registry, cache, "certifying")
            wrong = self.score_refuse(other, b["cert_refuse"], self.registry, cache, "certifying")
            details[other] = {"correct": right, "refuse": wrong}
            return (sum(r["exact"] for r in right), len(right), sum(not r["answered"] for r in wrong), len(wrong))

        try:
            if stage["acq"]["status"] != "done":  # an unfinished stage keeps no organ
                self.registry.remove(skill)
                report = {"certified": False, "reason": f"stage ended: {stage['acq']['status']}", "new": None,
                          "earlier": {}}
            else:
                report = certify(skill, self.registry, list(self.kept), score)
            stage["certify_status"] = "done"
        except base.CellTimeout as exc:
            self.registry.remove(skill)
            report = {"certified": False, "reason": f"timeout: {exc}", "new": None, "earlier": {}}
            stage["certify_status"] = "timeout"
        except Exception as exc:  # noqa: BLE001
            self.registry.remove(skill)
            report = {"certified": False, "reason": f"error: {exc!r}", "new": None, "earlier": {}}
            stage["certify_status"] = "error"
            stage["certify_traceback"] = traceback.format_exc()[-2500:]
        self.progress.deadline = None
        report["details"] = details
        stage["certification"] = report
        if report["certified"]:
            self.kept.append(skill)
        stage["told_user"] = (f"{skill}: learned and registered" if report["certified"]
                              else f"{skill}: not learned, no organ registered ({report['reason']})")
        self.save()
        self.progress.end_cell({"cell": name, "status": stage["certify_status"], "registered": report["certified"]})

    # ------------------------------------------------------------ read-only, on the final population
    def audit(self, index: int, n_cells: int) -> None:
        name = f"audit_id{self.id}"
        self.cell(name, index, n_cells, AUDIT_CAP_S)
        try:
            cache: dict = {}
            for skill in self.j["stages"]:
                b = self.block(skill)
                kept = skill in self.kept
                items = b["audit"] if kept else b["audit"][:N_AUDIT_UNKEPT]
                rec = {"kept": kept, "correct": self.score_correct(skill, items, self.registry, cache, "auditing")}
                if kept:
                    rec["refuse"] = self.score_refuse(skill, b["audit_refuse"], self.registry, cache, "auditing")
                self.j["audit"][skill] = rec
                self.save()
            again, cache2 = self.registry_cls(cards_dir=self.cards_dir), {}
            for skill in self.kept:
                first = self.j["audit"][skill]["correct"][:N_PERSIST]
                self.j["persistence"][skill] = [
                    all(self.ask(r["query"], again, cache2)[k] == r[k] for k in ("routed_organ", "answer", "verified"))
                    for r in first]
            self.j["cards"] = [c.to_dict() for c in self.registry.list()]
            self.j["audit_status"] = "done"
        except base.CellTimeout as exc:
            self.j["audit_status"] = f"timeout: {exc}"
        except Exception as exc:  # noqa: BLE001
            self.j["audit_status"] = f"error: {exc!r}"
            self.j["audit_traceback"] = traceback.format_exc()[-2500:]
        self.progress.deadline = None
        self.save()
        self.progress.end_cell({"cell": name, "status": self.j["audit_status"]})


def session(core, tasks: dict, orders: dict, ids: list, out: Path, progress, logger_for, device: str, results: dict,
            save=lambda: None, now=time.time, run_cls=Run, **run_kwargs) -> None:
    """Zero-shot, then every run. `results` is filled as the session goes."""
    t0 = now()
    n_cells = 1 + sum(2 * len(orders[i]) + 1 for i in ids)
    progress.start_cell("zero_shot", 1, n_cells)
    progress.deadline = None
    results["zero_shot"] = zero_shot(core, tasks, update=lambda **kw: progress.update("zero-shot", **kw))
    save()
    progress.end_cell({"cell": "zero_shot", "status": "done"})
    index = 1
    for id_ in ids:
        j: dict = {"id": id_, "status": "running"}
        results["ids"].append(j)  # listed from the start, so every finished cell is saved (and mirrored) at once
        tj = now()
        try:
            run = run_cls(id_, core, tasks, orders[id_], out, progress, logger_for, device, j, save=save, now=now,
                          **run_kwargs)
            for skill in orders[id_]:
                index += 2
                skip = ("ineligible" if not results["zero_shot"][skill]["eligible"]
                        else "not_run" if now() - t0 > NO_NEW_RUN_AFTER_S else None)
                if skip:
                    j.setdefault("skipped", {})[skill] = skip
                    print(f"[ep99] id {id_} {skill}: {skip}", flush=True)
                    continue
                run.learn(skill, index - 1, n_cells)
                run.certify(skill, index, n_cells)
                s = j["stages"][skill]
                c = s["certification"]
                print(f"[ep99] id {id_} {skill}: acq={s['acq']['status']} gate={s['registered']} "
                      f"card={s['published_card'] is not None} certified={c['certified']} cert={c['new']} "
                      f"served={[x['scores'].get(skill) for x in (s.get('serve') or {}).get('configs', [])]} "
                      f"{s['acq']['seconds']}s", flush=True)
            index += 1
            if j["stages"]:
                run.audit(index, n_cells)
            j["status"] = "done"
        except Exception as exc:  # noqa: BLE001
            j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
        j["seconds"] = round(now() - tj, 1)
        save()
        print(f"[ep99] id {id_}: status={j['status']} {j['seconds']}s kept={j.get('kept')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep99_journey")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    tasks, orders = load_tasks()
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    results: dict = {"ids": [], "started_at": time.time(), "skill_budget_s": SKILL_BUDGET_S,
                     "tasks": {n: t.kind for n, t in tasks.items()}, "orders": {str(k): v for k, v in orders.items()},
                     "weights_verified_after": False}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        session(core, tasks, orders, IDS, out, progress,
                lambda n: base.ProgressLogger(n, out / "sessions", progress), device, results, save=save)
    results["weights_verified_after"] = True
    results["summary"] = an99.summarize(results)
    results["finished_at"] = time.time()
    save()
    progress.update("all runs done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
