"""Episode 100: Ep99's tool and generator defects fixed, label evidence and a label-review decision for the core, an
interface probe with the real core before any measured task, then tasks never used before on the frozen system
(pre-registered in ep100_label_review_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM.

  1. probe (throwaway tasks, id 299): every decision interface is called on prepared states, then the whole lifecycle runs
     on two throwaway tasks. If a stop rule is met, nothing else runs.
  2. zero-shot on the measured tasks (spec section 2: under 5 of 100, else the task is not run)
  3. runs 200 and 201, as Ep99: per task learn and certify; then audit and registry reload
Analysis: scripts/lifecycle_ep100_analyze.py.

    python scripts/lifecycle_ep100_journey_run.py --out runs/lifecycle_ep100_journey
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
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.task_spec import draw_correct, draw_refuse  # noqa: E402
from organism.loop import core_decided as cd  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop.core_owned import make_core_owned_register  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.label_review import USER_CHECK_BUDGET, LabelReview  # noqa: E402
from organism.loop.reask import ATTEMPTS  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.loop.size_tool import make_size_fn, measure_cost  # noqa: E402
from organism.organs.trainer import generate_answer  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_analyze as an100  # noqa: E402

EP = "ep100"
IDS = [200, 201]      # fresh: unused by earlier episodes
PROBE_ID = 299        # throwaway tasks only
N_PROBE_INPUTS = 200  # inputs of a direct probe (the journey probe has the full supply)
PROBE_LABELS = 40
PROBE_SCORES = [12, 30, 18, 30]  # the made-up served counts a probed serving decision is shown
ZERO_SHOT_N, ZERO_SHOT_LIMIT, ZERO_SHOT_TOKENS = ep99.ZERO_SHOT_N, ep99.ZERO_SHOT_LIMIT, ep99.ZERO_SHOT_TOKENS
NO_NEW_RUN_AFTER_S = 9.0 * 3600  # from the start of the session, probe included


def load_tasks() -> tuple[dict, dict, dict]:
    """(measured tasks, their orders, throwaway tasks)."""
    from organism.eval import ep100_tasks as t

    return t.TASKS, t.ORDERS, t.PROBE_TASKS


def blocks(id_: int, task) -> dict:
    """As Ep99, but no request is, or contains, another request of the same task and run."""
    taken: set = set()

    def rng(name: str) -> random.Random:
        return random.Random(f"{id_}:{task.name}:{name}:{EP}")

    def ex(pairs):
        return [Example(q, a) for q, a in pairs]

    stream = draw_correct(task, ep99.N_SEEDS + ep99.N_INPUTS, rng("stream"), taken, whole=True)
    out = {"seeds": ex(stream[:ep99.N_SEEDS]), "inputs": [q for q, _a in stream[ep99.N_SEEDS:]],
           "truth": dict(stream[ep99.N_SEEDS:])}  # the simulated user's knowledge of the inputs, and the label audit
    for name, n in ep99.BLOCKS_CORRECT.items():
        out[name] = ex(draw_correct(task, n, rng(name), taken, whole=True))
    for name, n in ep99.BLOCKS_REFUSE.items():
        out[name] = draw_refuse(task, n, rng(name), taken, whole=True)
    return out


def train_fit(model, tokenizer, pairs: list, device: str, answer_fn=generate_answer) -> float:
    return sum(answer_fn(model, tokenizer, q, device) == a for q, a in pairs) / len(pairs)


def earlier_lines(stages: dict, current: str) -> list[str]:
    """What the training of this run's earlier tasks looked like: evidence about past training."""
    out = []
    for name, stage in stages.items():
        if name == current:
            continue
        rounds = stage.get("rounds") or []
        trainings = (stage.get("trace") or {}).get("trainings") or []
        kept = bool((stage.get("certification") or {}).get("certified"))
        if not rounds or not trainings:
            out.append(f"  {name}: no organ was trained; kept: no")
            continue
        i = max(range(min(len(rounds), len(trainings))), key=lambda k: rounds[k]["user_val_accuracy"])
        t, s = trainings[i], trainings[i].get("settings") or {}
        out.append(f"  {name}: best of {len(rounds)} trainings: organ {t['organ_target_params']:,}, pool "
                   f"{t['pool_size']}, batch size {s.get('batch_size')}, learning rate {s.get('lr')}, weight decay "
                   f"{s.get('weight_decay')}, epochs run {t.get('epochs')}, user validation accuracy "
                   f"{rounds[i]['user_val_accuracy']:.0%}; kept: {'yes' if kept else 'no'}")
    return ["earlier skills of this user (best training of each):"] + out if out else []


class Run(ep99.Run):
    attempts = ATTEMPTS
    fit_fn = staticmethod(train_fit)

    def block(self, skill: str) -> dict:
        if skill not in self.data:
            self.data[skill] = blocks(self.id, self.tasks[skill])
        return self.data[skill]

    def decider(self, skill: str, records: list):
        d = ep99.live_decider(self.id, skill, records)
        d.attempts = self.attempts
        d.shift_fn = lambda kind, n: ep99.hashed_shift(f"{EP}:{self.id}:{skill}:{kind}:{n}")
        return d

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        stage["label_review"] = {}
        review = LabelReview(d["seeds"], supply, lambda qs: [d["truth"][q] for q in qs],
                             self.decider(skill, stage["live_decisions"]), stage["label_review"],
                             tag=f"{EP}:{self.id}:{skill}")
        return {"attempts": self.attempts, "review": review, "train_fit_fn": self.fit_fn, "retrain_options": True,
                "notes_fn": lambda: earlier_lines(self.j["stages"], skill)}


# ------------------------------------------------------------------ the interface probe
class ProbeOrgan:
    """No model: answers from the task's truth, wrongly for about a third of the requests, with two confidence levels.
    Used only to put the card, check and serving interfaces in front of the real core."""
    truth: dict = {}

    def __init__(self, checkpoint=None, calibration=None, device="cpu"):
        from organism.organs.organ import ConfidenceCalibration

        self.calibration = calibration or ConfidenceCalibration()

    def _right(self, q: str) -> bool:
        return q in self.truth and sum(map(ord, q)) % 3 != 0

    def generate(self, q: str) -> str:
        a = self.truth.get(q)
        if a is None:
            return "unknown"
        return a if self._right(q) else a[::-1]

    def _generate_with_logprobs(self, q: str):
        return self.generate(q), [-0.05 if self._right(q) else -1.5]

    def confidence(self, q: str) -> float:
        return self.calibration.apply(self._generate_with_logprobs(q)[1][0])


def direct_probe(core, task, out: Path, progress, logger, device: str, probe_fn=measure_cost,
                 register_factory=make_core_owned_register, registry_cls=Registry, route_fn=None) -> list[dict]:
    """Every decision interface once or more on prepared states of one throwaway task. Nothing is trained."""
    d = blocks(PROBE_ID, task)
    results: list[dict] = []
    supply = InputSupply(d["inputs"][:N_PROBE_INPUTS])
    run = cd.SkillRun(d["seeds"], supply, len(d["user_val"]), time.time() + ep99.SKILL_BUDGET_S, time.time,
                      attempts=ATTEMPTS)
    decider = ep99.live_decider(PROBE_ID, task.name, [])
    decider.attempts = ATTEMPTS

    def new_review(state: str) -> LabelReview:
        """Each prepared state has its own review, so no state starts with another's checks or relabellings spent."""
        return LabelReview(d["seeds"], supply, lambda qs: [d["truth"][q] for q in qs], decider, {},
                           tag=f"{EP}:probe:{task.name}:{state}")

    current = [new_review("own")]
    size_records: list = []
    pool: list = []
    rule = ["The output is derived from the input."]

    def probe(name: str, fn) -> None:
        progress.update("probing interface", task=task.name, interface=name, done=len(results))
        rec = {"task": task.name, "interface": name, "ok": True}
        try:
            rec["value"] = str(fn())[:300]
        except cd.Declined as exc:  # a decision, not a defect
            rec["value"] = str(exc)
        except base.CellTimeout:
            raise
        except Exception as exc:  # noqa: BLE001  (NoDecision included)
            rec.update(ok=False, error=repr(exc)[:500], traceback=traceback.format_exc()[-1500:])
        results.append(rec)

    def label(n: int, strict: bool = False):
        supply.agree_extra = LabelReview.strict_agreement if strict else 0
        try:
            res = core.amplify(current[0].worked(), n_target=n)
        finally:
            supply.agree_extra = 0
        rule[0] = res.rule
        return res

    def first_pool():
        pool[:] = label(PROBE_LABELS).examples
        return f"{len(pool)} labels"

    def synthetic(accepted: bool):
        rows = [[q, d["truth"][q][::-1], accepted] for q in supply.inputs[:PROBE_LABELS]]
        supply.calls.append({"mode": "direct", "fresh": True, "labeled": rows})
        return [Example(q, a) for q, a, ok in rows if ok]

    def review_loop(state: str, items: list):
        current[0] = new_review(state)
        return len(current[0].review(core, run, items, rule[0], label, logger, 1))

    def ask_amount():
        current[0] = review = new_review("amount")
        review._ask_user(core, run, review.label_evidence(core, rule[0], pool), logger, 1)
        return len(review.checked)

    def size(**kw):
        max_probes = kw.pop("max_probes", None)
        fn = make_size_fn(device, size_records, probe_fn=probe_fn,
                          **({} if max_probes is None else {"max_probes": max_probes}))
        return fn(core, run, logger, 1, **kw)

    def remediation():
        gate = cd.UserGateResult(passed=False, seed_accuracy=0.4, val_accuracy=0.3, seed_accuracy_threshold=0.9,
                                 val_accuracy_threshold=0.8, user_val_accuracy=0.3,
                                 failed_seed_examples=[(e.query, e.answer, "x") for e in d["seeds"][:3]],
                                 failed_val_examples=[])
        return cd.choose_action(core, run, gate, 2_000_000, 1, logger, 1, extra=tuple(cd.RETRAIN_REMEDIATIONS))

    def supervise():
        rows = [{"step": 50 * k, "epoch": 5 * k, "train_loss": 1.0 / k, "val_loss": 1.1 / k,
                 "best_val_loss": 1.1 / k} for k in range(1, 6)]
        return cl.make_training_supervisor(core, logger, 1, 100, hard_cap=cd.HARD_MAX_EPOCHS)(rows)

    probe("data_amount", lambda: cd.choose_amount(core, run, "training examples", cd.MIN_POOL, run.total_inputs,
                                                  logger, 1))
    core.amplify_input_supply = supply
    try:
        probe("labelling", first_pool)
        run.state.pool = list(pool)
        probe("user_check_amount", ask_amount)  # first: the latest labels are still the core's own
        probe("label_review_own_labels", lambda: review_loop("own", list(pool)))
        probe("label_review_wrong_labels", lambda: review_loop("wrong", synthetic(True)))
        probe("label_review_no_labels", lambda: review_loop("none", synthetic(False)))
    finally:
        core.amplify_input_supply = None
    run.state.pool = [Example(q, d["truth"][q]) for q in supply.inputs[:100]]
    probe("organ_size", size)
    probe("organ_size_no_measurement", lambda: size(max_probes=0))
    probe("organ_resize", lambda: size(exclude=size_records[-1]["chosen"] or 2_000_000))
    for key in cd.SETTINGS:
        probe(f"setting_{key}", lambda key=key: cd.choose_setting(core, run, key, logger, 1, 2_000_000))
    probe("remediation", remediation)
    probe("training_supervision", supervise)

    def card_check_serve():
        ProbeOrgan.truth = {**d["truth"], **{e.query: e.answer for k in ep99.BLOCKS_CORRECT for e in d[k]}}
        report: dict = {}
        extra = {} if route_fn is None else {"route_fn": route_fn}
        register = register_factory(
            lambda: d["inputs"][:20], out / "route_tests" / "probe" / task.name, 0, report, registry_cls=registry_cls,
            organ_cls=ProbeOrgan, score_fn=lambda reg, names: {task.name: list(PROBE_SCORES)}, decider=decider,
            refusal_tool=True, serve_template=ep99.prompts.SERVE_REFUSAL_PROMPT_TEMPLATE, **extra)
        registry = registry_cls(cards_dir=out / "cards" / f"probe_{task.name}")
        out.mkdir(parents=True, exist_ok=True)
        val = [(q, d["truth"][q]) for q in d["inputs"][100:140]]
        register(core, registry, task.name, d["seeds"], val, [],
                 SimpleNamespace(checkpoint_path=str(out / "probe_organ.pt")),
                 SimpleNamespace(seed_accuracy=1.0, val_accuracy=1.0), 1.0, device, logger)
        bad = [report[k]["no_decision"] for k in ("card", "check", "serve")
               if (report.get(k) or {}).get("no_decision")]
        if bad:
            raise cd.NoDecision(bad[0]["kind"], bad[0]["raw_output"])
        reached = [k for k in ("card", "check", "serve") if report.get(k)]
        return f"reached {reached}"

    probe("card_check_serve", card_check_serve)
    return results


def journey_defects(j: dict) -> list[str]:
    """Stop rules on the journey probe: a stage that ended in an error or by an unreadable reply."""
    found = []
    if j.get("status") != "done":
        found.append(f"probe journey ended {j.get('status')}: {j.get('error')}")
    for skill, s in (j.get("stages") or {}).items():
        acq = s.get("acq") or {}
        if acq.get("status") in ("error", "out_of_memory"):
            found.append(f"{skill}: acquisition {acq.get('status')} {acq.get('error') or acq.get('reason')}")
        if "NO_DECISION" in str(acq.get("reason")):
            found.append(f"{skill}: {acq.get('reason')}")
        for part in ("card", "check", "serve"):
            nd = (s.get(part) or {}).get("no_decision")
            if nd:
                found.append(f"{skill}: {part} NO_DECISION {nd}")
        if s.get("certify_status") == "error":
            found.append(f"{skill}: certification error {s.get('certify_traceback', '')[-300:]}")
    return found


def run_probe(core, probe_tasks: dict, out: Path, progress, logger_for, device: str, report: dict, save=lambda: None,
              now=time.time, run_cls=Run, direct_fn=direct_probe, **run_kwargs) -> None:
    """Fills `report`: {"direct": [...], "journey": {...}, "reasons": [...], "passed": bool}."""
    t0 = now()
    report.update(direct=[], journey={}, reasons=[], passed=False)
    n = len(probe_tasks)
    for k, (name, task) in enumerate(probe_tasks.items(), start=1):
        cell = f"probe_direct_{name}_id{PROBE_ID}"
        base.CELL_CAP_S = ep99.LEARN_CAP_S
        progress.start_cell(cell, k, 3 * n)
        try:
            report["direct"] += direct_fn(core, task, out / "probe", progress, logger_for(cell), device)
        except base.CellTimeout as exc:
            report["reasons"].append(f"{name}: direct probe timed out: {exc}")
        except Exception as exc:  # noqa: BLE001
            report["reasons"].append(f"{name}: direct probe failed: {exc!r} {traceback.format_exc()[-1500:]}")
        progress.deadline = None
        save()
        progress.end_cell({"cell": cell, "status": "done"})
    report["reasons"] += [f"{r['task']}: {r['interface']}: {r.get('error')}" for r in report["direct"] if not r["ok"]]
    if report["reasons"]:  # do not spend quota on the journey probe once a stop rule is met
        report["seconds"] = round(now() - t0, 1)
        save()
        return
    j = report["journey"]
    j["status"] = "running"
    try:
        run = run_cls(PROBE_ID, core, probe_tasks, list(probe_tasks), out, progress, logger_for, device, j, save=save,
                      now=now, **run_kwargs)
        for k, skill in enumerate(probe_tasks):
            run.learn(skill, n + 2 * k + 1, 3 * n)
            run.certify(skill, n + 2 * k + 2, 3 * n)
        j["status"] = "done"
    except Exception as exc:  # noqa: BLE001
        j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
    report["reasons"] += journey_defects(j)
    hits = an100.leak_scan(j, out / "sessions", PROBE_ID)["hits"]
    if hits:
        report["reasons"].append(f"held-out requests found in core inputs: {hits[:5]}")
    report["passed"] = not report["reasons"]
    report["seconds"] = round(now() - t0, 1)
    save()


def zero_shot(core, tasks: dict, update=lambda **kw: None) -> dict:
    out = {}
    for k, (name, task) in enumerate(tasks.items(), start=1):
        items = draw_correct(task, ZERO_SHOT_N, random.Random(f"{name}:zeroshot:{EP}"), set())
        raws = core.generate_many([q for q, _a in items], temperature=0.0, max_new_tokens=ZERO_SHOT_TOKENS)
        rows = [[q, a, r, r.strip() == a] for (q, a), r in zip(items, raws)]
        correct = sum(row[3] for row in rows)
        out[name] = {"correct": correct, "n": len(rows), "eligible": correct < ZERO_SHOT_LIMIT, "rows": rows}
        update(task=name, correct=correct, done=k, of=len(tasks))
    return out


def session(core, tasks: dict, orders: dict, probe_tasks: dict, ids: list, out: Path, progress, logger_for, device: str,
            results: dict, save=lambda: None, now=time.time, run_cls=Run, direct_fn=direct_probe, **run_kwargs) -> None:
    """The probe, then (only if it passed) zero-shot and every run. `results` is filled as the session goes."""
    t0 = now()
    report: dict = {}
    results["probe"] = report
    run_probe(core, probe_tasks, out, progress, logger_for, device, report, save=save, now=now, run_cls=run_cls,
              direct_fn=direct_fn, **run_kwargs)
    print(f"[{EP}] probe passed={report['passed']} {report.get('seconds')}s reasons={report['reasons']}", flush=True)
    if not report["passed"]:
        return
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
                    print(f"[{EP}] id {id_} {skill}: {skip}", flush=True)
                    continue
                run.learn(skill, index - 1, n_cells)
                run.certify(skill, index, n_cells)
                s = j["stages"][skill]
                c = s["certification"]
                print(f"[{EP}] id {id_} {skill}: acq={s['acq']['status']} reason={s['acq'].get('reason')} "
                      f"gate={s['registered']} card={s['published_card'] is not None} certified={c['certified']} "
                      f"cert={c['new']} user_checks={len(s['label_review'].get('checks') or [])} "
                      f"{s['acq']['seconds']}s", flush=True)
            index += 1
            if j["stages"]:
                run.audit(index, n_cells)
            j["status"] = "done"
        except Exception as exc:  # noqa: BLE001
            j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
        j["seconds"] = round(now() - tj, 1)
        save()
        print(f"[{EP}] id {id_}: status={j['status']} {j['seconds']}s kept={j.get('kept')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep100_journey")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    tasks, orders, probe_tasks = load_tasks()
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    results: dict = {"ids": [], "started_at": time.time(), "skill_budget_s": ep99.SKILL_BUDGET_S,
                     "attempts": ATTEMPTS, "user_check_budget": USER_CHECK_BUDGET,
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
        session(core, tasks, orders, probe_tasks, IDS, out, progress,
                lambda n: base.ProgressLogger(n, out / "sessions", progress), device, results, save=save)
    results["weights_verified_after"] = True
    results["summary"] = an100.summarize(results)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
