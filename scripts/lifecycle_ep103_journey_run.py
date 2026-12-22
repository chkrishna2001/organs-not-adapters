"""Episode 103: Ep102's lifecycle with the answer-check tool over the whole served path (the core can always adopt any
measured setting or none, and sees router, organ, floor and judgement on its own test requests), on tasks never used
before (pre-registered in ep103_served_path_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM.

  1. probe (a throwaway task, id 599): every new core-facing skill on a real trained organ with the real router, then the
     whole lifecycle on that task. If a stop rule is met, nothing else runs.
  2. zero-shot on the measured tasks
  3. runs 230 and 231: per task learn, certify and audit, so that every finished task run is complete by itself. The core
     weights are checked after each run.
The session ends by itself before the kernel limit. Analysis: scripts/lifecycle_ep103_analyze.py.

    python scripts/lifecycle_ep103_journey_run.py --out runs/lifecycle_ep103_journey
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core import prompts  # noqa: E402
from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import core_decided as cd  # noqa: E402
from organism.loop.core_owned import CardTool, build_check_set, build_refusals, make_core_owned_register  # noqa: E402
from organism.loop.core_owned import N_OWN_TESTS, REFUSAL_CHECK_TEMPLATES  # noqa: E402
from organism.loop.check_evidence import score_text  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.orchestrator import route_query  # noqa: E402
from organism.loop.path_tool import NO_FLOOR, PathTool  # noqa: E402
from organism.loop.session_log import SessionLogger, maybe_log  # noqa: E402
from organism.organs.doubt_organ import DoubtOrgan, no_calibration  # noqa: E402
from organism.organs.model import TinyLM  # noqa: E402
from organism.organs.sizing import config_for_params  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402
from organism.organs.trainer import TrainConfig, seed_everything, train  # noqa: E402
from organism.registry.registry import CapabilityCard, Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep86_e2e_run as ep86  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep102_journey_run as m102  # noqa: E402
import lifecycle_ep103_analyze as an103  # noqa: E402

EP = "ep103"
IDS = [230, 231]  # fresh: unused by earlier episodes
PROBE_ID = 599    # throwaway tasks only
HARD_END_S = 5.1 * 3600        # from the start of the session: no cell runs past this
NO_NEW_RUN_AFTER_S = HARD_END_S - 40 * 60  # no task run starts later than this
DIRECT_CAP_S = 30 * 60
TASK_AUDIT_CAP_S = 15 * 60
# The probe's own organ: trained by the harness only so that the new interfaces can be tried on a real organ before any
# measured run. Nothing about it is a result.
PROBE_ORGAN_PARAMS, PROBE_ORGAN_PAIRS, PROBE_ORGAN_VAL, PROBE_ORGAN_EPOCHS = 1_000_000, 2000, 200, 80
MISMATCH_PERCENT = 5  # the tool's served-path figures may differ from the served path on at most this share of requests
PROGRAM_TRIES = 3

register103 = functools.partial(make_core_owned_register, check_tool_cls=PathTool, score_text=score_text,
                                organ_cls=DoubtOrgan, calibrate_fn=no_calibration, answer_fn=m102.answer_doubt)


def configure(module=m100) -> None:
    """Ep100's session code with this episode's ids, random-stream tag and start deadline."""
    module.EP, module.PROBE_ID, module.NO_NEW_RUN_AFTER_S = EP, PROBE_ID, NO_NEW_RUN_AFTER_S


def load_tasks() -> tuple[dict, dict, dict]:
    """(measured tasks, their orders, throwaway tasks)."""
    from organism.eval import ep103_tasks as t

    return t.TASKS, t.ORDERS, t.PROBE_TASKS


class Run(m102.Run):
    """Ep102's run, with cells bounded by the session's hard end and an audit after each task."""

    hard_end = float("inf")

    def __init__(self, *args, **kw):
        factory = kw.get("register_factory", register103)
        kw["register_factory"] = functools.partial(factory, answer_fn=kw.get("answer_fn", m102.answer_doubt))
        super().__init__(*args, **kw)

    def cell(self, name: str, index: int, n: int, cap: float) -> None:
        super().cell(name, index, n, max(1.0, min(cap, self.hard_end - self.now())))

    def audit_task(self, skill: str, index: int, n_cells: int) -> None:
        """Read-only, on the population as it is right after this task: fresh requests of this task, then, for a kept
        organ, a registry reload."""
        name = f"{skill}_id{self.id}_audit"
        self.cell(name, index, n_cells, TASK_AUDIT_CAP_S)
        stage = self.j["stages"][skill]
        stage["organs_at_audit"] = list(self.kept)
        try:
            cache: dict = {}
            b, kept = self.block(skill), skill in self.kept
            items = b["audit"] if kept else b["audit"][:ep99.N_AUDIT_UNKEPT]
            rec = {"kept": kept, "correct": self.score_correct(skill, items, self.registry, cache, "auditing")}
            if kept:
                rec["refuse"] = self.score_refuse(skill, b["audit_refuse"], self.registry, cache, "auditing")
            self.j["audit"][skill] = rec
            if kept:
                again, cache2 = self.registry_cls(cards_dir=self.cards_dir), {}
                self.j["persistence"][skill] = [
                    all(self.ask(r["query"], again, cache2)[k] == r[k] for k in ("routed_organ", "answer", "verified"))
                    for r in rec["correct"][:ep99.N_PERSIST]]
            self.j["cards"] = [c.to_dict() for c in self.registry.list()]
            stage["audit_status"] = "done"
        except base.CellTimeout as exc:
            stage["audit_status"] = f"timeout: {exc}"
        except Exception as exc:  # noqa: BLE001
            stage["audit_status"] = f"error: {exc!r}"
            stage["audit_traceback"] = traceback.format_exc()[-2500:]
        self.progress.deadline = None
        self.save()
        self.progress.end_cell({"cell": name, "status": stage["audit_status"]})


# ------------------------------------------------------------------ the probe: new skills on a real trained organ
def train_probe_organ(task, d: dict, out: Path, device: str, train_fn=train, params: int = PROBE_ORGAN_PARAMS,
                      pairs: int = PROBE_ORGAN_PAIRS, epochs: int = PROBE_ORGAN_EPOCHS):
    data = [(q, d["truth"][q]) for q in d["inputs"][:pairs + PROBE_ORGAN_VAL]]
    cfg = TrainConfig.from_yaml(ep86.TRAIN_CONFIG)
    cfg.max_epochs = epochs
    seed_everything(cfg.seed)
    model, tok = TinyLM(config_for_params(params)), ByteTokenizer()
    train_pairs = data[:pairs] + [(e.query, e.answer) for e in d["seeds"]]
    return train_fn(model, tok, train_pairs, data[pairs:], cfg, out / "probe_organ", device=device)


def served_path_match(core, tool: PathTool, specs: list[dict], registry, route_fn, answer_fn, device: str) -> dict:
    """The instrument check: for every own test request, does the served path (router, organ, floor, judgement as
    production code runs them) answer exactly when the tool says it does?"""
    rows = []
    for spec in specs:
        card = CapabilityCard.from_dict(tool.served["card"].to_dict())
        card.answer_check = dict(spec)
        card.checkpoint = spec.get("checkpoint", card.checkpoint)
        registry.add(card)
        cache: dict = {}
        for query, says in tool.predicted(spec).items():
            r = route_fn(query, registry, core)
            does = bool(r.organ is not None
                        and answer_fn(query, registry.get(r.organ), cache, core, device=device).verified)
            rows.append({"check": spec["kind"], "floor": spec["floor"], "query": query, "tool": says, "served": does})
    return {"requests": len(rows), "mismatches": [r for r in rows if r["tool"] != r["served"]],
            "answered": sum(r["served"] for r in rows)}


def direct_probe(core, task, out: Path, progress, logger, device: str, route_fn=route_query,
                 answer_fn=m102.answer_doubt, registry_cls=Registry, organ_cls=DoubtOrgan, train_fn=train,
                 gate_fn_factory=cd.make_user_validation_gate, base_gate=None, gate_answer_fn=None,
                 organ_kw: dict | None = None, detail: dict | None = None) -> list[dict]:
    """Each new core-facing skill, called with the real core on a real trained organ and the real router."""
    d = m100.blocks(PROBE_ID, task)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    detail = {} if detail is None else detail
    state: dict = {}

    def probe(name: str, fn) -> bool:
        progress.update("probing interface", task=task.name, interface=name, done=len(results))
        rec = {"task": task.name, "interface": name, "ok": True}
        try:
            rec["value"] = str(fn())[:600]
        except base.CellTimeout:
            raise
        except Exception as exc:  # noqa: BLE001  (NoDecision included)
            rec.update(ok=False, error=repr(exc)[:500], traceback=traceback.format_exc()[-1500:])
        results.append(rec)
        return rec["ok"]

    def organ():
        tr = train_probe_organ(task, d, out, device, train_fn=train_fn, **(organ_kw or {}))
        state["train"] = tr
        state["organ"] = organ_cls(tr.checkpoint_path, device=device)
        sample = d["user_val"]
        right = sum(state["organ"].generate(e.query) == e.answer for e in sample)
        return f"{tr.epochs_trained} epochs, {tr.wall_clock_seconds:.0f}s, exact on {right} of {len(sample)}"

    def card_and_tool():
        tr = state["train"]
        decider = ep99.live_decider(PROBE_ID, task.name, [])
        decider.attempts = m100.ATTEMPTS
        test_inputs = d["inputs"][-N_OWN_TESTS:]
        checkpoint = str(Path(tr.checkpoint_path).resolve()).replace("\\", "/")

        def draft(fields: dict) -> CapabilityCard:
            return CapabilityCard(name=task.name, description=fields["description"],
                                  example_queries=list(fields["example_queries"]), io_format=fields["io_format"],
                                  checkpoint=checkpoint, routing_tests=list(test_inputs),
                                  answer_check={"kind": "refuse_all", "text": "", "floor": 1.0})

        card_report: dict = {}
        card_tool = CardTool(core, task.name, d["seeds"], test_inputs, [], draft, out / "route_tests", 0, card_report,
                             logger=logger, route_fn=route_fn, registry_cls=registry_cls, decider=decider)
        version = card_tool.choose(write_first=True)
        readable = [v["version"] for v in card_tool.versions if v["card"] is not None]
        if version is None and not readable:
            raise cd.NoDecision("card", card_tool.versions[-1]["raw"])
        card = card_tool.card(version or readable[-1])
        val = [(q, d["truth"][q]) for q in d["inputs"][PROBE_ORGAN_PAIRS:PROBE_ORGAN_PAIRS + 40]]
        cs = build_check_set(state["organ"], val, f"{task.name}:decoys")
        cs["refuse"] = build_refusals(core, state["organ"], d["seeds"], logger=logger)["cases"]
        report: dict = {}
        tool = PathTool(core, task.name, d["seeds"], card.to_dict(), cs, 0, report, logger=logger, decider=decider,
                        templates=REFUSAL_CHECK_TEMPLATES)
        tool.bind_organ(state["organ"], d["seeds"])
        # the further training the core may ask for is the real one, on this organ's own data
        run = cd.SkillRun(d["seeds"], InputSupply(d["inputs"][:100]), len(d["user_val"]),
                          time.time() + ep99.SKILL_BUDGET_S, time.time, attempts=m100.ATTEMPTS, vary_seed=True)
        run.history.append({"round": 1, "organ_params": PROBE_ORGAN_PARAMS, "pool_size": PROBE_ORGAN_PAIRS,
                            "batch_size": 64, "lr": 1e-3, "weight_decay": 0.01, "planned_epochs": tr.epochs_trained,
                            "epochs": tr.epochs_trained, "best_val_loss": tr.best_val_loss,
                            "stop_reason": tr.stop_reason, "seed_accuracy": 1.0, "pool_val_accuracy": 1.0,
                            "user_val_accuracy": 1.0, "label_seconds": 0.0,
                            "train_seconds": tr.wall_clock_seconds, "seed": 0})
        more = {}
        if base_gate is not None:
            more["base_gate"] = base_gate
        if gate_answer_fn is not None:
            more["answer_fn"] = gate_answer_fn
        state["rounds"] = []
        gate_fn = gate_fn_factory(d["user_val"], d["gate_eval"], state["rounds"], **more)
        train_examples = [Example(q, d["truth"][q]) for q in d["inputs"][:PROBE_ORGAN_PAIRS]] + list(d["seeds"])
        val_examples = [Example(q, a) for q, a in val]
        retrainer = cd.Retrainer(core, run, PROBE_ORGAN_PARAMS, train_examples, val_examples, d["seeds"],
                                 ep86.TRAIN_CONFIG, out / "probe_retrain", gate_fn, train_fn, device, logger,
                                 cd.MAX_ROUNDS, True)
        tool.bind_training(retrainer, val, checkpoint, lambda p: organ_cls(p, device=device), d["inputs"][:20])
        tool.bind_served(card, [], route_fn, functools.partial(answer_fn, device=device), registry_cls,
                         out / "served")
        tool.start()
        tool.evidence()
        state["tool"] = tool
        detail["check"], detail["card"] = report, card_report
        return tool.router_lines()

    def match():
        tool = state["tool"]
        signals = sorted(x["confidence"] for x in tool.organs[0]["cs"]["right"])
        floors = [NO_FLOOR] + ([signals[len(signals) // 2]] if signals else [])
        specs = [tool.spec({"organ": 1, "check": c, "floor": f}) for c in (1, 2) for f in floors]
        got = served_path_match(core, tool, specs, registry_cls(cards_dir=out / "match"), route_fn, answer_fn, device)
        detail["served_path_match"] = got
        if len(got["mismatches"]) * 100 > got["requests"] * MISMATCH_PERCENT:
            raise AssertionError(f"tool and served path differ on {len(got['mismatches'])} of {got['requests']}: "
                                 f"{got['mismatches'][:3]}")
        return f"{got['requests']} requests, {len(got['mismatches'])} differ, {got['answered']} answered"

    def row():
        tool = state["tool"]
        before = len(tool.report["failed_actions"])
        got = tool.pick_row(1, 1, 6)
        if len(tool.report["failed_actions"]) > before:
            raise cd.NoDecision("setting_row", "no row number could be read")
        return f"row {tool.report['table_views'][-1]['row']} of {tool.report['table_views'][-1]['rows']}"

    def program():
        tool = state["tool"]
        while len(tool.programs) < PROGRAM_TRIES:
            tool.write_program()
            if not tool.programs[-1]["runs"][-1]["error"]:
                break
        # writing code is optional, so functions that fail are reported, not a stop reason
        return [p["runs"][-1]["error"] or ("returned a setting" if p["runs"][-1]["pick"] else "returned None")
                for p in tool.programs]

    def declines():
        tool = state["tool"]
        failed = len(tool.report["failed_actions"])
        tool.retrain()
        if len(tool.report["failed_actions"]) > failed:
            raise cd.NoDecision("decline_training", tool.report["failed_actions"][-1]["why"])
        record = tool.report["retrains"][-1]
        if not record["requests"]:
            raise cd.NoDecision("decline_requests", "no should-refuse training request was written")
        return (f"asked {record['asked']}, written {record['requests']}, passed the gate {record['passed']}, user "
                f"validation {record['user_val_accuracy']}")

    def stage():
        tool = state["tool"]
        spec = tool.choose()
        got = "adopted none" if spec is None else tool.describe(spec)
        return f"actions {[d['action'] for d in tool.report['decisions']]}; {got}"

    if probe("probe_organ_training", organ) and probe("card_and_served_figures", card_and_tool):
        probe("served_path_match", match)
        probe("setting_row", row)
        probe("selection_function", program)
        probe("decline_training", declines)
        probe("check_stage", stage)
    maybe_log(logger, "probe_detail", rows=[[r["interface"], r["ok"]] for r in results])
    return results


def check_defects(j: dict) -> list[str]:
    """A check stage of the probe journey that ended in neither an adoption nor 'none'."""
    found = []
    for skill, s in (j.get("stages") or {}).items():
        check = s.get("check") or {}
        if check.get("checks") and not (check.get("adoptions") or check.get("declined")):
            found.append(f"{skill}: the check stage ended without an adoption or 'none'")
    return found


def run_probe(core, probe_tasks: dict, out: Path, progress, logger_for, device: str, report: dict, save=lambda: None,
              now=time.time, run_cls=Run, direct_fn=direct_probe, hard_end: float = float("inf"),
              **run_kwargs) -> None:
    """Fills `report`: {"direct": [...], "detail": {...}, "journey": {...}, "reasons": [...], "passed": bool}."""
    t0 = now()
    report.update(direct=[], detail={}, journey={}, reasons=[], passed=False)
    name, task = next(iter(probe_tasks.items()))
    cell = f"probe_direct_{name}_id{PROBE_ID}"
    base.CELL_CAP_S = DIRECT_CAP_S
    progress.start_cell(cell, 1, 4)
    try:
        report["direct"] = direct_fn(core, task, out / "probe", progress, logger_for(cell), device,
                                     detail=report["detail"])
    except base.CellTimeout as exc:
        report["reasons"].append(f"{name}: direct probe timed out: {exc}")
    except Exception as exc:  # noqa: BLE001
        report["reasons"].append(f"{name}: direct probe failed: {exc!r} {traceback.format_exc()[-1500:]}")
    progress.deadline = None
    report["reasons"] += [f"{r['task']}: {r['interface']}: {r.get('error')}" for r in report["direct"] if not r["ok"]]
    save()
    progress.end_cell({"cell": cell, "status": "done"})
    if not report["reasons"]:  # do not spend quota on the journey probe once a stop rule is met
        j = report["journey"]
        j["status"] = "running"
        try:
            run = run_cls(PROBE_ID, core, probe_tasks, [name], out, progress, logger_for, device, j, save=save,
                          now=now, **run_kwargs)
            run.hard_end = hard_end
            run.learn(name, 2, 4)
            run.certify(name, 3, 4)
            run.audit_task(name, 4, 4)
            j["status"] = "done"
        except Exception as exc:  # noqa: BLE001
            j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
        report["reasons"] += m100.journey_defects(j) + check_defects(j)
        report["reasons"] += [f"{k}: audit {s.get('audit_status')}" for k, s in (j.get("stages") or {}).items()
                              if s.get("audit_status") != "done"]
        hits = an103.an100.leak_scan(j, out / "sessions", PROBE_ID)["hits"]
        if hits:
            report["reasons"].append(f"held-out requests found in core inputs: {hits[:5]}")
    report["passed"] = not report["reasons"]
    report["seconds"] = round(now() - t0, 1)
    save()


def session(core, tasks: dict, orders: dict, probe_tasks: dict, ids: list, out: Path, progress, logger_for, device: str,
            results: dict, save=lambda: None, now=time.time, run_cls=Run, direct_fn=direct_probe,
            check_weights=None, **run_kwargs) -> None:
    """The probe, then (only if it passed) zero-shot and every run, task by task. `results` is filled as it goes."""
    t0 = now()
    hard_end = t0 + HARD_END_S
    report: dict = {}
    results["probe"] = report
    results["weights_checks"] = []
    run_probe(core, probe_tasks, out, progress, logger_for, device, report, save=save, now=now, run_cls=run_cls,
              direct_fn=direct_fn, hard_end=hard_end, **run_kwargs)
    print(f"[{EP}] probe passed={report['passed']} {report.get('seconds')}s reasons={report['reasons']}", flush=True)
    if not report["passed"]:
        return
    n_cells = 1 + sum(3 * len(orders[i]) for i in ids)
    progress.start_cell("zero_shot", 1, n_cells)
    progress.deadline = None
    results["zero_shot"] = m100.zero_shot(core, tasks, update=lambda **kw: progress.update("zero-shot", **kw))
    save()
    progress.end_cell({"cell": "zero_shot", "status": "done"})
    index = 1
    finished: list = []
    for id_ in ids:
        j: dict = {"id": id_, "status": "running"}
        results["ids"].append(j)  # listed from the start, so every finished cell is saved (and mirrored) at once
        tj = now()
        try:
            run = run_cls(id_, core, tasks, orders[id_], out, progress, logger_for, device, j, save=save, now=now,
                          **run_kwargs)
            run.hard_end = hard_end
            for skill in orders[id_]:
                index += 3
                skip = ("ineligible" if not results["zero_shot"][skill]["eligible"]
                        else "not_run" if now() - t0 > NO_NEW_RUN_AFTER_S else None)
                if skip:
                    j.setdefault("skipped", {})[skill] = skip
                    print(f"[{EP}] id {id_} {skill}: {skip}", flush=True)
                    continue
                run.learn(skill, index - 2, n_cells)
                run.certify(skill, index - 1, n_cells)
                run.audit_task(skill, index, n_cells)
                finished.append(f"{id_}:{skill}")
                s = j["stages"][skill]
                c = s["certification"]
                check = s.get("check") or {}
                print(f"[{EP}] id {id_} {skill}: acq={s['acq']['status']} reason={s['acq'].get('reason')} "
                      f"gate={s['registered']} card={s['published_card'] is not None} "
                      f"adopted_none={bool(check.get('adopted_none'))} certified={c['certified']} cert={c['new']} "
                      f"audit={s['audit_status']} {s['acq']['seconds']}s", flush=True)
            j["status"] = "done"
        except Exception as exc:  # noqa: BLE001
            j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
        j["seconds"] = round(now() - tj, 1)
        if check_weights is not None and id_ != ids[-1]:  # the last run is covered by the check at the end
            progress.update("checking core weights", force=True, after_id=id_)
            check_weights()
            results["weights_checks"].append({"after_id": id_, "covers": list(finished)})
        save()
        print(f"[{EP}] id {id_}: status={j['status']} {j['seconds']}s kept={j.get('kept')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep103_journey")
    args = ap.parse_args()
    configure()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    tasks, orders, probe_tasks = load_tasks()
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    results: dict = {"ids": [], "started_at": time.time(), "skill_budget_s": ep99.SKILL_BUDGET_S,
                     "attempts": m100.ATTEMPTS, "user_check_budget": m100.USER_CHECK_BUDGET,
                     "tasks": {n: t.kind for n, t in tasks.items()}, "orders": {str(k): v for k, v in orders.items()},
                     "weights_verified_after": False, "hard_end_s": HARD_END_S,
                     "no_new_run_after_s": NO_NEW_RUN_AFTER_S}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        try:
            session(core, tasks, orders, probe_tasks, IDS, out, progress,
                    lambda n: base.ProgressLogger(n, out / "sessions", progress), device, results, save=save,
                    check_weights=core.assert_weights_unchanged)
        except Exception as exc:  # noqa: BLE001 -- what finished stays scorable: the weights are still checked below
            results["session_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            print(f"[{EP}] session error: {exc!r}", flush=True)
        progress.deadline = None
    results["weights_verified_after"] = True
    results["summary"] = an103.summarize(results)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
