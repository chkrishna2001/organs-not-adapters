"""Episode 104: the core's own test data (pre-registered in ep104_own_test_data_prereg_DRAFT.md). One process, one
hash-verified Qwen2.5-7B-Instruct on vLLM. Two modes, two kernels, two pre-registrations:

  --mode shakedown  a short run on throwaway tasks that the measured run never uses. It finds mechanical defects in the new
                    core-facing tools; it is not evidence for any verdict. Direct calls of every interface on a real trained
                    organ with the real router, then the whole lifecycle on a possible and an impossible throwaway task.
  --mode measured   zero-shot on the measured tasks, then runs 240 and 241: per task learn, certify and audit.

    python scripts/lifecycle_ep104_journey_run.py --mode measured --out runs/lifecycle_ep104_journey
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

from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import core_decided as cd  # noqa: E402
from organism.loop.core_owned import CardTool, N_OWN_TESTS, REFUSAL_CHECK_TEMPLATES, build_check_set, build_refusals  # noqa: E402
from organism.loop.core_owned import make_core_owned_register  # noqa: E402
from organism.loop.check_evidence import score_text  # noqa: E402
from organism.loop.data_tool import DataPathTool  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.orchestrator import route_query  # noqa: E402
from organism.loop.path_tool import NO_FLOOR  # noqa: E402
from organism.loop.session_log import SessionLogger, maybe_log  # noqa: E402
from organism.organs.doubt_organ import DoubtOrgan, no_calibration  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep86_e2e_run as ep86  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep102_journey_run as m102  # noqa: E402
import lifecycle_ep103_journey_run as m103  # noqa: E402
import lifecycle_ep104_analyze as an104  # noqa: E402

EP = "ep104"
IDS = [240, 241]          # fresh: unused by earlier episodes
PROBE_ID = 699            # shakedown only
# measured session: the kernel must end inside the free quota with the shakedown before it
MEASURED_HARD_END_S = 10_400            # from the start of the session: no cell runs past this
MEASURED_NO_NEW_RUN_AFTER_S = 8_900
# shakedown: a hard cap in advance
SHAKEDOWN_HARD_END_S = 40 * 60
SHAKEDOWN_NO_NEW_TASK_AFTER_S = 22 * 60
DIRECT_CAP_S = 15 * 60
PROBE_ORGAN_VAL_POOL = 200   # labelled requests the probe organ never trained on (the check set starts with 40)


def configure(module=m100, no_new_after: float = MEASURED_NO_NEW_RUN_AFTER_S) -> None:
    module.EP, module.PROBE_ID, module.NO_NEW_RUN_AFTER_S = EP, PROBE_ID, no_new_after
    m103.EP, m103.PROBE_ID = EP, PROBE_ID


def load_tasks() -> tuple[dict, dict, dict]:
    from organism.eval import ep104_tasks as t

    return t.TASKS, t.ORDERS, t.SHAKEDOWN_TASKS


class Run(m103.Run):
    """Ep103's run, with the core's own test data tool: the user answers the inputs the core asks about, and the inputs
    never offered for labelling are its spare inputs."""

    check_tool_cls = DataPathTool

    def __init__(self, *args, **kw):
        kw["register_factory"] = self._factory(kw.get("answer_fn", m102.answer_doubt))
        super().__init__(*args, **kw)

    def _factory(self, answer_fn):
        run = self

        def factory(test_inputs_fn, work_dir, *a, **kw):
            skill = Path(work_dir).name
            truth = run.block(skill)["truth"]
            asked = run.j["stages"].setdefault(skill, {}).setdefault("user_test_requests", [])

            def ask_user(queries: list) -> list:
                asked.extend(queries)
                return [truth[q] for q in queries]

            def spare() -> list:
                used = set(test_inputs_fn())
                return [q for q in ep99.unlabeled_inputs(run.core.amplify_input_supply, 10 ** 6) if q not in used]

            kw.pop("answer_fn", None)
            return make_core_owned_register(
                test_inputs_fn, work_dir, *a, check_tool_cls=run.check_tool_cls, score_text=score_text, organ_cls=DoubtOrgan,
                calibrate_fn=no_calibration, answer_fn=answer_fn, ask_user_fn=ask_user, spare_inputs_fn=spare, **kw)

        return factory


# ------------------------------------------------------------------ the shakedown's direct calls
def train_probe_organ(task, d: dict, out: Path, device: str, **kw):
    return m103.train_probe_organ(task, d, out, device, **kw)


def direct_probe(core, task, out: Path, progress, logger, device: str, route_fn=route_query,
                 answer_fn=m102.answer_doubt, registry_cls=Registry, organ_cls=DoubtOrgan, train_fn=m103.train,
                 gate_fn_factory=cd.make_user_validation_gate, base_gate=None, gate_answer_fn=None,
                 organ_kw: dict | None = None, detail: dict | None = None) -> list[dict]:
    """Each new core-facing skill, called with the real core on a real trained organ and the real router."""
    d = m100.blocks(PROBE_ID, task)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    detail = {} if detail is None else detail
    state: dict = {}
    pairs = m103.PROBE_ORGAN_PAIRS

    def probe(name: str, fn) -> bool:
        progress.update("probing interface", task=task.name, interface=name, done=len(results))
        rec = {"task": task.name, "interface": name, "ok": True}
        t0 = time.time()
        try:
            rec["value"] = str(fn())[:800]
        except base.CellTimeout:
            raise
        except Exception as exc:  # noqa: BLE001  (NoDecision included)
            rec.update(ok=False, error=repr(exc)[:500], traceback=traceback.format_exc()[-1500:])
        rec["seconds"] = round(time.time() - t0, 1)
        results.append(rec)
        return rec["ok"]

    def organ():
        tr = m103.train_probe_organ(task, d, out, device, train_fn=train_fn, **(organ_kw or {}))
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

        def draft(fields: dict):
            from organism.registry.registry import CapabilityCard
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
        val_all = [(q, d["truth"][q]) for q in d["inputs"][pairs:pairs + PROBE_ORGAN_VAL_POOL]]
        spare = d["inputs"][pairs + PROBE_ORGAN_VAL_POOL:-N_OWN_TESTS]
        val = val_all[:40]
        cs = build_check_set(state["organ"], val, f"{task.name}:decoys")
        cs["refuse"] = build_refusals(core, state["organ"], d["seeds"], logger=logger)["cases"]
        report: dict = {}
        tool = DataPathTool(core, task.name, d["seeds"], card.to_dict(), cs, 0, report, logger=logger, decider=decider,
                            templates=REFUSAL_CHECK_TEMPLATES)
        tool.bind_organ(state["organ"], d["seeds"])
        run = cd.SkillRun(d["seeds"], InputSupply(d["inputs"][:100]), len(d["user_val"]),
                          time.time() + ep99.SKILL_BUDGET_S, time.time, attempts=m100.ATTEMPTS, vary_seed=True)
        run.history.append({"round": 1, "organ_params": m103.PROBE_ORGAN_PARAMS, "pool_size": pairs,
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
        from organism.loop.core_decided import Retrainer
        train_examples = [Example(q, d["truth"][q]) for q in d["inputs"][:pairs]] + list(d["seeds"])
        val_examples = [Example(q, a) for q, a in val_all]
        retrainer = Retrainer(core, run, m103.PROBE_ORGAN_PARAMS, train_examples, val_examples, d["seeds"],
                              ep86.TRAIN_CONFIG, out / "probe_retrain", gate_fn, train_fn, device, logger,
                              cd.MAX_ROUNDS, True)
        tool.bind_training(retrainer, val_all, checkpoint, lambda p: organ_cls(p, device=device), d["inputs"][:20])
        tool.bind_data(val_all, lambda qs: [d["truth"][q] for q in qs], spare)
        tool.bind_served(card, [], route_fn, functools.partial(answer_fn, device=device), registry_cls, out / "served")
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
        got = m103.served_path_match(core, tool, specs, registry_cls(cards_dir=out / "match"), route_fn, answer_fn,
                                     device)
        detail["served_path_match"] = got
        if len(got["mismatches"]) * 100 > got["requests"] * m103.MISMATCH_PERCENT:
            raise AssertionError(f"tool and served path differ on {len(got['mismatches'])} of {got['requests']}: "
                                 f"{got['mismatches'][:3]}")
        return f"{got['requests']} requests, {len(got['mismatches'])} differ, {got['answered']} answered"

    def data():
        tool = state["tool"]
        tool.data_started = True
        tool.data_stage("(interface probe)")
        state["data_state"] = tool.report["data_state"][-1]
        got = m103.served_path_match(core, tool, [tool.spec({"organ": 1, "check": 1, "floor": NO_FLOOR})],
                                     registry_cls(cards_dir=out / "match2"), route_fn, answer_fn, device)
        detail["served_path_match_after_data"] = got
        if len(got["mismatches"]) * 100 > got["requests"] * m103.MISMATCH_PERCENT:
            raise AssertionError(f"after the data stage the tool and the served path differ on "
                                 f"{len(got['mismatches'])} of {got['requests']}: {got['mismatches'][:3]}")
        return (f"actions {[a['action'] for a in tool.report['data_actions']]}; failed {tool.report['data_failed']}; "
                f"state {state['data_state']}; {got['requests']} requests, {len(got['mismatches'])} differ")

    def row():
        tool = state["tool"]
        before = len(tool.report["failed_actions"])
        tool.pick_row(1, 1, 6)
        if len(tool.report["failed_actions"]) > before:
            raise cd.NoDecision("setting_row", "no row number could be read")
        v = tool.report["table_views"][-1]
        return f"row {v['row']} of {v['rows']}, coarse {v.get('coarse')}"

    def program():
        tool = state["tool"]
        while len(tool.programs) < m103.PROGRAM_TRIES:
            tool.write_program()
            if not tool.programs[-1]["runs"][-1]["error"]:
                break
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
        return (f"actions {[d_['action'] for d_ in tool.report['decisions']]}; looks {len(tool.looks)}; {got}; "
                f"data {tool.report['data_state'][-1]}")

    if probe("probe_organ_training", organ) and probe("card_and_served_figures", card_and_tool):
        probe("served_path_match", match)
        probe("data_stage", data)
        probe("setting_row", row)
        probe("selection_function", program)
        probe("decline_training", declines)
        probe("check_stage", stage)
    maybe_log(logger, "probe_detail", rows=[[r["interface"], r["ok"]] for r in results])
    return results


# ------------------------------------------------------------------ the shakedown session
def run_shakedown(core, tasks: dict, order: list, out: Path, progress, logger_for, device: str, report: dict,
                  save=lambda: None, now=time.time, run_cls=Run, direct_fn=direct_probe, **run_kwargs) -> None:
    """Fills `report`: {"direct": [...], "detail": {...}, "journey": {...}, "reasons": [...], "passed": bool}."""
    t0 = now()
    hard_end = t0 + SHAKEDOWN_HARD_END_S
    report.update(direct=[], detail={}, journey={}, reasons=[], passed=False)
    first = tasks[order[0]]
    cell = f"shakedown_direct_{first.name}_id{PROBE_ID}"
    base.CELL_CAP_S = DIRECT_CAP_S
    progress.start_cell(cell, 1, 1 + 3 * len(order))
    try:
        report["direct"] = direct_fn(core, first, out / "probe", progress, logger_for(cell), device,
                                     detail=report["detail"])
    except base.CellTimeout as exc:
        report["reasons"].append(f"direct probe timed out: {exc}")
    except Exception as exc:  # noqa: BLE001
        report["reasons"].append(f"direct probe failed: {exc!r} {traceback.format_exc()[-1500:]}")
    progress.deadline = None
    report["reasons"] += [f"{r['task']}: {r['interface']}: {r.get('error')}" for r in report["direct"] if not r["ok"]]
    save()
    progress.end_cell({"cell": cell, "status": "done"})
    j = report["journey"]
    j["status"] = "running"
    try:
        run = run_cls(PROBE_ID, core, tasks, order, out, progress, logger_for, device, j, save=save, now=now,
                      **run_kwargs)
        run.hard_end = hard_end
        index = 1
        for skill in order:
            if skill != order[0] and now() - t0 > SHAKEDOWN_NO_NEW_TASK_AFTER_S:
                j.setdefault("skipped", {})[skill] = "time"
                continue
            run.learn(skill, index + 1, 1 + 3 * len(order))
            run.certify(skill, index + 2, 1 + 3 * len(order))
            run.audit_task(skill, index + 3, 1 + 3 * len(order))
            index += 3
        j["status"] = "done"
    except Exception as exc:  # noqa: BLE001
        j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
    report["reasons"] += m100.journey_defects(j) + m103.check_defects(j)
    report["reasons"] += [f"{k}: audit {s.get('audit_status')}" for k, s in (j.get("stages") or {}).items()
                          if s.get("audit_status") != "done"]
    hits = m103.an103.an100.leak_scan(j, out / "sessions", PROBE_ID)["hits"]
    if hits:
        report["reasons"].append(f"held-out requests found in core inputs: {hits[:5]}")
    report["passed"] = not report["reasons"]
    report["seconds"] = round(now() - t0, 1)
    save()


# ------------------------------------------------------------------ the measured session
def session(core, tasks: dict, orders: dict, ids: list, out: Path, progress, logger_for, device: str, results: dict,
            save=lambda: None, now=time.time, run_cls=Run, check_weights=None, **run_kwargs) -> None:
    """Zero-shot and every run, task by task. `results` is filled as it goes."""
    t0 = now()
    hard_end = t0 + MEASURED_HARD_END_S
    results["weights_checks"] = []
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
        results["ids"].append(j)
        tj = now()
        try:
            run = run_cls(id_, core, tasks, orders[id_], out, progress, logger_for, device, j, save=save, now=now,
                          **run_kwargs)
            run.hard_end = hard_end
            for skill in orders[id_]:
                index += 3
                skip = ("ineligible" if not results["zero_shot"][skill]["eligible"]
                        else "not_run" if now() - t0 > MEASURED_NO_NEW_RUN_AFTER_S else None)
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
                      f"audit={s['audit_status']} data={(check.get('data_state') or [{}])[-1]} {s['acq']['seconds']}s",
                      flush=True)
            j["status"] = "done"
        except Exception as exc:  # noqa: BLE001
            j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
        j["seconds"] = round(now() - tj, 1)
        if check_weights is not None and id_ != ids[-1]:
            progress.update("checking core weights", force=True, after_id=id_)
            check_weights()
            results["weights_checks"].append({"after_id": id_, "covers": list(finished)})
        save()
        print(f"[{EP}] id {id_}: status={j['status']} {j['seconds']}s kept={j.get('kept')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("shakedown", "measured"), required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    shake = args.mode == "shakedown"
    configure(no_new_after=SHAKEDOWN_NO_NEW_TASK_AFTER_S if shake else MEASURED_NO_NEW_RUN_AFTER_S)
    out = Path(args.out or ("runs/lifecycle_ep104_shakedown" if shake else "runs/lifecycle_ep104_journey"))
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    tasks, orders, shake_tasks = load_tasks()
    from organism.eval import ep104_tasks as t104

    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    results: dict = {"mode": args.mode, "ids": [], "started_at": time.time(), "skill_budget_s": ep99.SKILL_BUDGET_S,
                     "attempts": m100.ATTEMPTS, "user_check_budget": m100.USER_CHECK_BUDGET,
                     "tasks": {n: t.kind for n, t in (shake_tasks if shake else tasks).items()},
                     "orders": ({str(PROBE_ID): t104.SHAKEDOWN_ORDER} if shake else {str(k): v for k, v in orders.items()}),
                     "weights_verified_after": False,
                     "hard_end_s": SHAKEDOWN_HARD_END_S if shake else MEASURED_HARD_END_S,
                     "no_new_run_after_s": SHAKEDOWN_NO_NEW_TASK_AFTER_S if shake else MEASURED_NO_NEW_RUN_AFTER_S}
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
            logger_for = lambda n: base.ProgressLogger(n, out / "sessions", progress)  # noqa: E731
            if shake:
                results["probe"] = {}
                run_shakedown(core, shake_tasks, t104.SHAKEDOWN_ORDER, out, progress, logger_for, device,
                              results["probe"], save=save)
                print(f"[{EP}] shakedown passed={results['probe']['passed']} {results['probe'].get('seconds')}s "
                      f"reasons={results['probe']['reasons']}", flush=True)
            else:
                session(core, tasks, orders, IDS, out, progress, logger_for, device, results, save=save,
                        check_weights=core.assert_weights_unchanged)
        except Exception as exc:  # noqa: BLE001 -- what finished stays scorable: the weights are still checked below
            results["session_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            print(f"[{EP}] session error: {exc!r}", flush=True)
        progress.deadline = None
    results["weights_verified_after"] = True
    results["summary"] = an104.summarize(results)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
