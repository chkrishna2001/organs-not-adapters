"""Episode 108: ten company-process tasks, the current loop with a hosted core (pre-registered in
ep108_company_tasks_prereg_DRAFT.md). One process; organs train on the kernel's GPU; the core is Qwen3 235B reached
on OpenRouter, under a spending cap enforced in code (2026-12-13).

Ep107's run (experiment loop, training guide, label review, card, check and serving stages, certification, audit),
unchanged apart from the core and:
  * each task has its share of the remaining money and a limit on model calls, shown to the core; a task that reaches
    either is INVALID and the next one starts;
  * the user's five examples of a task with fixed lists show every value of every list;
  * each task's published card and its organ weights are copied to <out>/kept for the HF mirror.

    python scripts/lifecycle_ep108_run.py --out runs/lifecycle_ep108
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

from organism.core.budgeted_hosted_core import BudgetedHostedCore, BudgetExhausted, Ledger  # noqa: E402
from organism.core.core_config import load_core_config  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval import company_tasks as ct  # noqa: E402
from organism.loop import experiment_loop as ex  # noqa: E402
from organism.loop.guide import TrainingGuide  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep106_run as k106  # noqa: E402
import lifecycle_ep107_run as k107  # noqa: E402

EP = "ep108"
LEARN_ID = 280
PROBE_ID = 797                     # unused (no probe)
CORE_KEY = "openrouter-qwen3-235b"
CAP_USD = 3.50                     # the user's cap for this run, test calls included
SPENT_BEFORE_USD = 0.05            # test calls before the launch, rounded up (measured: under $0.01)
ZERO_SHOT_USD, ZERO_SHOT_CALLS = 0.20, 1200
LEARN_CALLS = 5000                 # model calls one task may use while it is learned ...
SERVE_CALLS = 4000                 # ... and for its certification and audit
LEARN_SHARE = 0.8                  # of a task's money, what learning may use; the rest is kept for serving


def configure() -> None:
    k107.EP, k107.LEARN_ID, k107.PROBE_ID = EP, LEARN_ID, PROBE_ID
    k107.configure()


class Run(k107.Run):
    """Ep107's run; the user's examples cover the fixed lists, and the core is told how many calls it has left."""

    ledger: Ledger | None = None

    def block(self, skill: str) -> dict:
        if skill not in self.data:
            d = super().block(skill)
            pool = [(e.query, e.answer) for e in d["seeds"]] + [(q, d["truth"][q]) for q in d["inputs"]]
            chosen = set(ct.covering_seeds(skill, pool, len(d["seeds"])))
            rest = [p for i, p in enumerate(pool) if i not in chosen]
            d["seeds"] = [Example(*pool[i]) for i in sorted(chosen)]
            d["inputs"], d["truth"] = [q for q, _a in rest], dict(rest)
        return self.data[skill]

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = super().acquire_extras(skill, d, stage, supply)
        inner, ledger = extras.get("notes_fn"), self.ledger

        def notes() -> list:
            lines = list(inner()) if inner else []
            left = ledger.calls_left() if ledger else None
            if left is not None:
                lines.append(f"model calls left for learning this skill: {left} of {LEARN_CALLS} (every input you have "
                             "labelled costs 2 calls, more with stricter agreement; a skill that uses them all ends "
                             "without an organ)")
            return lines

        return {**extras, "notes_fn": notes}


def save_organ(run, skill: str, out: Path) -> dict | None:
    """The task's published card and its organ weights, for the HF mirror."""
    card = run.registry.get(skill)
    stage = run.j["stages"].get(skill) or {}
    doc = card.to_dict() if card is not None else stage.get("published_card")
    if not doc:
        return None
    dst = out / "kept" / skill
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "card.json").write_text(json.dumps({**doc, "certified": skill in run.kept}), encoding="utf-8")
    checkpoint = Path(doc.get("checkpoint") or "")
    if checkpoint.is_file():
        shutil.copy2(checkpoint, dst / f"organ{checkpoint.suffix}")
    return {"certified": skill in run.kept, "weights": checkpoint.is_file()}


def learn_task(run: Run, skill: str, index: int, n_cells: int, ledger: Ledger, tasks_left: int) -> None:
    """Learn, certify and audit one task inside its money and call limits. Never raises BudgetExhausted."""
    share = ledger.left / tasks_left
    record = {"share_usd": round(share, 4), "stopped": []}
    ledger.open(f"{skill}:learn", share * LEARN_SHARE, LEARN_CALLS)
    learned = False
    try:
        run.learn(skill, index - 2, n_cells)
        learned = True
    except BudgetExhausted as exc:
        record["stopped"].append(f"learning: {exc.why}")
        stage = run.j["stages"][skill]
        stage["registered"] = False
        stage["acq"] = {"status": "budget", "reason": exc.why, "seconds": None}
        stage.setdefault("published_card", None)
        run.registry.remove(skill)
        run.core.amplify_input_supply = None
        run.progress.deadline = None
    ledger.close()
    stage = run.j["stages"][skill]
    stage["budget"] = record
    ledger.open(f"{skill}:serve", max(share - (ledger.phases[-1]["spent"] if ledger.phases else 0.0),
                                      share * (1 - LEARN_SHARE)), SERVE_CALLS)
    try:
        run.certify(skill, index - 1, n_cells)
    except BudgetExhausted as exc:
        record["stopped"].append(f"certification: {exc.why}")
        run.registry.remove(skill)
        stage["certify_status"] = "budget"
        stage["certification"] = {"certified": False, "reason": f"budget: {exc.why}", "new": None, "earlier": {}}
        run.progress.deadline = None
    try:
        run.audit_task(skill, index, n_cells)
    except BudgetExhausted as exc:
        record["stopped"].append(f"audit: {exc.why}")
        stage["audit_status"] = f"budget: {exc.why}"
        run.progress.deadline = None
    ledger.close()
    stage["budget"]["learned"] = learned
    stage["saved"] = save_organ(run, skill, run.out)


def session(core, ledger: Ledger, out: Path, progress, logger_for, device: str, results: dict, save, now=time.time,
            tasks=None, order=None, hard_end_s=k106.HARD_END_S, check_core=None, **run_kwargs) -> None:
    """`tasks`, `order` and `hard_end_s` are for offline gates only."""
    if tasks is None:
        tasks, order = ct.TASKS, ct.ORDERS[LEARN_ID]
    t0 = now()
    results.update(weights_checks=[], learning_order=list(order), learning_kinds={n: tasks[n].kind for n in order})
    n_cells = 1 + 3 * len(order)
    progress.start_cell("zero_shot", 1, n_cells)
    progress.deadline = None
    ledger.open("zero_shot", ZERO_SHOT_USD, ZERO_SHOT_CALLS)
    results["zero_shot"] = m100.zero_shot(core, tasks, update=lambda **kw: progress.update("zero-shot", **kw))
    ledger.close()
    save()
    progress.end_cell({"cell": "zero_shot", "status": "done"})
    j: dict = {"id": LEARN_ID, "status": "running"}
    results["ids"].append(j)
    Run.ledger = ledger
    tj = now()
    run = Run(LEARN_ID, core, tasks, order, out, progress, logger_for, device, j, save=save, now=now, **run_kwargs)
    run.hard_end = t0 + hard_end_s
    index = 1
    for n, skill in enumerate(order):
        index += 3
        skip = ("ineligible" if not results["zero_shot"][skill]["eligible"]
                else "not_run" if now() - t0 > k106.NO_NEW_TASK_AFTER_S
                else "budget" if ledger.left < 0.02 else None)
        if skip:
            j.setdefault("skipped", {})[skill] = skip
            print(f"[{EP}] learning {skill}: {skip}", flush=True)
            continue
        try:
            learn_task(run, skill, index, n_cells, ledger, len(order) - n)
            if check_core is not None:
                check_core()
                results["weights_checks"].append({"after": skill, "covers": [f"{LEARN_ID}:{skill}", skill]})
        except Exception as exc:  # noqa: BLE001 -- one task's failure must not end the others
            stage = j["stages"].setdefault(skill, {})
            stage["run_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            ledger.close()
            progress.deadline = None
        s = j["stages"].get(skill) or {}
        c = s.get("certification") or {}
        print(f"[{EP}] learning {skill}: acq={(s.get('acq') or {}).get('status')} "
              f"reason={(s.get('acq') or {}).get('reason')} gate={s.get('registered')} certified={c.get('certified')} "
              f"cert={c.get('new')} audit={s.get('audit_status')} budget={s.get('budget')} "
              f"spent=${ledger.total:.3f} of ${ledger.cap:.2f}", flush=True)
        results["ledger"] = ledger.snapshot()
        results["core_stats"] = core.stats_summary() if hasattr(core, "stats_summary") else None
        save()
    j["status"] = "done"
    j["seconds"] = round(now() - tj, 1)
    save()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep108")
    args = ap.parse_args()
    configure()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results: dict = {"mode": "measured", "ids": [], "started_at": time.time(), "weights_verified_after": False,
                     "core_key": CORE_KEY, "skill_budget_s": k106.SKILL_BUDGET_S, "learn_cap_s": k106.LEARN_CAP_S,
                     "train_cap_s": k106.TRAIN_CAP_S, "attempts": m100.ATTEMPTS,
                     "max_loop_actions": ex.MAX_LOOP_ACTIONS, "hard_end_s": k106.HARD_END_S,
                     "no_new_task_after_s": k106.NO_NEW_TASK_AFTER_S, "cap_usd": CAP_USD,
                     "spent_before_usd": SPENT_BEFORE_USD, "learn_calls": LEARN_CALLS, "serve_calls": SERVE_CALLS,
                     "guide_sections": {n: title for n, (title, _b) in TrainingGuide().sections.items()},
                     "device": device, "gpus": torch.cuda.device_count()}
    assert device == "cuda", "organs must train on the GPU"
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("connecting to the hosted core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results, default=str))

    cfg = load_core_config(CORE_KEY)
    ledger = Ledger(CAP_USD, SPENT_BEFORE_USD, out / "ledger.json")
    core = BudgetedHostedCore(cfg, ledger, parallel_batches=cfg.parallel_batches)
    run_log.log("core_verified_before", core_key=cfg.key, model_name=cfg.model_name, backend=cfg.backend,
                parallel_batches=cfg.parallel_batches, pin=core.pin, sampling=core.sampling_settings(),
                state_dict_sha256_at_load=core.weight_hash)
    base.install_hooks(core, progress)
    results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                       "parallel_batches": core.parallel_batches}
    ledger.open("probe", 0.01, 4)
    results["probe_start"] = core.probe()
    ledger.close()
    try:
        session(core, ledger, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device,
                results, save, check_core=core.check_pinned)
    except BudgetExhausted as exc:
        results["session_error"] = {"error": f"budget: {exc.why}"}
        print(f"[{EP}] stopped: {exc.why}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- what finished stays scorable
        results["session_error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
        print(f"[{EP}] session error: {exc!r}", flush=True)
    progress.deadline = None
    ledger.close()
    results["ledger"] = ledger.snapshot()
    results["core_stats"] = core.stats_summary()
    core.check_pinned()
    results["weights_verified_after"] = True
    try:
        import lifecycle_ep108_analyze as an108

        results["summary"] = an108.summarize(results)
        print(f"[{EP}] verdicts: {json.dumps(results['summary']['verdicts'], default=str)}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- the analysis is run again on the pulled evidence
        results["summary_error"] = repr(exc)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
