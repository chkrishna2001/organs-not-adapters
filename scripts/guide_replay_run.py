"""The guide-and-core replay on one core (development, never evidence; plan and scoring fixed before the run in
docs/analysis/phase3-remediation-experiments/guide_and_core_dev.md, scoring code organism/eval/guide_replay.py).

    python scripts/guide_replay_run.py --core qwen2.5-7b --out runs/guide_replay

Each part runs twice on the same core: without the training guide (the old prompts, unchanged) and with it offered.
  decisions  the recorded loop turns, the recorded first label reviews, and the writing of should-refuse requests
  effects    two recorded failed tasks learned from the start by the experiment loop, up to the registration gate
"""
from __future__ import annotations

import argparse
import json
import random
import re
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
from organism.eval import guide_replay as gr  # noqa: E402
from organism.loop import core_decided as cd  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop import core_owned as co  # noqa: E402
from organism.loop import decide as dc  # noqa: E402
from organism.loop import experiment_loop as ex  # noqa: E402
from organism.loop import recipe_tool as rt  # noqa: E402
from organism.loop.guide import CONSULT_TOKENS, TrainingGuide, with_guide  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.label_review import LabelReview  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (TRAIN_CONFIG)
import lifecycle_ep95_journey_run as ep95  # noqa: E402  (label_audit)
import lifecycle_ep100_journey_run as m100  # noqa: E402  (blocks, train_fit, ATTEMPTS)

CASES = REPO / "scripts/guide_replay_cases.json"
EFFECTS = (("reel_left", "ep106", 260), ("bolt_pack", "dev_loop", 906))   # the task, its recorded run's data tag and id
SKILL_BUDGET_S = 12 * 60       # shown to the core
TRAIN_CAP_S = 6 * 60           # code stops a full training after this; shown to the core
CELL_CAP_S = 17 * 60
PROGRAM_LIMIT_S = 80 * 60      # no effect cell starts if it could pass this (the kernel's own limit is 90 min)
CONDITIONS = (("no_guide", False), ("guide", True))
REFUSAL_BATCHES = 4            # further writing calls after the first, as the data stage writes them


def consulted(core, guide, bases: list[str], kind: str) -> list[str]:
    """Each base with the sections the core asked for (the live lookup of organism/loop/guide.py, batched)."""
    if guide is None:
        return bases
    raws = core.generate_many([guide.prompt(b) for b in bases], temperature=0.0, max_new_tokens=CONSULT_TOKENS)
    return [b + guide.record(raw, None, kind, i) for i, (b, raw) in enumerate(zip(bases, raws))]


def reasoned(core, bases: list[str], rules: list[str], tokens: int) -> list[dict]:
    """The loop's reasoned decision (recipe_tool._decide), first reply only, batched."""
    thoughts = core.generate_many([f"{b}\n{dc.REASON_REQUEST}\n" for b in bases], temperature=0.0,
                                  max_new_tokens=dc.REASON_TOKENS)
    raws = core.generate_many([b + dc._THEN.format(reasoning=t) + r for b, t, r in zip(bases, thoughts, rules)],
                              temperature=0.0, max_new_tokens=tokens)
    return [{"reasoning": t, "raw": r} for t, r in zip(thoughts, raws)]


def loop_turns(core, guide, cases: list[dict]) -> list[dict]:
    states = [gr.parse_state(c["base"]) for c in cases]
    bases = consulted(core, guide, [c["base"] for c in cases], "loop_action")
    rules = []
    for c in cases:
        menu = c["base"].rsplit("The actions:\n", 1)[1].strip().splitlines()
        rules.append(prompts.LOOP_RULE.format(forms=", ".join(line.split(" = ")[0] for line in menu)))
    actions = reasoned(core, bases, rules, ex.COMMAND_TOKENS)
    wants = []                       # indices whose action is TRY: the recipes are asked for, as the loop does
    for i, (s, a) in enumerate(zip(states, actions)):
        command, _why = ex.parse_command(a["raw"], s["allowed"], s["inputs_left"], s["trainable"])
        if command == "TRY":
            wants.append(i)
    proposals: dict = {}
    if wants:
        asks = []
        for i in wants:
            left = re.search(r"Minutes left in the time budget[^:]*: (\d+)", states[i]["head"])
            high = max(ex.MIN_TRIAL_SECONDS, int(left.group(1)) * 60 if left else 600)
            asks.append(states[i]["head"] + prompts.LOOP_PROPOSE_QUESTION.format(
                most=ex.MAX_TRIALS_PER_TURN, low=ex.MIN_TRIAL_SECONDS, high=high))
        asks = consulted(core, guide, asks, "loop_propose")
        got = reasoned(core, asks, [prompts.LOOP_PROPOSE_RULE.format(most=ex.MAX_TRIALS_PER_TURN)] * len(asks),
                       rt.RECIPE_TOKENS * ex.MAX_TRIALS_PER_TURN)
        proposals = dict(zip(wants, got))
    out = []
    for i, (c, s, a) in enumerate(zip(cases, states, actions)):
        p = proposals.get(i)
        out.append({"id": c["id"], "action": a["raw"], "action_reasoning": a["reasoning"],
                    "proposal": p and p["raw"], "proposal_reasoning": p and p["reasoning"],
                    **gr.score_turn(s, a["raw"], p and p["raw"])})
    return out


def label_reviews(core, guide, cases: list[dict]) -> list[dict]:
    decisions = [{"template": c["template"], "fields": c["fields"], "menu": [tuple(x) for x in c["menu"]],
                  "shift": c["shift"]} for c in cases]
    got = dc.ask_many(core, decisions, True, guide, None, "label_review")
    return [{"task": c["task"], "truth": c["truth"], "choice": a["choice"], "right": gr.label_right(c["truth"], a["choice"]),
             "raw": a["raw"], "reasoning": a["reasoning"]} for c, a in zip(cases, got)]


def refusals(core, guide, cases: list[dict]) -> list[dict]:
    out = []
    for c in cases:
        queries = [q for q, _a in c["seeds"]]
        prompt = prompts.CHECK_REFUSALS_PROMPT_TEMPLATE.format(queries="\n".join(queries), n=co.N_REFUSALS)
        raw = core.generate(with_guide(guide, core, prompt, None, "write_refusals"), temperature=0.0,
                            max_new_tokens=co.REFUSAL_TOKENS)
        raws, written = [raw], co.parse_negatives(raw, set(queries), n=co.N_REFUSALS)
        guided = None
        for _ in range(REFUSAL_BATCHES):
            more = prompts.CHECK_MORE_REFUSALS_PROMPT_TEMPLATE.format(
                queries="\n".join(queries), written="\n".join(written), n=co.N_REFUSALS)
            if guided is None:        # one lookup for the whole further writing, as data_tool.write_refusals
                guided = with_guide(guide, core, more, None, "write_refusals")[:-len(more)]
            raw = core.generate(guided + more, temperature=co.REVISE_TEMPERATURE, max_new_tokens=co.REFUSAL_TOKENS)
            raws.append(raw)
            written += co.parse_negatives(raw, set(queries) | set(written), n=co.N_REFUSALS)
        out.append({"task": c["task"], "requests": written, "raws": raws, **gr.score_refusals(c["task"], written)})
    return out


def effect_task(name: str, source: str):
    if source == "ep106":
        from organism.eval import ep106_tasks as t
    else:
        from organism.eval import dev_trial_tasks as t
    return t.TASKS[name]


def effect_cell(core, name: str, source: str, run_id: int, guide, out: Path, logger, device: str, cell: dict,
                acquire=cd.run_core_decided_acquisition, budget_s: int = SKILL_BUDGET_S, **acquire_kw) -> None:
    """One recorded task, learned from the start by the experiment loop up to the registration gate."""
    m100.EP = "ep106" if source == "ep106" else "devloop"
    d = m100.blocks(run_id, effect_task(name, source))
    records, review_report, rounds, decisions = [], {}, [], []
    decider = dc.Decider(reasoned=True, full_evidence=True, records=decisions, attempts=m100.ATTEMPTS, guide=guide,
                         shift_fn=lambda kind, n: dc.hashed_shift(f"replay:{name}:{kind}:{n}"))
    supply = InputSupply(d["inputs"])
    core.amplify_input_supply, core.amplify_value_fill, core.amplify_diversity = supply, None, None
    review = LabelReview(d["seeds"], supply, lambda qs: [d["truth"][q] for q in qs], decider, review_report,
                         f"replay:{name}")
    loop = ex.ExperimentLoop(device, records, attempts=m100.ATTEMPTS, guide=guide)
    gate_fn = cd.make_user_validation_gate(d["user_val"], d["gate_eval"], rounds)
    cell.update(rounds=rounds, recipes=records, label_review=review_report, budget_s=budget_s)
    start = time.time()
    try:
        res = acquire(core, None, d["seeds"], name, supply, gate_fn, len(d["user_val"]), ep86.TRAIN_CONFIG,
                      checkpoints_root=out / "organs" / f"{name}_{'guide' if guide else 'no_guide'}",
                      deadline=start + budget_s, device=device, logger=logger, review=review, recipe_fn=loop,
                      attempts=m100.ATTEMPTS, vary_seed=True, train_fit_fn=m100.train_fit,
                      register_fn=lambda *a, **k: None, **acquire_kw)
        cell.update(registered=bool(res.registered), reason=res.reason, mode=res.amplify_mode)
    finally:
        core.amplify_input_supply = None
        cell.update(seconds=round(time.time() - start), label_audit=ep95.label_audit(supply.calls, d["truth"]),
                    trials=len(loop.trials), actions=[a for r in records for a in r["actions"]],
                    readings=[x for r in records for x in r["readings"]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True)
    ap.add_argument("--out", default="runs/guide_replay")
    args = ap.parse_args()
    started = time.time()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    results: dict = {"core_key": args.core, "started_at": started, "weights_verified_after": False, "decisions": {},
                     "effects": {}, "errors": []}
    path = out / "results.json"
    progress = base.Progress(out)
    stop = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop), daemon=True).start()
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    cl.MAX_TRAIN_WALL_CLOCK_S = TRAIN_CAP_S

    def save() -> None:
        path.write_text(json.dumps(results, default=str), encoding="utf-8")

    def failed(where: str, exc: Exception) -> None:
        results["errors"].append({"where": where, "error": repr(exc), "traceback": traceback.format_exc()[-3000:]})
        print(f"[replay] error in {where}: {exc!r}", flush=True)
        save()

    progress.update("loading + verifying core", force=True)
    with verified_core(args.core, log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "weight_hash": core.weight_hash,
                           "load_seconds": round(time.time() - started)}
        save()
        for label, with_it in CONDITIONS:
            block = results["decisions"].setdefault(label, {})
            for part, fn, items in (("loop", loop_turns, cases["loop"]), ("labels", label_reviews, cases["labels"]),
                                    ("refusals", refusals, cases["refusals"])):
                guide = TrainingGuide() if with_it else None
                try:
                    progress.update(f"decisions: {part} ({label})", force=True)
                    block[part] = fn(core, guide, items)
                    block[f"{part}_consults"] = guide.consults if guide else []
                    save()
                    print(f"[replay] decisions {part} ({label}) done at {time.time() - started:.0f} s", flush=True)
                except Exception as exc:  # noqa: BLE001 -- what finished stays scorable
                    failed(f"{part} ({label})", exc)
        cells = [(t, s, i, label, with_it) for t, s, i in EFFECTS for label, with_it in CONDITIONS]
        for n, (task, source, run_id, label, with_it) in enumerate(cells, start=1):
            name = f"{task}_{label}"
            cell = results["effects"].setdefault(name, {"task": task, "condition": label})
            if time.time() - started > PROGRAM_LIMIT_S - CELL_CAP_S:
                cell["status"] = "not started: out of time"
                save()
                continue
            guide = TrainingGuide() if with_it else None
            base.CELL_CAP_S = CELL_CAP_S
            progress.start_cell(name, n, len(cells))
            try:
                effect_cell(core, task, source, run_id, guide, out, base.ProgressLogger(name, out / "sessions", progress),
                            device, cell)
                cell["status"] = "done"
            except base.CellTimeout as exc:
                cell["status"] = f"cut by the cell cap: {exc}"
            except Exception as exc:  # noqa: BLE001
                cell["status"] = "error"
                failed(name, exc)
            cell["consults"] = guide.consults if guide else []
            progress.deadline = None
            progress.end_cell({"cell": name, "status": cell["status"]})
            print(f"[replay] effect {name}: {cell.get('status')} registered {cell.get('registered')} "
                  f"rounds {[r.get('user_val_accuracy') for r in cell.get('rounds') or []]} "
                  f"actions {cell.get('actions')}", flush=True)
            save()
    results["weights_verified_after"] = True
    results["finished_at"] = time.time()
    save()
    progress.update("done; core weights verified after the run", force=True)
    stop.set()


if __name__ == "__main__":
    main()
