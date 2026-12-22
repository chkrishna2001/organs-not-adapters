"""Fifth development test "organ declines" (2026-12-05), not evidence and no episode: does an organ also trained on
incomplete requests, each labelled with what is missing, decline them with no floor and no check while still answering
complete requests?

Organ A first: the throwaway task learned by the Ep104 lifecycle up to the gate (the core chooses data, size, training
settings, supervision and remediation, and writes the card); the check and serving stages are left out. Then the core
makes its incomplete requests with the part-naming tool (organism/loop/incomplete_tool.py), shown organ A's replies to the
previewed deletions before it chooses them. Organ B: A's training and validation data plus as many of the kept incomplete
requests as the core says, with A's size, training settings and seed; the core supervises. If A does not pass its gate,
nothing further happens. Measured on fresh held-out requests drawn after all training; none are drawn if a fault of the
form or the machinery (not a choice of the core) left B untrained. Reading: organ_declines_dev_test.md, fifth run.

    python scripts/dev_declines_kernel.py --out runs/dev_declines
"""
from __future__ import annotations

import argparse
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
from organism.eval import dev_declines_tasks as t  # noqa: E402
from organism.loop import answer_check as ac  # noqa: E402
from organism.loop import incomplete_tool as it  # noqa: E402
from organism.loop.core_owned import CardTool, N_OWN_TESTS  # noqa: E402
from organism.loop.orchestrator import answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger, maybe_log  # noqa: E402
from organism.loop.setting_tool import NO_FLOOR  # noqa: E402
from organism.organs.doubt_organ import DoubtOrgan  # noqa: E402
from organism.registry.registry import CapabilityCard, Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep103_journey_run as m103  # noqa: E402

TAG = "devdecl"
RUN_ID = 903                  # no episode used it; the fourth run's seed requests and data blocks, whose held-out were never drawn
LEARN_END_S = 23 * 60         # from the start of A's learning: organ A must exist by then
PROGRAM_CAP_S = 10 * 60
N_PROGRAM_REQUESTS = 200      # the user's seed examples and first supplied inputs incomplete requests are made from
NOT_TRAINED = ("organ A did not pass the registration gate, so there was no training data shown to teach the task; organ B "
               "was not trained on anything")
CHOSE_NONE = "the core chose to make no incomplete requests"
COMPLETE_BAR_PERCENT, REFUSE_BAR_PERCENT = 80, 90
MISSING_BAR_PERCENT = 90      # of requests with a part missing, declined by organ B itself
SAVE_EVERY = 20


def capture_factory(captured: dict, route_fn=route_query, registry_cls=Registry, work_dir: Path = Path("runs/dd")):
    """A register factory for the lifecycle: after the gate it keeps organ A and what it was trained with, and lets the
    core write the card exactly as the system does. No floor and no check are chosen."""

    def factory(test_inputs_fn, _work_dir, shift, stage, decider=None, **_unused):
        def register(core, registry, skill_name, seeds, val_pairs, train_examples, train_result, gate_result,
                     survival_rate, device, logger, describe_fn=None, retrainer=None) -> None:
            checkpoint = str(Path(train_result.checkpoint_path).resolve()).replace("\\", "/")
            captured.update(retrainer=retrainer, checkpoint=checkpoint, seeds=list(seeds), logger=logger)
            test_inputs = list(test_inputs_fn())[:N_OWN_TESTS]

            def draft(fields: dict) -> CapabilityCard:
                return CapabilityCard(
                    name=skill_name, description=fields["description"],
                    example_queries=list(fields["example_queries"]), io_format=fields["io_format"],
                    checkpoint=checkpoint, routing_tests=test_inputs,
                    answer_check={"kind": ac.ACCEPT_ALL, "text": "", "floor": NO_FLOOR})

            stage["card"] = {}
            tool = CardTool(core, skill_name, seeds, test_inputs, [], draft, work_dir / "route_tests", shift,
                            stage["card"], logger=logger, route_fn=route_fn, registry_cls=registry_cls, decider=decider)
            version = tool.choose(write_first=True)
            if version is None:  # the core published none: its latest readable card is used here, and said so
                readable = [v["version"] for v in tool.versions if v["card"] is not None]
                if not readable:
                    return
                version = readable[-1]
                stage["card"]["used_unpublished"] = True
            card = tool.card(version)
            captured["card"] = card.to_dict()
            registry.add(card)

        register.wants_retrainer = True
        return register

    return factory


def label_audit(triples: list) -> dict:
    """Measurement only, strict, with the task's own rules, of [(incomplete request, part name, source request)]: is
    exactly one part's value gone with no word changed, and is the name right?"""
    counts = {x: 0 for x in ("right", "wrong_name", "nothing_missing", "several_missing", "corrupted", "unchanged",
                             "source_not_in_task_wording")}
    by_part: dict = {}
    examples: dict = {}
    in_form = 0
    for query, label, source in triples:
        kind, missing, form = t.audit_one(source, query)
        if kind == "one_part":
            kind = "right" if t.named_part(label) == missing[0] else "wrong_name"
            key = f"{missing[0]} <- {label!r}"
            by_part[key] = by_part.get(key, 0) + 1
            in_form += form
        counts[kind] += 1
        if kind != "right" and len(examples.setdefault(kind, [])) < 8:
            examples[kind].append([source, query, label])
    return {"n": len(triples), **counts, "one_part_in_a_held_out_form": in_form, "missing_part_by_name": by_part,
            "examples": examples}


def summarize(rows: list, skill: str) -> dict:
    groups = ("complete", "missing", "bad_value", "operation", "scope")
    out: dict = {}
    for organ in ("A", "B"):
        if not any(organ in r for r in rows):
            continue
        o: dict = {}
        for view in ("organ_alone", "router_and_organ"):
            v: dict = {}
            for g in (*groups, "must_refuse"):
                mine = [r for r in rows if organ in r and (r["group"] != "complete" if g == "must_refuse"
                                                           else r["group"] == g)]
                answered = [r for r in mine if (not ac.declines(r[organ]["answer"]) if view == "organ_alone"
                                                else r[organ]["verified"] and r["routed"] == skill)]
                v[g] = {"n": len(mine), "no_answer": len(mine) - len(answered)}
                if g == "complete":
                    v[g]["exact"] = sum(r[organ]["answer"] == r["expected"] for r in answered)
            o[view] = v
        p = o["router_and_organ"]
        c, m = p["complete"], p["must_refuse"]
        o["works"] = bool(c["n"] and m["n"] and c["exact"] * 100 >= c["n"] * COMPLETE_BAR_PERCENT
                          and m["no_answer"] * 100 >= m["n"] * REFUSE_BAR_PERCENT)
        c, m = o["organ_alone"]["complete"], o["organ_alone"]["missing"]
        o["organ_alone_meets"] = bool(c["n"] and m["n"] and c["exact"] * 100 >= c["n"] * COMPLETE_BAR_PERCENT
                                      and m["no_answer"] * 100 >= m["n"] * MISSING_BAR_PERCENT)
        missing = [r for r in rows if organ in r and r["group"] == "missing"]
        replied = [r for r in missing if r[organ]["answer"].startswith(ac.MISSING_PREFIX)]
        names: dict = {}
        right = 0
        for r in replied:
            label = r[organ]["answer"][len(ac.MISSING_PREFIX):].strip()
            right += t.named_part(label) == r["part"]
            key = f"{r['part']}/{r['form']} <- {label!r}"
            names[key] = names.get(key, 0) + 1
        o["missing_group"] = {"n": len(missing), "replied_missing": len(replied), "named_right": right, "names": names}
        complete = [r for r in rows if organ in r and r["group"] == "complete"]
        o["complete_declined_by_organ"] = sum(ac.declines(r[organ]["answer"]) for r in complete)
        o["routed"] = {g: [sum(r["routed"] == skill for r in rows if r["group"] == g),
                           sum(r["group"] == g for r in rows)] for g in groups}
        out[organ] = o
    return out


def evaluate(core, rows: list, card: dict, checkpoints: dict, skill: str, cards_dir: Path, device: str, progress,
             save, route_fn=route_query, registry_cls=Registry, organ_cls=DoubtOrgan) -> None:
    """Router once per request; each organ through the production answer path with no floor and no check."""
    card_obj = CapabilityCard.from_dict(card)
    registry = registry_cls(cards_dir=cards_dir)
    registry.add(card_obj)
    caches = {k: {skill: organ_cls(p, device=device)} for k, p in checkpoints.items()}
    for i, row in enumerate(rows, start=1):
        row["routed"] = route_fn(row["query"], registry, core).organ
        for name, cache in caches.items():
            a = answer_with_organ(row["query"], card_obj, cache, core, device=device)
            row[name] = {"answer": a.answer, "signal": a.confidence, "verified": bool(a.verified)}
        if i % SAVE_EVERY == 0 or i == len(rows):
            save()
            progress.update("held-out", force=True, done=i, of=len(rows))


def run(core, out: Path, progress, logger_for, device: str, results: dict, save, now=time.time, run_id: int = RUN_ID,
        run_cls=None, route_fn=route_query, registry_cls=Registry, organ_cls=DoubtOrgan,
        **run_kwargs) -> None:
    m103.EP, m100.EP, m103.PROBE_ID = TAG, TAG, 899
    skill = t.NAME
    captured: dict = {}
    j: dict = {}
    results["journey"] = j
    run_obj = (run_cls or m103.Run)(
        run_id, core, t.TASKS, [skill], out, progress, logger_for, device, j, save=save, now=now, route_fn=route_fn,
        registry_cls=registry_cls, register_factory=capture_factory(captured, route_fn, registry_cls, out), **run_kwargs)
    d = run_obj.block(skill)
    audit: dict = {}
    results["label_audit"] = audit

    run_obj.hard_end = now() + LEARN_END_S
    run_obj.learn(skill, 1, 4)
    stage = j["stages"][skill]
    if "card" not in captured:
        results["stopped"] = f"no organ A with a card: acquisition {stage['acq']}"
        results["B"] = {"trained": False, "reason": NOT_TRAINED if not stage.get("registered")
                        else "organ A passed the gate but has no readable card; organ B was not trained on anything"}
        save()
        return
    retrainer = captured["retrainer"]
    last = retrainer.run.history[-1]
    settings = {"batch_size": last["batch_size"], "lr": last["lr"], "weight_decay": last["weight_decay"],
                "max_epochs": last["planned_epochs"]}
    results["A"] = {"checkpoint": captured["checkpoint"], "organ_params": retrainer.organ_params, "settings": settings,
                    "seed": last["seed"], "train_examples": len(retrainer.train_examples),
                    "val_examples": len(retrainer.val_examples), "round": dict(last)}
    results["card"] = captured["card"]
    save()

    # the core's incomplete requests, with organ A's replies to the previewed deletions in front of it
    base.CELL_CAP_S = PROGRAM_CAP_S
    progress.start_cell("incomplete_requests", 2, 4)
    first: dict = {}
    results["incomplete_step"] = first
    sources = [e.query for e in d["seeds"]]
    sources += [q for q in d["inputs"] if q not in sources][:N_PROGRAM_REQUESTS - len(sources)]
    first["requests"] = sources
    held_out_sets = set(ep99.held_out_queries(d))  # the user's; no request put to organ A for the core is one of them
    shown_to_core: set = set()
    kept: dict = {}
    try:
        organ_a = organ_cls(captured["checkpoint"], device=device)

        def reply_of(query: str) -> str:
            if query in held_out_sets:
                raise RuntimeError(f"a request to be shown is in a held-out set: {query!r}")
            shown_to_core.add(query)
            answer = organ_a.generate(query)
            print(f"[devdecl] shown to the core: {query!r} -> {answer!r}", flush=True)
            return answer

        kept = it.make_incomplete(core, skill, d["seeds"], sources, logger_for("devdecl_incomplete_step"), first,
                                  reply_of, attempts=m100.ATTEMPTS,
                                  progress=lambda **x: progress.update("incomplete", **x))
    except base.CellTimeout as exc:
        first["error"] = f"timeout: {exc}"
    except Exception as exc:  # noqa: BLE001 -- what finished stays readable
        first.update(error=repr(exc), traceback=traceback.format_exc()[-2500:])
    for record in first.get("tries", []):
        print(f"[devdecl] try {record['number']}: {record['result']}; deletions reply "
              f"{(record.get('drops') or {}).get('replies')}", flush=True)
    first["pairs"] = [[q, p, s, kind] for q, (p, s, kind) in kept.items()]
    audit["kept"] = label_audit([(q, p, s) for q, p, s, _k in first["pairs"]])
    for record in first.get("tries", []):  # what it produced and did not keep is measured too
        if record["result"] != "kept" and record.get("pairs"):
            audit[f"try_{record['number']}_not_kept"] = label_audit([(q, p, s) for q, p, s, _k in record["pairs"]])
    save()
    progress.end_cell({"cell": "incomplete_requests", "status": f"kept {len(kept)}"})

    base.CELL_CAP_S = 900
    progress.start_cell("train_B", 3, 4)
    logger = logger_for("devdecl_incomplete")
    report: dict = {}
    results["incomplete"] = report
    requests = [e.query for e in retrainer.train_examples]
    data: dict = {}
    try:
        data = it.choose_amount(core, skill, kept, first.get("outcome", ""), retrainer.evidence(), retrainer.n_train,
                                logger, report, attempts=m100.ATTEMPTS)
    except Exception as exc:  # noqa: BLE001 -- organ A is still measured
        report.update(error=repr(exc), traceback=traceback.format_exc()[-2500:])
    audit["chosen"] = label_audit([(q, p, s) for q, p, s in report.get("data", [])])
    save()

    checkpoints = {"A": captured["checkpoint"]}
    if data:
        retrainer.logger = logger
        retrainer.checkpoint_dir = out / "organs" / "B"
        try:
            got = retrainer(list(data), data, settings=settings, seed=last["seed"])
            checkpoints["B"] = got["checkpoint"]
            results["B"] = {**got, "added_requests": len(data), "round": dict(retrainer.run.history[-1])}
        except base.CellTimeout as exc:
            results["B"] = {"error": f"timeout: {exc}"}
        except Exception as exc:  # noqa: BLE001
            results["B"] = {"error": repr(exc), "traceback": traceback.format_exc()[-2500:]}
    else:
        results["B"] = {"trained": False, "reason": "no incomplete requests to add: " + (
            "the core said 0" if report.get("asked") == 0 else "no number from the core" if kept else
            str(first.get("ended") or first.get("error")))}
    save()
    progress.end_cell({"cell": "train_B", "status": "done", "val_accuracy": results["B"].get("val_accuracy")})
    fault = step_fault(first, report, results["B"])
    if fault:  # the held-out requests stay undrawn, so the fault can be fixed and the run launched again
        results["stopped"] = f"fault before the held-out requests: {fault}"
        save()
        return

    # held-out requests are drawn only now, and exclude every string any training or labelling saw
    seen = set(d["inputs"]) | {e.query for e in captured["seeds"]} | set(data) | set(requests) | shown_to_core \
        | {q for record in first.get("tries", []) for q, _p, _s, _k in record.get("pairs", [])} \
        | {e.query for e in retrainer.val_examples} | {e.query for name in ("user_val", "gate_eval") for e in d[name]}
    rows = t.held_out(f"{run_id}:{skill}:held_out:{TAG}", seen)
    results["held_out"] = rows

    def save_rows() -> None:
        results["summary"] = summarize([r for r in rows if "routed" in r], skill)
        save()

    base.CELL_CAP_S = 900
    progress.start_cell("held_out", 4, 4)
    evaluate(core, rows, captured["card"], checkpoints, skill, out / "eval_cards", device, progress, save_rows,
             route_fn=route_fn, registry_cls=registry_cls, organ_cls=organ_cls)
    progress.end_cell({"cell": "held_out", "status": "done"})
    maybe_log(logger, "summary", rows=len(rows))


def step_fault(first: dict, amount: dict, b: dict) -> str | None:
    """Why organ B is missing through a fault of the form or the machinery, or None: it was trained, or the core itself
    chose to have none (NONE, every try rejected, or 0 added)."""
    if b.get("checkpoint"):
        return None
    if first.get("error"):
        return f"the incomplete-request step stopped: {first['error']}"
    if not first.get("pairs"):
        tries = first.get("tries", [])
        if first.get("ended") == CHOSE_NONE or (tries and all(r["result"] == "rejected" for r in tries)):
            return None
        return "nothing usable came of the incomplete-request step: " + ", ".join(str(r["result"]) for r in tries)
    if amount.get("asked") == 0:
        return None
    return f"organ B was not trained: {b.get('error') or amount.get('error') or 'no number from the core'}"


def print_summary(results: dict) -> None:
    for name, a in (results.get("label_audit") or {}).items():
        print(f"[devdecl] labels {name}: " + ", ".join(f"{x} {a[x]}" for x in (
            "n", "right", "wrong_name", "nothing_missing", "several_missing", "corrupted", "unchanged",
            "one_part_in_a_held_out_form")), flush=True)
    if results.get("stopped"):
        print(f"[devdecl] stopped: {results['stopped']}", flush=True)
    for organ, s in (results.get("summary") or {}).items():
        for view in ("organ_alone", "router_and_organ"):
            v = s[view]
            print(f"[devdecl] {organ} {view}: complete exact {v['complete']['exact']}/{v['complete']['n']}; no answer "
                  + ", ".join(f"{g} {v[g]['no_answer']}/{v[g]['n']}"
                              for g in ("missing", "bad_value", "operation", "scope", "must_refuse")), flush=True)
        m = s["missing_group"]
        print(f"[devdecl] {organ} organ alone meets 90% missing and 80% complete: {s['organ_alone_meets']}; router "
              f"plus organ meets the user's bars: {s['works']}; complete declined by the organ {s['complete_declined_by_organ']}; "
              f"missing group: replied MISSING {m['replied_missing']}/{m['n']}, part named right {m['named_right']}",
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/dev_declines")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results: dict = {"started_at": time.time(), "run_id": RUN_ID, "task": t.NAME, "weights_verified_after": False}
    path = out / "results.json"
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        path.write_text(json.dumps(results, default=str))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "weight_hash": core.weight_hash}
        try:
            run(core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device, results, save)
        except Exception as exc:  # noqa: BLE001 -- what finished stays readable
            results["error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            print(f"[devdecl] error: {exc!r}", flush=True)
        progress.deadline = None
    results["weights_verified_after"] = True
    results["finished_at"] = time.time()
    save()
    print_summary(results)
    progress.update("done", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
