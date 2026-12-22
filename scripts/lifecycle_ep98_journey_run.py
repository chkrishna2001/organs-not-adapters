"""Episode 98: the Ep97 journey in which every card, floor, check and serving choice goes through one interface that
lets the core reason before a strictly parsed choice, the serving decision shows every measured check, and menu rotation
no longer follows the id (pre-registered in ep98_reasoned_decision_prereg_DRAFT.md). One process, one hash-verified
Qwen2.5-7B-Instruct on vLLM; training is the unchanged Ep95 core-decided lifecycle.

First the decision battery (organism/eval/decision_battery.py; read-only). Then ids 180-183. Per id, one fresh registry:
  1. route a date query with an empty registry                       -> expect UNKNOWN
  2. learn date_format: training, the core's card and answer check, then the serving stage
  3. 20 date probes through the production path (the "before" snapshot); date checkpoint hash
  4. route a config query before config_format is learned           -> expect UNKNOWN
  5. learn config_format: training, card, answer check, serving stage (both skills scored)
  6. 20 probes per skill through route_query + answer_with_organ, and 5 out-of-scope queries (the probes are the final
     set: no decision ever depends on them)
  7. new Registry object + empty organ cache: re-answer all 40 probes; date checkpoint hash again
  8. read-only: each skill's probes under its first scored configuration, the audit of each served check, and every
     live card, check and serving decision asked again under every menu rotation
Analysis: scripts/lifecycle_ep98_analyze.py.

    python scripts/lifecycle_ep98_journey_run.py --out runs/lifecycle_ep98_journey
"""
from __future__ import annotations

import argparse
import hashlib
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

from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import answer_check as ac  # noqa: E402
from organism.loop.core_decided import make_user_validation_gate, run_core_decided_acquisition  # noqa: E402
from organism.eval.decision_battery import run_battery  # noqa: E402
from organism.loop.core_owned import N_OWN_TESTS, make_core_owned_register, make_decoys  # noqa: E402
from organism.loop.decide import Decider, ask_many, hashed_shift  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.orchestrator import DEFAULT_CONFIDENCE_THRESHOLD, answer_with_organ, route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.organ import ConfidenceCalibration, Organ  # noqa: E402
from organism.organs.trainer import generate_answer, train  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (OUT_OF_SCOPE, TRAIN_CONFIG)
import lifecycle_ep87_diag_run as ep87  # noqa: E402  (match_raw)
import lifecycle_ep90_valuediag_run as ep90  # noqa: E402  (instrument_amplify)
import lifecycle_ep93_ladder_run as ep93  # noqa: E402  (_draw)
import lifecycle_ep95_journey_run as ep95  # noqa: E402  (trace, label_audit)
import lifecycle_ep98_analyze as an98  # noqa: E402

SKILLS = ["date_format", "config_format"]  # learned in this order
IDS = [180, 181, 182, 183]  # fresh: unused by earlier episodes
N_SEEDS, N_INPUTS, N_USER_VAL, N_SERVE, N_EVAL, N_PROBES = 5, 4000, 30, 30, 120, 20
SKILL_BUDGET_S = 40 * 60
SESSION_DEADLINE_S = 7 * 3600  # ids not started by then are not run and not replaced
CELLS_PER_ID = 7


def blocks(id_: int, skill: str) -> dict:
    """The deterministic, pairwise-disjoint data blocks for one id and skill."""
    taken: set = set()
    stream = ep93._draw(skill, N_SEEDS + N_INPUTS + N_USER_VAL, random.Random(f"{id_}:{skill}:ep98"), taken)
    rest = stream[N_SEEDS + N_INPUTS:]
    serve = ep93._draw(skill, N_SERVE, random.Random(f"{id_}:{skill}:serve98"), taken)
    eval_ = ep93._draw(skill, N_EVAL, random.Random(f"{id_}:{skill}:eval98"), taken)
    probes = ep93._draw(skill, N_PROBES, random.Random(f"{id_}:{skill}:probe98"), taken)

    def ex(pairs):
        return [Example(q, a) for q, a in pairs]

    return {"seeds": ex(stream[:N_SEEDS]), "inputs": [q for q, _a in stream[N_SEEDS:N_SEEDS + N_INPUTS]],
            "truth": dict(stream[N_SEEDS:N_SEEDS + N_INPUTS]),  # read-only label audit; never given to the run
            "user_val": ex(rest), "serve": ex(serve), "eval120": ex(eval_), "probes": ex(probes),
            "all_queries": set(taken)}


def unlabeled_inputs(supply: InputSupply, n: int = N_OWN_TESTS) -> list[str]:
    """User inputs that no labelling call was ever given (so none was ever in a training pool)."""
    offered = {row[0] for call in supply.calls for row in call.get("labeled", [])}
    return [q for q in supply.inputs if q not in offered][:n]


def file_hash(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def audit_check(core, card, items: list, seed: str, organ, update=lambda n: None) -> dict:
    """Read-only, against the true answers (`items`: [query, gold, _]): the served check (floor and judgement) and, for
    comparison, floor 0.5 with the standard verify(). Wrong answers are the organ's truly wrong ones and one decoy per
    true answer (judgement only: a decoy has no organ confidence)."""
    check = card.answer_check
    d = card.to_dict()
    standard = {"kind": ac.STANDARD, "floor": DEFAULT_CONFIDENCE_THRESHOLD}
    rows = []
    for q, gold, _ in items:
        answer, confidence = organ.generate(q), organ.confidence(q)
        rows.append({"source": "organ", "query": q, "answer": answer, "correct": answer == gold, "confidence": confidence})
    rows += [{"source": "decoy", "query": q, "answer": a, "correct": False, "confidence": None}
             for q, a in make_decoys([(q, gold) for q, gold, _ in items], seed)]
    for i, r in enumerate(rows):
        for key, c in (("served", check), ("standard", standard)):
            floor_ok = r["confidence"] is None or r["confidence"] >= c.get("floor", 1.0)
            r[key] = bool(floor_ok and ac.run_check(core, c, r["query"], r["answer"], d))
        update(i + 1)

    def rates(key: str) -> dict:
        right = [r for r in rows if r["correct"]]
        wrong = [r for r in rows if not r["correct"]]
        return {"accepted_correct": sum(r[key] for r in right), "n_correct": len(right),
                "rejected_wrong": sum(not r[key] for r in wrong), "n_wrong": len(wrong),
                "organ_wrong_rejected": sum(not r[key] for r in wrong if r["source"] == "organ"),
                "n_organ_wrong": sum(r["source"] == "organ" for r in wrong)}

    return {"kind": check.get("kind"), "floor": check.get("floor"), "served": rates("served"),
            "standard": rates("standard"), "rows": rows}


def live_decider(id_: int, skill: str, records: list) -> Decider:
    """Reasoned choices over full evidence; each decision's menu rotation is hashed, so it does not follow the id."""
    return Decider(reasoned=True, full_evidence=True, records=records,
                   shift_fn=lambda kind, n: hashed_shift(f"ep98:{id_}:{skill}:{kind}:{n}"))


def replay_decisions(core, stages: dict, logger=None, update=lambda **kw: None, out: list | None = None) -> list:
    """Read-only: every live menu decision with at least two options, asked again under every rotation."""
    out = [] if out is None else out
    todo = [(s, r) for s, stage in stages.items() for r in stage.get("live_decisions") or [] if len(r["menu"]) >= 2]
    for k, (skill, r) in enumerate(todo, start=1):
        menu = [(tuple(a), d) for a, d in r["menu"]]
        asked = ask_many(core, [{"template": r["template"], "fields": r["fields"], "menu": menu, "shift": s}
                                for s in range(len(menu))], True)
        rotations = [{"shift": s, "letter": a["letter"], "raw": a["raw"], "reasoning": a["reasoning"],
                      "choice": None if a["choice"] is None else list(a["choice"])} for s, a in enumerate(asked)]
        out.append({"skill": skill, "kind": r["kind"], "n": r["n"], "live_shift": r["shift"] % len(menu),
                    "live_choice": None if r["choice"] is None else list(r["choice"]), "rotations": rotations})
        if logger is not None:
            for a in asked:
                logger.log("replayed_decision", skill=skill, kind=r["kind"], prompt=a["prompt"], raw_output=a["raw"],
                           reasoning=a["reasoning"])
        update(done=k, of=len(todo))
    return out


def run_id(id_: int, core, out: Path, progress, logger_for, device: str, acquire_fn=run_core_decided_acquisition,
           route_fn=route_query, answer_fn=answer_with_organ, match_fn=ep87.match_raw, registry_cls=Registry,
           base_gate=check_registration_gate, gate_answer_fn=generate_answer, train_fn=train, now=time.time,
           cell_offset: int = 0, n_cells: int = 28, save=lambda: None, j: dict | None = None, organ_cls=Organ,
           register_factory=make_core_owned_register) -> dict:
    b = {s: blocks(id_, s) for s in SKILLS}
    j = {} if j is None else j
    j.update({"id": id_, "menu_shift": id_ % 4, "gap_checks": {}, "stages": {}, "probes_before": [], "probes": [],
              "oos": [], "persistence": [], "date_checkpoint": {}, "first_config_probes": {}, "audit": {}})
    cards_dir = out / "cards" / f"id{id_}"
    registry = registry_cls(cards_dir=cards_dir)
    cell = [cell_offset]
    date_ckpt = out / "organs" / f"date_format_id{id_}_learn" / "date_format" / "best.pt"

    def next_cell(name: str) -> None:
        cell[0] += 1
        progress.start_cell(name, cell[0], n_cells)

    def learn(skill: str) -> None:
        name = f"{skill}_id{id_}_learn"
        next_cell(name)
        t = now()
        d = b[skill]
        stage: dict = {"seeds": [[e.query, e.answer] for e in d["seeds"]], "rounds": [], "pool": [], "supply": [],
                       "card": {}, "check": {}, "serve": {}, "served_details": [], "served_cards": [],
                       "held_out_queries": [e.query for e in
                                            d["user_val"] + d["serve"] + d["eval120"] + d["probes"]]}
        j["stages"][skill] = stage
        gate_fn = make_user_validation_gate(d["user_val"], d["eval120"], stage["rounds"], base_gate=base_gate,
                                            answer_fn=gate_answer_fn)
        undo = ep90.instrument_amplify(core, stage["pool"])
        sup = InputSupply(d["inputs"])
        core.amplify_input_supply = sup
        core.amplify_value_fill = None
        core.amplify_diversity = None
        lg = logger_for(name)

        def score_fn(reg, names: list[str]) -> dict:
            """The served path on the user's held-out examples of each named skill. Only the counts are returned to the
            core's side; the rows are kept for the analysis."""
            own = reg.get(skill)
            stage["served_cards"].append(None if own is None else own.to_dict())
            cache: dict = {}
            counts, details = {}, {}
            for n in names:
                rows = []
                for item in b[n]["serve"]:
                    rows.append(probe(n, item, reg, cache))
                    progress.update("scoring served path", skill=n, scoring=len(stage["served_details"]) + 1,
                                    done=len(rows), correct=sum(r["exact"] for r in rows))
                counts[n] = (sum(r["exact"] for r in rows), len(rows))
                details[n] = rows
            stage["served_details"].append(details)
            save()
            return counts

        stage["live_decisions"] = []
        register = register_factory(lambda: unlabeled_inputs(sup), out / "route_tests" / f"id{id_}" / skill, id_ % 4,
                                    stage, route_fn=route_fn, registry_cls=registry_cls, score_fn=score_fn,
                                    decider=live_decider(id_, skill, stage["live_decisions"]))
        try:
            res = acquire_fn(core, registry, d["seeds"], skill, sup, gate_fn, N_USER_VAL, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, deadline=t + SKILL_BUDGET_S, menu_shift=id_ % 4,
                             device=device, logger=lg, now=now, train_fn=train_fn, register_fn=register)
            stage["registered"] = bool(res.registered)  # the gate; publication is stage["card"]
            stage["acq"] = {"status": "done", "reason": res.reason, "mode": res.amplify_mode,
                            "seed_accuracy": res.gate.seed_accuracy if res.gate else None,
                            "val_accuracy": res.gate.val_accuracy if res.gate else None}
        except base.CellTimeout as exc:
            stage["registered"] = bool(stage["rounds"] and stage["rounds"][-1]["passed"])
            stage["acq"] = {"status": "timeout", "reason": str(exc)}
        except Exception as exc:  # noqa: BLE001
            stage["registered"] = False
            stage["acq"] = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-2500:]}
        finally:
            undo()
            core.amplify_input_supply = None
        progress.deadline = None
        stage["supply"] = sup.calls
        stage["label_audit"] = ep95.label_audit(sup.calls, d["truth"])
        stage["trace"] = ep95.trace(getattr(lg, "path", None))
        stage["acq"]["seconds"] = round(now() - t, 1)
        card = registry.get(skill)
        stage["published_card"] = card.to_dict() if card is not None else None
        save()
        progress.end_cell({"cell": name, "registered": stage["registered"], "published": card is not None,
                           "check": (card.answer_check.get("kind") if card is not None else None),
                           **{k: v for k, v in stage["acq"].items() if k != "traceback"}})

    def gap(key: str, skill: str) -> None:
        r = route_fn(b[skill]["probes"][0].query, registry, core)
        j["gap_checks"][key] = {"query": b[skill]["probes"][0].query, "organ": r.organ, "stage": r.stage}

    def ask(query: str, reg, cache: dict) -> dict:
        """The production path: route, then the organ answers and must pass the card's floor and check."""
        r = route_fn(query, reg, core)
        rec = {"routed_organ": r.organ, "stage": r.stage, "answer": None, "confidence": None, "verified": False}
        if r.organ is not None:
            a = answer_fn(query, reg.get(r.organ), cache, core, device=device)
            rec.update(answer=a.answer, confidence=round(a.confidence, 4), verified=bool(a.verified))
        return rec

    def probe(skill: str, p, reg, cache: dict) -> dict:
        rec = {"skill": skill, "query": p.query, "expected": p.answer, **ask(p.query, reg, cache)}
        rec["exact"] = rec["routed_organ"] == skill and rec["verified"] and rec["answer"] == p.answer
        return rec

    def guarded(name: str, status_key: str, body) -> None:
        next_cell(name)
        try:
            body()
            j[status_key] = "done"
        except base.CellTimeout as exc:
            j[status_key] = f"timeout: {exc}"
        except Exception as exc:  # noqa: BLE001
            j[status_key] = f"error: {exc!r}"
            j[status_key + "_traceback"] = traceback.format_exc()[-2500:]
        progress.deadline = None
        save()
        progress.end_cell({"cell": name, "status": j[status_key]})

    def before() -> None:
        j["date_checkpoint"]["before"] = file_hash(date_ckpt)
        cache: dict = {}
        for p in b["date_format"]["probes"]:
            j["probes_before"].append(probe("date_format", p, registry, cache))
            progress.update("probing date before config", done=len(j["probes_before"]))

    def final() -> None:
        cache: dict = {}
        cards = registry.list()
        j["cards"] = [c.to_dict() for c in cards]
        for skill in SKILLS:
            for p in b[skill]["probes"]:
                rec = probe(skill, p, registry, cache)
                rec["matches"] = {c.name: match_fn(core, p.query, c.to_dict())["raw"] for c in cards}
                j["probes"].append(rec)
                progress.update("probing", done=len(j["probes"]))
        for q in ep86.OUT_OF_SCOPE:
            r = route_fn(q, registry, core)
            j["oos"].append({"query": q, "organ": r.organ, "stage": r.stage})
        registry2, cache2 = registry_cls(cards_dir=cards_dir), {}
        for first in j["probes"]:
            again = ask(first["query"], registry2, cache2)
            j["persistence"].append(all(again[k] == first[k] for k in ("routed_organ", "answer", "verified")))
        j["date_checkpoint"]["after"] = file_hash(date_ckpt)

    def first_configuration() -> None:
        """Read-only: the final probes under the first scored configuration of each skill, with the other cards as they
        ended. Shows on untouched requests what the core's revisions changed. Influences nothing."""
        for skill in SKILLS:
            served = j["stages"][skill].get("served_cards") or []
            if not served:
                continue
            reg = registry_cls(cards_dir=out / "first_cards" / f"id{id_}" / skill)
            for card in registry.list():
                if card.name != skill:
                    reg.add(card)
            if served[0] is not None:
                reg.add(served[0])
            cache: dict = {}
            rows: list = []
            for p in b[skill]["probes"]:
                rows.append(probe(skill, p, reg, cache))
                progress.update("probing first configuration", skill=skill, done=len(rows))
            j["first_config_probes"][skill] = rows

    def audit() -> None:
        for skill in SKILLS:
            card = registry.get(skill)
            rounds = j["stages"][skill]["rounds"]
            if card is None or not rounds:
                continue
            calibration = ConfidenceCalibration.from_dict(card.confidence_calibration)
            organ = organ_cls(card.checkpoint, calibration=calibration, device=device)
            j["audit"][skill] = audit_check(core, card, rounds[-1]["E"], f"{id_}:{skill}:audit", organ,
                                            update=lambda n, s=skill: progress.update("auditing check", skill=s, done=n))

    def replay() -> None:
        j["replays"] = []
        replay_decisions(core, j["stages"], logger=logger_for(f"replay_id{id_}_decisions"), out=j["replays"],
                         update=lambda **kw: progress.update("replaying decisions", **kw))

    gap("empty_registry", "date_format")
    learn("date_format")
    guarded(f"before_id{id_}", "before_status", before)
    gap("before_config", "config_format")
    j["gap_checks"]["before_config"]["date_registered"] = j["stages"]["date_format"]["registered"]
    learn("config_format")
    guarded(f"probes_id{id_}", "probe_status", final)
    guarded(f"first_id{id_}", "first_status", first_configuration)
    guarded(f"audit_id{id_}", "audit_status", audit)
    guarded(f"replay_id{id_}", "replay_status", replay)
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep98_journey")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = SKILL_BUDGET_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"ids": [], "started_at": t0, "skill_budget_s": SKILL_BUDGET_S, "weights_verified_after": False}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    def save() -> None:
        results_path.write_text(json.dumps(results))

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        n_cells = len(IDS) * CELLS_PER_ID
        progress.start_cell("battery", 0, n_cells)
        progress.deadline = None
        tb = time.time()
        try:
            results["battery"] = run_battery(core, update=lambda **kw: progress.update("decision battery", **kw))
            results["battery_status"] = "done"
        except Exception as exc:  # noqa: BLE001 -- recorded; the journey still runs
            results["battery_status"] = f"error: {exc!r}"
            results["battery_traceback"] = traceback.format_exc()[-3000:]
        results["battery_seconds"] = round(time.time() - tb, 1)
        save()
        progress.end_cell({"cell": "battery", "status": results["battery_status"]})
        for k, id_ in enumerate(IDS):
            if time.time() - t0 > SESSION_DEADLINE_S:
                results["ids"].append({"id": id_, "status": "not_run", "reason": "session deadline"})
                continue
            tj = time.time()
            j: dict = {"id": id_, "status": "running"}
            results["ids"].append(j)  # listed from the start, so every finished cell is saved (and mirrored) at once
            try:
                run_id(id_, core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress), device,
                       cell_offset=k * CELLS_PER_ID, n_cells=n_cells, save=save, j=j)
                j["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                j.update(status="error", error=repr(exc), traceback=traceback.format_exc()[-3000:])
            j["seconds"] = round(time.time() - tj, 1)
            save()
            stages = " ".join(f"{s}:gate={v.get('registered')},card={v.get('published_card') is not None},"
                              f"check={((v.get('published_card') or {}).get('answer_check') or {}).get('kind')},"
                              f"scores={[c['scores'].get(s) for c in (v.get('serve') or {}).get('configs', [])]}"
                              for s, v in j.get("stages", {}).items())
            print(f"[ep98] id {id_}: status={j['status']} {j['seconds']}s {stages} "
                  f"exact={sum(1 for p in j.get('probes', []) if p.get('exact'))}/{len(j.get('probes', []))}", flush=True)
    results["weights_verified_after"] = True
    results["summary"] = an98.summarize(results["ids"], True, results.get("battery"))
    results["finished_at"] = time.time()
    save()
    progress.update("all ids done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
