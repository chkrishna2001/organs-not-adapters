"""Episode 87: diagnostic of Ep86's route/answer failures (pre-registered in
ep87_ep86_diagnostic_prereg_DRAFT.md). Local Qwen2.5-7B-Instruct on vLLM, one process, hash-verified.

Part A (routing replay, no training): the unchanged single-card YES/NO match prompt, raw output logged, on
the 8 saved Ep86 cards and the 40 saved Ep86 probes (A1), the cards' own example queries and out-of-scope
queries (A2), a swapped date_format description (A3, experimenter manipulation), rewritten date queries (A4),
and a second identical pass (A5).

Part B (organ accuracy decomposition): replicate ids 70-73; learn date_format then config_format exactly as
Ep86 (run_core_managed_acquisition), then call each organ directly on the gate's held-out set (B1), 20 fresh
generator queries (B2) and the seeds (B3), with confidence and the core's verify per item; overlap metrics;
persistence with a new Registry and a freshly loaded Organ.

    python scripts/lifecycle_ep87_diag_run.py --out runs/lifecycle_ep87_diag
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
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.loop.core_lifecycle import run_core_managed_acquisition  # noqa: E402
from organism.loop.orchestrator import DEFAULT_CONFIDENCE_THRESHOLD  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.organ import ConfidenceCalibration, Organ  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)

INPUTS = REPO / "scripts" / "ep87_inputs"
SKILLS = ["date_format", "config_format"]
REPLICATES = list(range(70, 74))  # fresh ids: none of 0-2, 10-17, 20-31, 40-43, 50-53, 60-63, 900
K_SEEDS = 5
N_FRESH = 20
TRAIN_CONFIG = "organism/configs/training.yaml"
SESSION_BUDGET_S = 8.0 * 3600
ACQ_CAP_S = 25 * 60
HARD_MAX_EPOCHS = 150
EP86_REPS = [60, 61, 62, 63]
OUT_OF_SCOPE = [  # identical to Ep86
    "What is the capital of France?",
    "Write a haiku about autumn.",
    "Translate 'good morning' into Spanish.",
    "Solve 12 * 13.",
    "Summarize the plot of Hamlet in one sentence.",
]
SWAP_DESCRIPTION = "Converts a date written as YYYY-MM-DD into the Krishna calendar format (DD-MM-YYYY)."
A4_TEMPLATE = "Rearrange the date {d} from YYYY-MM-DD to DD-MM-YYYY"
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


# ---------------------------------------------------------------- Part A
def match_raw(core, query: str, card: dict) -> dict:
    """The exact FrozenCore._card_matches path (same card rendering, same prompt, temperature 0.0, 8 new
    tokens, same strict parse), but keeping the raw string."""
    prompt = prompts.render_card_match_prompt(query, core._render_card(card))
    raw = core.generate(prompt, temperature=0.0, max_new_tokens=8)
    return {"raw": raw, "yes": raw.strip().upper() == "YES"}


def load_inputs() -> tuple[dict, list[dict]]:
    cards = {}
    for rep in EP86_REPS:
        for sk in SKILLS:
            cards[(rep, sk)] = json.loads((INPUTS / "ep86_cards" / f"r{rep}_{sk}.json").read_text(encoding="utf-8"))
    probes = json.loads((INPUTS / "ep86_probes.json").read_text(encoding="utf-8"))
    return cards, probes


def a4_query(query: str) -> str:
    m = _DATE_RE.search(query)
    assert m, query
    return A4_TEMPLATE.format(d=m.group(0))


def count_yes(rows: list[dict]) -> dict:
    return {"n": len(rows), "yes": sum(1 for r in rows if r["yes"]),
            "distinct_raw": sorted({r["raw"] for r in rows})}


def part_a(core, progress) -> dict:
    cards, probes = load_inputs()
    out: dict = {}

    def a1_pass() -> list[dict]:
        rows = []
        for p in probes:
            for sk in SKILLS:
                r = match_raw(core, p["query"], cards[(p["replicate"], sk)])
                rows.append({"replicate": p["replicate"], "probe_skill": p["skill"], "card": sk, "query": p["query"], **r})
        return rows

    progress.update("part A: A1 as-is replay", force=True)
    a1 = a1_pass()
    out["A1"] = a1
    out["A1_summary"] = {f"{ps}->{cs}": count_yes([r for r in a1 if r["probe_skill"] == ps and r["card"] == cs])
                         for ps in SKILLS for cs in SKILLS}
    progress.update("part A: A2 self-match + out-of-scope", force=True)
    a2 = []
    for (rep, sk), c in cards.items():
        for q in c["example_queries"]:
            a2.append({"replicate": rep, "card": sk, "kind": "example_query", "query": q, **match_raw(core, q, c)})
        for q in OUT_OF_SCOPE:
            a2.append({"replicate": rep, "card": sk, "kind": "out_of_scope", "query": q, **match_raw(core, q, c)})
    out["A2"] = a2
    out["A2_summary"] = {f"{sk}:{k}": count_yes([r for r in a2 if r["card"] == sk and r["kind"] == k])
                         for sk in SKILLS for k in ("example_query", "out_of_scope")}
    progress.update("part A: A3 swapped date_format description", force=True)
    a3 = []
    for p in probes:
        if p["skill"] != "date_format":
            continue
        card = dict(cards[(p["replicate"], "date_format")], description=SWAP_DESCRIPTION)
        a3.append({"replicate": p["replicate"], "query": p["query"], **match_raw(core, p["query"], card)})
    out["A3"], out["A3_summary"] = a3, count_yes(a3)
    progress.update("part A: A4 rewritten date queries", force=True)
    a4 = []
    for p in probes:
        if p["skill"] != "date_format":
            continue
        q = a4_query(p["query"])
        a4.append({"replicate": p["replicate"], "query": q, **match_raw(core, q, cards[(p["replicate"], "date_format")])})
    out["A4"], out["A4_summary"] = a4, count_yes(a4)
    progress.update("part A: A5 determinism (second A1 pass)", force=True)
    a1b = a1_pass()
    out["A5_identical_raw"] = [a["raw"] for a in a1] == [b["raw"] for b in a1b]
    out["A5_n_differences"] = sum(1 for a, b in zip(a1, a1b) if a["raw"] != b["raw"])
    return out


# ---------------------------------------------------------------- Part B
def seeds_for(skill: str, rep: int) -> list[Example]:
    rng = random.Random(f"{rep}:{skill}:{K_SEEDS}")  # same formula as Ep80-86
    return [Example(q, a) for q, a in SKILL_GENERATORS[skill](K_SEEDS, rng)]


def fresh_for(skill: str, rep: int, exclude_queries: set[str]) -> list[Example]:
    rng = random.Random(f"{rep}:{skill}:probe20")
    taken = set(exclude_queries)
    out: list[Example] = []
    for q, a in SKILL_GENERATORS[skill](N_FRESH * 10, rng):
        if q not in taken:
            taken.add(q)
            out.append(Example(q, a))
        if len(out) == N_FRESH:
            break
    assert len(out) == N_FRESH, (skill, rep)
    return out


def overlap(items: list[Example], train: list[Example]) -> dict:
    tq, ta = {e.query for e in train}, {e.answer for e in train}
    n = len(items)
    return {"n": n, "query_in_train": sum(1 for e in items if e.query in tq) / n if n else None,
            "answer_in_train": sum(1 for e in items if e.answer in ta) / n if n else None}


def eval_set(organ: Organ, core, card: dict, items: list[Example]) -> list[dict]:
    rows = []
    for e in items:
        ans = organ.generate(e.query)
        conf = organ.confidence(e.query)
        v = core.verify(e.query, ans, card)
        rows.append({"query": e.query, "expected": e.answer, "answer": ans, "exact": ans == e.answer,
                     "confidence": round(conf, 4), "verify": bool(v),
                     "accepted": bool(conf >= DEFAULT_CONFIDENCE_THRESHOLD and v)})
    return rows


def summarize_set(rows: list[dict]) -> dict:
    wrong = [r for r in rows if not r["exact"]]
    return {"n": len(rows), "exact": sum(1 for r in rows if r["exact"]),
            "accuracy": (sum(1 for r in rows if r["exact"]) / len(rows)) if rows else None,
            "wrong": len(wrong), "wrong_accepted": sum(1 for r in wrong if r["accepted"]),
            "wrong_conf_ge_floor": sum(1 for r in wrong if r["confidence"] >= DEFAULT_CONFIDENCE_THRESHOLD),
            "wrong_verified": sum(1 for r in wrong if r["verify"])}


def load_organ(card_obj, device: str) -> Organ:
    cal = ConfidenceCalibration.from_dict(card_obj.confidence_calibration) if card_obj.confidence_calibration else None
    return Organ(card_obj.checkpoint, calibration=cal, device=device)


def part_b_skill(core, rep: int, skill: str, registry, out: Path, progress, logger_for, device: str, idx: int,
                 acquire_fn=run_core_managed_acquisition) -> dict:
    rec: dict = {"replicate": rep, "skill": skill}
    seeds = seeds_for(skill, rep)
    name = f"{skill}_r{rep}_learn"
    progress.start_cell(name, idx, len(REPLICATES) * len(SKILLS))
    t = time.time()
    res = None
    try:
        res = acquire_fn(core, registry, seeds, skill, TRAIN_CONFIG, checkpoints_root=out / "organs" / name,
                         device=device, logger=logger_for(name), hard_max_epochs=HARD_MAX_EPOCHS)
        rec.update(status="done", registered=bool(res.registered), reason=res.reason,
                   gate_seed_accuracy=res.gate.seed_accuracy if res.gate else None,
                   gate_val_accuracy=res.gate.val_accuracy if res.gate else None, mode=res.amplify_mode)
    except base.CellTimeout as exc:
        rec.update(status="timeout", registered=False, reason=str(exc))
    except Exception as exc:  # noqa: BLE001
        rec.update(status="error", registered=False, error=repr(exc), traceback=traceback.format_exc()[-2500:])
    rec["learn_seconds"] = round(time.time() - t, 1)
    progress.deadline = None
    progress.end_cell({"cell": name, **{k: v for k, v in rec.items() if k != "traceback"}})
    if not rec.get("registered"):
        rec["evaluation"] = "not available (organ not registered)"
        return rec
    progress.update(f"evaluating {name}", force=True)
    card_obj = registry.get(skill)
    card = card_obj.to_dict()
    organ = load_organ(card_obj, device)
    train = list(res.train_examples)
    val = list(res.val_examples)
    known_q = {e.query for e in train} | {e.query for e in val} | {e.query for e in seeds}
    fresh = fresh_for(skill, rep, known_q)
    sets = {"B1_gate_val": val, "B2_fresh": fresh, "B3_seeds": seeds}
    rows = {k: eval_set(organ, core, card, v) for k, v in sets.items()}
    rec["sets"] = {k: summarize_set(v) for k, v in rows.items()}
    rec["b1_reproduces_gate_val"] = (abs(rec["sets"]["B1_gate_val"]["accuracy"] - rec["gate_val_accuracy"]) < 1e-9
                                     if rec["gate_val_accuracy"] is not None and val else None)
    rec["overlap"] = {"B1_gate_val": overlap(val, train), "B2_fresh": overlap(fresh, train)}
    rec["n_train"], rec["n_val"] = len(train), len(val)
    rec["rows"] = rows  # per-item answers, confidence and verify for all three sets
    # persistence: 5 from B1 + 5 from B2, first-pass answers vs a new Registry + freshly loaded Organ
    pq = [r["query"] for r in rows["B1_gate_val"][:5]] + [r["query"] for r in rows["B2_fresh"][:5]]
    first = {r["query"]: r["answer"] for r in rows["B1_gate_val"][:5] + rows["B2_fresh"][:5]}
    registry2 = Registry(cards_dir=registry.cards_dir)
    organ2 = load_organ(registry2.get(skill), device)
    reloaded = {q: organ2.generate(q) for q in pq}
    diffs = [{"query": q, "first": first[q], "reloaded": reloaded[q]} for q in pq if reloaded[q] != first[q]]
    rec["persistence"] = {"n": len(pq), "identical": len(pq) - len(diffs), "non_identical": diffs}
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep87_diag")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = ACQ_CAP_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"started_at": t0, "acq_cap_s": ACQ_CAP_S, "part_b": []}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        try:
            results["part_a"] = part_a(core, progress)
        except Exception as exc:  # noqa: BLE001
            results["part_a"] = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
        results_path.write_text(json.dumps(results, indent=1))
        idx = 0
        for rep in REPLICATES:
            registry = Registry(cards_dir=out / "cards" / f"r{rep}")
            for skill in SKILLS:
                idx += 1
                if time.time() - t0 > SESSION_BUDGET_S:
                    results["part_b"].append({"replicate": rep, "skill": skill, "status": "not_run",
                                              "reason": "session budget"})
                    continue
                try:
                    rec = part_b_skill(core, rep, skill, registry, out, progress,
                                       lambda n: base.ProgressLogger(n, out / "sessions", progress), device, idx)
                except Exception as exc:  # noqa: BLE001
                    rec = {"replicate": rep, "skill": skill, "status": "error", "error": repr(exc),
                           "traceback": traceback.format_exc()[-3000:]}
                results["part_b"].append(rec)
                results_path.write_text(json.dumps(results, indent=1))
                print(f"[ep87] r{rep} {skill}: status={rec.get('status')} registered={rec.get('registered')} "
                      f"sets={ {k: (v['exact'], v['n']) for k, v in (rec.get('sets') or {}).items()} }", flush=True)
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results, indent=1))
    progress.update("all done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
