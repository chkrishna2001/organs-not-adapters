"""Episode 90: value-copy diagnostic of the config_format pool-val vs fresh-query gap (pre-registered in
ep90_value_copy_diagnostic_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM; no hosted model.

NO training change: the loop is the Ep89 arm C loop (run_core_managed_acquisition, current amplify, I1 card self-check,
I2 oracle gate with the Ep88/Ep89 decision). New: every amplify() call's returned examples are stored in full, and after
every gate round the freshly trained organ is evaluated read-only on
  V     the original gate's held-out pool queries (per item),
  O20   the oracle gate's own 20 fresh generator queries,
  O100  100 further fresh generator queries (Random(f"{rep}:{skill}:diag100")),
  R100  (config_format only) 100 recombinations of the pool's own per-key values (Random(f"{rep}:config_format:recomb100")).
Per replicate: gap check on an empty registry, learn date_format, learn config_format (both always attempted); no probes,
routing, out-of-scope or persistence steps. Analysis is a separate script (scripts/lifecycle_ep90_analyze.py).

    python scripts/lifecycle_ep90_valuediag_run.py --out runs/lifecycle_ep90_valuediag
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

from organism.core.core_config import verified_core  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import (SKILL_GENERATORS, _CONFIG_QUERY_TEMPLATES, config_format as true_config_format)  # noqa: E402
from organism.loop.card_selfcheck import make_describe_fn  # noqa: E402
from organism.loop.core_lifecycle import run_core_managed_acquisition  # noqa: E402
from organism.loop.gate import check_registration_gate  # noqa: E402
from organism.loop.orchestrator import route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.trainer import generate_answer  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, ProgressLogger, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (seeds_for, probes_for, TRAIN_CONFIG, caps)
import lifecycle_ep88_fix_run as ep88  # noqa: E402  (make_oracle_gate: the I2 instrument, unchanged)
import lifecycle_ep90_analyze as an  # noqa: E402

SKILLS = ep86.SKILLS  # date_format, then config_format
REPLICATES = [100, 101, 102, 103]  # fresh: none of 0-2, 10-17, 20-31, 40-43, 50-53, 60-63, 70-73, 80-83, 90-93, 900
N_DIAG = 100
N_RECOMB = 100
ACQ_CAP_S = ep86.ACQ_CAP_S
SESSION_DEADLINE_S = 7.5 * 3600


def diag_items(skill: str, rep: int, exclude: set[str]) -> list[Example]:
    """100 further fresh generator queries (never equal to an excluded query)."""
    rng = random.Random(f"{rep}:{skill}:diag100")
    taken = set(exclude)
    out: list[Example] = []
    for q, a in SKILL_GENERATORS[skill](N_DIAG * 10, rng):
        if q not in taken:
            taken.add(q)
            out.append(Example(q, a))
        if len(out) == N_DIAG:
            break
    assert len(out) == N_DIAG, (skill, rep)
    return out


def recomb_items(pool_pairs: list, rep: int, exclude: set[str]) -> tuple[list[Example], str | None]:
    """R100: new key orders and combinations of values the pool already contains under each key (gold from the true
    function). Returns (items, reason it is short or empty)."""
    vals: dict[str, set] = {k: set() for k in an.CONFIG_KEYS}
    for q, _a in pool_pairs:
        for k, v in an.parse_config_query(q).items():
            if k in vals:
                vals[k].add(v)
    if any(not v for v in vals.values()):
        return [], "pool has no values for some key"
    lists = {k: sorted(v) for k, v in vals.items()}
    rng = random.Random(f"{rep}:config_format:recomb100")
    taken = set(exclude) | {q for q, _a in pool_pairs}
    out: list[Example] = []
    for _ in range(20000):
        if len(out) == N_RECOMB:
            break
        order = list(an.CONFIG_KEYS)
        rng.shuffle(order)
        phrase = " ".join(f"{k}={rng.choice(lists[k])}" for k in order)
        q = _CONFIG_QUERY_TEMPLATES[0].format(phrase)
        if q in taken:
            continue
        taken.add(q)
        out.append(Example(q, true_config_format(phrase)))
    return out, (None if len(out) == N_RECOMB else f"only {len(out)} distinct recombinations possible")


def instrument_amplify(core, sink: list):
    """Store every pool core.amplify() returns, in full; returns an undo fn."""
    orig = core.amplify
    had_instance_attr = "amplify" in vars(core)

    def wrapped(seed_examples, n_target, *a, **kw):
        res = orig(seed_examples, n_target, *a, **kw)
        sink.append({"call": len(sink) + 1, "n_target": n_target, "mode": res.mode, "n_generated": res.n_generated,
                     "n_survived": res.n_survived, "survival_rate": round(res.survival_rate, 4),
                     "examples": [[e.query, e.answer] for e in res.examples]})
        return res

    core.amplify = wrapped

    def undo():
        if had_instance_attr:
            core.amplify = orig
        else:
            del core.amplify
    return undo


def make_diag_gate(skill: str, rep: int, exclude: set[str], round_sink: list, pool_getter,
                   base_gate=check_registration_gate, answer_fn=generate_answer, recomb: bool = True):
    """gate_fn for run_core_managed_acquisition. Decision identical to the Ep88/Ep89 oracle gate (it IS that gate); the
    extra read-only evaluations are logged per round and never change the returned GateResult."""
    inner: list = []
    oracle_gate = ep88.make_oracle_gate(skill, rep, exclude, inner, base_gate=base_gate, answer_fn=answer_fn)
    cache: dict = {}

    def gate_fn(model, tokenizer, seeds, val_examples, device):
        g = oracle_gate(model, tokenizer, seeds, val_examples, device)
        rec = dict(inner[-1])
        o20 = oracle_gate.items()
        if "o100" not in cache:
            cache["o100"] = diag_items(skill, rep, set(exclude) | {e.query for e in seeds} | {e.query for e in o20})
        o100 = cache["o100"]

        def ans(items):
            return [[e.query, e.answer, answer_fn(model, tokenizer, e.query, device)] for e in items]

        rec["V"], rec["O20"], rec["O100"] = ans(val_examples), ans(o20), ans(o100)
        rec["o20_matches_gate"] = abs(sum(1 for _q, gold, got in rec["O20"] if got == gold) / len(o20)
                                      - rec["oracle_accuracy"]) < 1e-9
        if skill == "config_format" and recomb:
            pool = [tuple(p) for call in pool_getter() for p in call["examples"]] + [(e.query, e.answer) for e in seeds]
            r100, why = recomb_items(pool, rep, set(exclude) | {e.query for e in seeds} | {e.query for e in o20}
                                     | {q for q, _g, _a in rec["O100"]})
            rec["R100"], rec["R100_note"] = ans(r100), why
        round_sink.append(rec)
        return g

    gate_fn.items = oracle_gate.items
    return gate_fn


def run_replicate(rep: int, core, out: Path, progress, logger_for, device: str, acquire_fn=run_core_managed_acquisition,
                  route_fn=route_query, registry_cls=Registry, now=time.time, gate_answer_fn=generate_answer,
                  base_gate=check_registration_gate, cell_offset: int = 0, n_cells: int = 8) -> dict:
    r: dict = {"rep": rep, "stages": {}, "gap_check": {}}
    registry = registry_cls(cards_dir=out / "cards" / f"r{rep}")
    seeds = {s: ep86.seeds_for(s, rep) for s in SKILLS}
    probes = {s: ep86.probes_for(s, rep, seeds[s]) for s in SKILLS}
    probe_queries = {p.query for s in SKILLS for p in probes[s]}  # same exclusion as Ep88/Ep89, so O20 is identical

    organ = route_fn(probes["date_format"][0].query, registry, core)
    r["gap_check"] = {"empty_registry_unknown": organ.organ is None, "stage": organ.stage}

    def learn(skill: str, idx: int) -> None:
        name = f"{skill}_r{rep}_learn"
        progress.start_cell(name, cell_offset + idx, n_cells)
        lg = logger_for(name)
        t = now()
        stage: dict = {"seeds": [[e.query, e.answer] for e in seeds[skill]], "rounds": [], "pool": [], "descriptions": [],
                       "seed_values": [v for e in seeds[skill] for v in an.parse_config_query(e.query).values()]
                       if skill == "config_format" else []}
        gate_fn = make_diag_gate(skill, rep, {e.query for e in seeds[skill]} | probe_queries, stage["rounds"],
                                 lambda: stage["pool"], base_gate=base_gate, answer_fn=gate_answer_fn)
        undo = instrument_amplify(core, stage["pool"])
        core.amplify_diversity = None
        try:
            res = acquire_fn(core, registry, seeds[skill], skill, ep86.TRAIN_CONFIG,
                             checkpoints_root=out / "organs" / name, device=device, logger=lg,
                             hard_max_epochs=ep86.HARD_MAX_EPOCHS, gate_fn=gate_fn,
                             describe_fn=make_describe_fn(stage["descriptions"], logger=lg))
            stage["registered"] = bool(res.registered)
            stage["acq"] = {"status": "done", "reason": res.reason, "mode": res.amplify_mode,
                            "seed_accuracy": res.gate.seed_accuracy if res.gate else None,
                            "val_accuracy": res.gate.val_accuracy if res.gate else None}
        except base.CellTimeout as exc:
            stage["registered"], stage["acq"] = False, {"status": "timeout", "reason": str(exc)}
        except Exception as exc:  # noqa: BLE001
            stage["registered"] = False
            stage["acq"] = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-2500:]}
        finally:
            undo()
        stage["acq"]["seconds"] = round(now() - t, 1)
        r["stages"][skill] = stage
        progress.deadline = None
        progress.end_cell({"cell": name, **{k: v for k, v in stage["acq"].items() if k != "traceback"}})

    learn("date_format", 1)
    learn("config_format", 2)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep90_valuediag")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = ACQ_CAP_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"replicates": [], "started_at": t0, "acq_cap_s": ACQ_CAP_S}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        device = "cuda" if str(core.device).startswith("cuda") else "cpu"
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        n_cells = len(REPLICATES) * len(SKILLS)
        for k, rep in enumerate(REPLICATES):
            if time.time() - t0 > SESSION_DEADLINE_S:
                results["replicates"].append({"rep": rep, "status": "not_run", "reason": "session deadline"})
                continue
            tj = time.time()
            try:
                r = run_replicate(rep, core, out, progress, lambda n: base.ProgressLogger(n, out / "sessions", progress),
                                  device, cell_offset=k * len(SKILLS), n_cells=n_cells)
                r["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                r = {"rep": rep, "status": "error", "error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            r["seconds"] = round(time.time() - tj, 1)
            results["replicates"].append(r)
            results_path.write_text(json.dumps(results))
            print(f"[ep90] replicate r{rep}: status={r['status']} "
                  f"stages={ {s: (v['registered'], len(v['rounds'])) for s, v in r.get('stages', {}).items()} } "
                  f"{r['seconds']}s", flush=True)
    results["summary"] = {"replicates_done": sum(1 for r in results["replicates"] if r.get("status") == "done"),
                          "note": "analysis is run separately: scripts/lifecycle_ep90_analyze.py"}
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results))
    progress.update("all replicates done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
