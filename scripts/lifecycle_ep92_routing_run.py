"""Episode 92: which card-description strategy makes a skill routable? Routing only, no organ training (pre-registered in
ep92_routing_descriptions_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM; no hosted model.

Units: the nine skills in SKILL_GENERATORS x ids 120-123. For each unit the four strategies (organism.loop.description_strategies:
S0 production, S1 Ep88 self-check, S2 verbatim-wording prompt, S3 template appended) write a description from the same 5
seeds; each card is scored with the exact production match path (`match_raw`) on 20 fresh in-skill probes (P) and 21
negatives (N: 2 probes from each of the other 8 skills + the 5 out-of-scope queries), identical for all strategies.
Analysis: scripts/lifecycle_ep92_analyze.py.

    python scripts/lifecycle_ep92_routing_run.py --out runs/lifecycle_ep92_routing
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
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.loop.card_selfcheck import IO_FORMAT  # noqa: E402
from organism.loop.description_strategies import STRATEGIES, write_description  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402  (Progress, install_hooks, heartbeat)
import lifecycle_ep86_e2e_run as ep86  # noqa: E402  (seeds_for, OUT_OF_SCOPE)
import lifecycle_ep92_analyze as an92  # noqa: E402
from lifecycle_ep87_diag_run import match_raw  # noqa: E402

SKILLS = list(SKILL_GENERATORS)
IDS = [120, 121, 122, 123]  # fresh: none of 0-2, 10-17, 20-31, 40-43, 50-53, 60-63, 70-73, 80-83, 90-93, 100-103, 110-113, 900
N_PROBES = 20
NEG_PER_OTHER_SKILL = 2
UNIT_CAP_S = 20 * 60
SESSION_DEADLINE_S = 2 * 3600  # units not started by then are not run and not replaced


def probes_for(skill: str, id_: int, seeds: list[Example], n: int = N_PROBES) -> list[Example]:
    """Fresh (query, answer) pairs, never equal to a seed query, distinct from each other."""
    rng = random.Random(f"{id_}:{skill}:probe92")
    taken = {e.query for e in seeds}
    out: list[Example] = []
    for q, a in SKILL_GENERATORS[skill](n * 8, rng):
        if q not in taken:
            taken.add(q)
            out.append(Example(q, a))
        if len(out) == n:
            break
    assert len(out) == n, (skill, id_)
    return out


def eval_sets(skill: str, id_: int, seeds_by_skill: dict) -> tuple[list[str], list[str]]:
    p = [e.query for e in probes_for(skill, id_, seeds_by_skill[skill])]
    n: list[str] = []
    for other in SKILLS:
        if other != skill:
            n += [e.query for e in probes_for(other, id_, seeds_by_skill[other])[:NEG_PER_OTHER_SKILL]]
    return p, n + list(ep86.OUT_OF_SCOPE)


def card_for(skill: str, description: str, seeds: list[Example]) -> dict:
    return {"name": skill, "description": description, "example_queries": [e.query for e in seeds[:3]],
            "io_format": IO_FORMAT}


def run_unit(skill: str, id_: int, core, progress, raw_fn=match_raw, write_fn=write_description, now=time.time) -> dict:
    seeds_by_skill = {s: ep86.seeds_for(s, id_) for s in SKILLS}
    seeds = seeds_by_skill[skill]
    P, N = eval_sets(skill, id_, seeds_by_skill)
    unit: dict = {"skill": skill, "id": id_, "seeds": [[e.query, e.answer] for e in seeds], "n_P": len(P), "n_N": len(N),
                  "strategies": {}}
    for strat in STRATEGIES:
        t = now()
        try:
            description, report = write_fn(strat, core, seeds, skill)
            card = card_for(skill, description, seeds)
            p_rows = [(q, raw_fn(core, q, card)) for q in P]
            n_rows = [(q, raw_fn(core, q, card)) for q in N]
            unit["strategies"][strat] = {
                "description": description, "report": report,
                "recall": sum(1 for _q, r in p_rows if r["yes"]), "false_yes": sum(1 for _q, r in n_rows if r["yes"]),
                "P": [[q, r["raw"], r["yes"]] for q, r in p_rows], "N": [[q, r["raw"], r["yes"]] for q, r in n_rows],
                "seconds": round(now() - t, 1)}
        except Exception as exc:  # noqa: BLE001  (recorded, not routable, not replaced)
            unit["strategies"][strat] = {"error": repr(exc), "traceback": traceback.format_exc()[-1500:],
                                         "seconds": round(now() - t, 1)}
    unit["status"] = "done"
    return unit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep92_routing")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    base.CELL_CAP_S = UNIT_CAP_S
    progress = base.Progress(out)
    stop_hb = threading.Event()
    threading.Thread(target=base.heartbeat, args=(progress, stop_hb), daemon=True).start()
    t0 = time.time()
    results: dict = {"units": [], "started_at": t0, "ids": IDS, "skills": SKILLS}
    run_log = SessionLogger("run", sessions_dir=out / "sessions")
    progress.update("loading + verifying core", force=True)

    with verified_core(log=run_log.log) as core:
        base.install_hooks(core, progress)
        results["core"] = {"model": core.model_name, "device": core.device, "weight_hash": core.weight_hash,
                           "parallel_batches": getattr(core, "parallel_batches", None)}
        total = len(IDS) * len(SKILLS)
        k = 0
        for id_ in IDS:
            for skill in SKILLS:
                k += 1
                if time.time() - t0 > SESSION_DEADLINE_S:
                    results["units"].append({"skill": skill, "id": id_, "status": "not_run", "reason": "session deadline"})
                    continue
                progress.start_cell(f"{skill}_id{id_}", k, total)
                try:
                    u = run_unit(skill, id_, core, progress)
                except Exception as exc:  # noqa: BLE001
                    u = {"skill": skill, "id": id_, "status": "error", "error": repr(exc),
                         "traceback": traceback.format_exc()[-2500:]}
                progress.deadline = None
                results["units"].append(u)
                results_path.write_text(json.dumps(results))
                progress.end_cell({"cell": f"{skill}_id{id_}", "status": u["status"],
                                   **{s: (c.get("recall"), c.get("false_yes")) for s, c in u.get("strategies", {}).items()}})
                print(f"[ep92] unit {skill} id{id_}: " + " ".join(
                    f"{s}={c.get('recall', 'ERR')}/{c.get('false_yes', '-')}" for s, c in u.get("strategies", {}).items()),
                    flush=True)
    results["summary"] = an92.summarize(results["units"])
    results["finished_at"] = time.time()
    results["weights_verified_after"] = True
    results_path.write_text(json.dumps(results))
    progress.update("all units done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
