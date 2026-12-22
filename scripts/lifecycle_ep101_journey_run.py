"""Episode 101: Ep100's lifecycle with the Ep101 check-stage tools (each check choice shown against the user's two
requirements on the core's own test data, a floor table, further should-refuse requests on demand, served counts next to
the bars) and a trainer seed that differs between a task's trainings, on tasks never used before (pre-registered in
ep101_check_evidence_prereg_DRAFT.md). One process, one hash-verified Qwen2.5-7B-Instruct on vLLM.

The session, probe, driver and zero-shot are Ep100's (scripts/lifecycle_ep100_journey_run.py); `configure()` gives them
this episode's ids and random streams. Analysis: scripts/lifecycle_ep101_analyze.py.

    python scripts/lifecycle_ep101_journey_run.py --out runs/lifecycle_ep101_journey
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core.core_config import verified_core  # noqa: E402
from organism.loop import core_decided as cd  # noqa: E402
from organism.loop.check_evidence import ProjectedCheckTool, score_text  # noqa: E402
from organism.loop.core_owned import REFUSAL_CHECK_TEMPLATES, build_check_set, build_refusals  # noqa: E402
from organism.loop.core_owned import make_core_owned_register  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep101_analyze as an101  # noqa: E402

EP = "ep101"
IDS = [210, 211]  # fresh: unused by earlier episodes
PROBE_ID = 399    # throwaway tasks only

register101 = functools.partial(make_core_owned_register, check_tool_cls=ProjectedCheckTool, score_text=score_text)


def configure(module=m100) -> None:
    """Ep100's session code with this episode's ids and random-stream tag."""
    module.EP, module.PROBE_ID = EP, PROBE_ID


def load_tasks() -> tuple[dict, dict, dict]:
    """(measured tasks, their orders, throwaway tasks)."""
    from organism.eval import ep101_tasks as t

    return t.TASKS, t.ORDERS, t.PROBE_TASKS


class Run(m100.Run):
    def __init__(self, *args, **kw):
        kw.setdefault("register_factory", register101)
        super().__init__(*args, **kw)

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        return {**super().acquire_extras(skill, d, stage, supply), "vary_seed": True}


def direct_probe(core, task, out: Path, progress, logger, device: str, register_factory=register101,
                 **kw) -> list[dict]:
    """Ep100's direct probe with this episode's check tool, then the new action called directly: the tool is started on
    a stand-in organ (a floor decision over the new evidence) and the core is asked for further should-refuse requests."""
    results = m100.direct_probe(core, task, out, progress, logger, device, register_factory=register_factory, **kw)
    rec = {"task": task.name, "interface": "more_refusals", "ok": True}
    progress.update("probing interface", task=task.name, interface=rec["interface"], done=len(results))
    try:
        d = m100.blocks(m100.PROBE_ID, task)
        m100.ProbeOrgan.truth = {**d["truth"], **{e.query: e.answer for e in d["user_val"]}}
        organ = m100.ProbeOrgan()
        val = [(q, d["truth"][q]) for q in d["inputs"][100:140]]
        cs = build_check_set(organ, val, f"{task.name}:decoys")
        cs["refuse"] = build_refusals(core, organ, d["seeds"], logger=logger)["cases"]
        card = {"name": task.name, "description": "A throwaway card.", "example_queries": [d["seeds"][0].query],
                "io_format": "text to text"}
        decider = ep99.live_decider(m100.PROBE_ID, task.name, [])
        decider.attempts = m100.ATTEMPTS
        tool = ProjectedCheckTool(core, task.name, d["seeds"], card, cs, 0, {}, logger=logger, decider=decider,
                                  templates=REFUSAL_CHECK_TEMPLATES)
        tool.bind_organ(organ, d["seeds"])
        tool.start()
        added = tool.more_refusals()
        if not added:
            raise cd.NoDecision("more_refusals", tool.report["refusal_batches"][-1]["raw"])
        rec["value"] = f"{added} requests added"
    except base.CellTimeout:
        raise
    except Exception as exc:  # noqa: BLE001  (NoDecision included)
        rec.update(ok=False, error=repr(exc)[:500])
    return results + [rec]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep101_journey")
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
        m100.session(core, tasks, orders, probe_tasks, IDS, out, progress,
                     lambda n: base.ProgressLogger(n, out / "sessions", progress), device, results, save=save,
                     run_cls=Run, direct_fn=direct_probe)
    results["weights_verified_after"] = True
    results["summary"] = an101.summarize(results)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
