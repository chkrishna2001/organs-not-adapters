"""Episode 102: Ep101's lifecycle with the Ep102 check stage (a fixed unfitted answer signal stored unrounded, a
selection function the core writes over its own test data, and further training with should-refuse requests the core
writes) on tasks never used before (pre-registered in ep102_setting_tool_prereg_DRAFT.md). One process, one hash-verified
Qwen2.5-7B-Instruct on vLLM.

The session, driver and zero-shot are Ep100's (scripts/lifecycle_ep100_journey_run.py); `configure()` gives them this
episode's ids, random streams and start deadline. Analysis: scripts/lifecycle_ep102_analyze.py.

    python scripts/lifecycle_ep102_journey_run.py --out runs/lifecycle_ep102_journey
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
from organism.loop.check_evidence import score_text  # noqa: E402
from organism.loop.core_owned import REFUSAL_CHECK_TEMPLATES, build_check_set, build_refusals  # noqa: E402
from organism.loop.core_owned import make_core_owned_register  # noqa: E402
from organism.loop.orchestrator import answer_with_organ  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.loop.setting_tool import SettingTool  # noqa: E402
from organism.organs.doubt_organ import DoubtOrgan, no_calibration  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep101_journey_run as m101  # noqa: E402
import lifecycle_ep102_analyze as an102  # noqa: E402

EP = "ep102"
IDS = [220, 221]  # fresh: unused by earlier episodes
PROBE_ID = 499    # throwaway tasks only
NO_NEW_RUN_AFTER_S = 8.5 * 3600  # from the start of the session: the kernel must end inside the free quota
PROGRAM_TRIES = 3  # probe only: selection functions the core may write before the interface counts as unusable

register102 = functools.partial(make_core_owned_register, check_tool_cls=SettingTool, score_text=score_text,
                                organ_cls=DoubtOrgan, calibrate_fn=no_calibration)


def configure(module=m100) -> None:
    """Ep100's session code with this episode's ids, random-stream tag and start deadline."""
    module.EP, module.PROBE_ID, module.NO_NEW_RUN_AFTER_S = EP, PROBE_ID, NO_NEW_RUN_AFTER_S


def load_tasks() -> tuple[dict, dict, dict]:
    """(measured tasks, their orders, throwaway tasks)."""
    from organism.eval import ep102_tasks as t

    return t.TASKS, t.ORDERS, t.PROBE_TASKS


def answer_doubt(query, card, organ_cache, core, device: str = "cpu", organ_cls=DoubtOrgan, **kw):
    """The production answer path, with the organ's unfitted signal."""
    if card.name not in organ_cache:
        organ_cache[card.name] = organ_cls(card.checkpoint, device=device)
    return answer_with_organ(query, card, organ_cache, core, device=device, **kw)


class Run(m101.Run):
    def __init__(self, *args, **kw):
        kw.setdefault("register_factory", register102)
        kw.setdefault("answer_fn", answer_doubt)
        super().__init__(*args, **kw)

    def ask(self, query: str, registry, cache: dict) -> dict:
        """As Ep99, with the signal stored unrounded."""
        r = self.route_fn(query, registry, self.core)
        rec = {"query": query, "routed_organ": r.organ, "stage": r.stage, "answer": None, "confidence": None,
               "verified": False}
        if r.organ is not None:
            a = self.answer_fn(query, registry.get(r.organ), cache, self.core, device=self.device)
            rec.update(answer=a.answer, confidence=a.confidence, verified=bool(a.verified))
        rec["answered"] = rec["routed_organ"] is not None and rec["verified"]
        return rec


class ProbeRetrainer:
    """Stands in for a further training in the direct probe: nothing is trained."""

    def __init__(self, seeds):
        self.train_examples, self.n_train = list(seeds), len(seeds)
        self.requests: list = []

    def left(self) -> int:
        return 1

    def evidence(self) -> str:
        return "previous rounds: none"

    def __call__(self, requests, declined) -> dict:
        self.requests = list(requests)
        return {"passed": False, "checkpoint": None, "seed_accuracy": 0.0, "val_accuracy": 0.0, "user_val_accuracy": 0.0}


def direct_probe(core, task, out: Path, progress, logger, device: str, register_factory=register102,
                 **kw) -> list[dict]:
    """Ep100's direct probe with this episode's check tool, then each new action called directly on a stand-in organ: a
    selection function that runs, further should-refuse test requests, and the amount and writing of should-refuse
    training requests."""
    results = m100.direct_probe(core, task, out, progress, logger, device, register_factory=register_factory, **kw)
    state: dict = {}

    def tool():
        if "tool" not in state:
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
            t = SettingTool(core, task.name, d["seeds"], card, cs, 0, {}, logger=logger, decider=decider,
                            templates=REFUSAL_CHECK_TEMPLATES)
            t.bind_organ(organ, d["seeds"])
            state["retrainer"] = ProbeRetrainer(d["seeds"])
            t.bind_training(state["retrainer"], val, "", lambda path: organ, d["inputs"][:20])
            t.start()
            state["tool"] = t
        return state["tool"]

    def program():
        t = tool()
        while all(p["runs"][-1]["error"] for p in t.programs):
            if len(t.programs) >= PROGRAM_TRIES:
                raise cd.NoDecision("setting_program", t.programs[-1]["runs"][-1]["error"])
            t.write_program()
        return f"{len(t.programs)} written, {len(t.picks)} settings returned"

    def refusals():
        added = tool().more_refusals()
        if not added:
            raise cd.NoDecision("more_refusals", tool().report["refusal_batches"][-1]["raw"])
        return f"{added} requests added"

    def declines():
        tool().retrain()
        record = tool().report["retrains"][-1]
        if not record["requests"]:
            raise cd.NoDecision("decline_requests", "no should-refuse training request was written")
        return f"asked {record['asked']}, written {record['requests']}"

    for name, fn in (("setting_program", program), ("more_refusals", refusals), ("decline_training", declines)):
        progress.update("probing interface", task=task.name, interface=name, done=len(results))
        rec = {"task": task.name, "interface": name, "ok": True}
        try:
            rec["value"] = fn()
        except base.CellTimeout:
            raise
        except Exception as exc:  # noqa: BLE001  (NoDecision included)
            rec.update(ok=False, error=repr(exc)[:500])
        results = results + [rec]
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lifecycle_ep102_journey")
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
    results["summary"] = an102.summarize(results)
    results["finished_at"] = time.time()
    save()
    progress.update("all stages done; core weights verified after the run", force=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
