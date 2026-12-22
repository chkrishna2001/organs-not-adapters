"""The paper's controls (docs/plans/prereg-controls.md): A direct answer by the frozen core, B fixed pipeline. CONTROLS, never progress.

    python scripts/controls_run.py --out runs/controls --runs facility_queue:r1,visitor_pass:r1 --controls B,A      # on the GPU kernel
    python scripts/controls_run.py --out /tmp/c --runs facility_queue:r1 --smoke                                    # offline: fake core, short training, CPU

B runs first (plain torch, no core in memory), then A (the 7B on vLLM). Results are saved after every run.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from organism.agent import controls  # noqa: E402


class FakeCore:
    """Offline smoke only: answers REFUSE to everything. Proves the plumbing, says nothing about a model."""

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=256):
        return ["REFUSE"] * len(prompts)

    def count_tokens(self, text):
        return len(text) // 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", required=True, help="task:seed,task:seed,... (the seed string the evidence run uses for that task)")
    ap.add_argument("--controls", default="B,A")
    ap.add_argument("--tasks-module", default="organism.eval.agent_dev_tasks")
    ap.add_argument("--b-train-seeds", default="0,1,2", help="train.py --seed values; the first one is the registered B, the others only show its spread")
    ap.add_argument("--context-tokens", type=int, default=32768)
    ap.add_argument("--smoke", action="store_true", help="offline: fake core, 3 epochs of 1M parameters, CPU. Never a result.")
    args = ap.parse_args()
    mod = importlib.import_module(args.tasks_module)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [r.split(":") for r in args.runs.split(",")]
    results = {"CONTROLS_NOT_PROGRESS": True, "USER_IS_SIMULATED": True, "smoke": args.smoke, "runs": runs, "rows": [],
               "started_at": time.time()}

    def save() -> None:
        (out / "results.json").write_text(json.dumps(results, default=str), encoding="utf-8")

    log = lambda s: print(s, flush=True)  # noqa: E731
    if "B" in args.controls:
        import torch
        device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
        extra = ("--epochs", "3", "--params", "1000000") if args.smoke else ()
        for name, seed in runs:
            for ts in [int(x) for x in args.b_train_seeds.split(",")][: 1 if args.smoke else None]:
                with tempfile.TemporaryDirectory() as tmp:
                    row, organ = controls.run_fixed(mod.TASKS[name], seed, Path(tmp), device, ts, extra, log)
                if organ:
                    kept = out / "B" / f"{name}_{seed}_ts{ts}"
                    kept.mkdir(parents=True, exist_ok=True)
                    (kept / "organ.pt").write_bytes(organ)
                results["rows"].append(row)
                save()
                log(f"[progress] RESULT B {name}/{seed}/ts{ts}: " + (row.get("error") or
                    f"given-examples {row['first_right']}/{row['first_n']}, new {row['correct_right']}/{row['correct_n']}, refused {row['refused']}/{row['refuse_n']}, passed={row['passed']}"))
    if "A" in args.controls:
        if args.smoke:
            core, ctx = FakeCore(), 8000
            ctxmgr = None
        else:
            from organism.agent.core_api import ChatCore
            from organism.core.core_config import verified_core
            import os
            ctxmgr = verified_core(os.environ.get("ORGANISM_CORE_MODEL"))
            core, ctx = ChatCore(ctxmgr.__enter__()), args.context_tokens
        try:
            for name, seed in runs:
                row, outputs = controls.run_direct(core, mod.TASKS[name], mod.DESCRIPTIONS[name], seed, ctx, log)
                (out / "A").mkdir(exist_ok=True)
                (out / "A" / f"{name}_{seed}.json").write_text(json.dumps(outputs), encoding="utf-8")
                results["rows"].append(row)
                save()
                log(f"[progress] RESULT A {name}/{seed}: given-examples-outside {row['first_outside_right']}/{row['first_outside_n']}, "
                    f"new {row['correct_right']}/{row['correct_n']}, refused {row['refused']}/{row['refuse_n']}, passed={row['passed']}")
        finally:
            if ctxmgr is not None:
                results["core"] = {"model": core.core.model_name, "weight_hash": core.core.weight_hash}
                ctxmgr.__exit__(None, None, None)
    results["finished_at"] = time.time()
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
