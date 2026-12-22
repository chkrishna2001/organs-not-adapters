"""Ep114 offline gate: Ep108's gate (scripts/ep108_cpu_e2e.py) under Ep114's configuration, the core behind it scripted.
It also checks that the facts about time and calls reach the core's prompts (the check stage included), that the label
review offers both ways of labelling, and that the run's time limit is the stated one.

    python scripts/ep114_cpu_e2e.py --out <scratch dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import ep108_cpu_e2e as e108  # noqa: E402
import lifecycle_ep108_run as k  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep114_run as k114  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402

WANTED = ("time for this task: 150 minutes in all", "model calls left for learning this skill",
          "model calls to label inputs", "by reading each input yourself")


class TimedProgress(e108.FakeProgress):
    """The fake progress with the cell deadline the real one sets."""

    def start_cell(self, *a):
        self.cell_t0 = time.time()
        self.deadline = self.cell_t0 + base.CELL_CAP_S


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    k114.configure()
    k114.k107.EP, k114.k107.LEARN_ID, k114.k107.PROBE_ID = k.EP, k.LEARN_ID, k.PROBE_ID
    k.configure()
    e108.FakeProgress = TimedProgress
    good = ep99.SKILL_BUDGET_S == ep99.LEARN_CAP_S == k114.TASK_TIME_S
    print("stated time equals enforced time:", good)
    results, stats = e108.run(Path(args.out) / "full", k.LEARN_CALLS, False)
    j, s = results["ids"][0], results["summary"]
    rows = {r["task"]: r["outcome"] for r in s["runs"]}
    prompts = []
    for p in (Path(args.out) / "full" / "sessions").rglob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "core_decision" and rec.get("prompt"):
                prompts.append((rec.get("kind"), rec["prompt"]))
    text = "".join(p for _k, p in prompts)
    seen = {w: w in text for w in WANTED}
    bare = sorted({kind for kind, p in prompts if "time for this task" not in p})
    with_time = sorted({kind for kind, p in prompts if "time for this task" in p})
    print("rows", rows, "stats", stats)
    print("seen in prompts:", seen)
    print("decisions with the time line:", with_time)
    print("decisions without it:", bare)
    for n, st in j["stages"].items():
        print(n, "acq", st.get("acq"), "error", st.get("run_error"))
    good &= rows == {"swap": "WORKING", "stamp": "REFUSED"} and all(seen.values()) and not s["leaks"]
    good &= stats["failures"] == 0 and "data_menu" not in bare and "label_review" not in bare
    print("offline gate:", "PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
