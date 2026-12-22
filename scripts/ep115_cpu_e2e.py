"""Ep115 offline gate: the measured program of scripts/lifecycle_ep115_run.py on CPU, whole (zero-shot, then each task learned,
certified and audited), with the REAL lifecycle (label review, the experiment loop with real trials and the score-against-
volume tool, trainer, card tool, check stage) and a scripted core in the place of the 7B (Ep107's gate core). The registration
gate is stubbed to pass and the organs' answers are the task's answers, because CPU organs are not trained far enough: this
checks that every stage runs, that the knowledge, the independent check, the costs and the new action reach the core's prompts
and work, and that the analysis scores the run. Nothing here says anything about any core.

Scripted actions. Label review: swap keeps answers back once, then trains. Loop: swap: TRY, CURVE 1, TRAIN 1; stamp: MORE 40,
TRY, CHECK, STOP.

    python scripts/ep115_cpu_e2e.py --out <scratch dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

import ep104_cpu_e2e as e104  # noqa: E402
import ep107_cpu_e2e as e107  # noqa: E402
import lifecycle_ep115_analyze as an115  # noqa: E402
import lifecycle_ep115_run as k115  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop import knowledge  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep99_driver import fake_probe  # noqa: E402

LEARN = {n: e104.TASKS[n] for n in ("swap", "stamp")}
WANTED = {
    "label_review": ("General knowledge about labelling", "keep them back", "observed cost of the labelling passes",
                     "time for this task: 60 minutes in all"),
    "loop_action": ("Costs, as observed", "what a full training costs", "General knowledge about training data",
                    "CURVE <recipe number>", "time kept for training in full and what follows"),
    "data_amount": ("General knowledge about training data",),
}


class Core(e107.Core):
    ACTIONS = {"swap": ["TRY\nlayers=1 width=32 heads=2 recur=1", "CURVE 1", "TRAIN 1"],
               "stamp": ["MORE 40", "TRY", "CHECK", "STOP"]}

    def __init__(self):
        super().__init__()
        self.kept_back = 0

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if prompt.startswith("You are responsible for the training data") and "Before choosing" not in prompt \
                and not prompt.rstrip().endswith(e107.dc.REASON_REQUEST):
            base = prompt.split("\nYour reasoning about this decision:\n")[0]
            options = [x for x in base.splitlines() if re.match(r"[A-J]: ", x)]
            self.review_prompts.append(prompt)
            if "keep them back" in base and self.kept_back == 0 and "swap pair" in base.lower():
                self.kept_back = 1
                return next(x[0] for x in options if "keep them back" in x)
            return next(x[0] for x in options if "train on these labels" in x)
        return super().generate(prompt, temperature, max_new_tokens)


class TimedProgress:
    """The fake progress with the cell deadline the real one sets."""

    deadline = None
    cell_t0 = 0.0

    def start_cell(self, *a):
        self.cell_t0 = time.time()
        self.deadline = self.cell_t0 + k115.TASK_TIME_S

    def end_cell(self, *a):
        self.deadline = None

    def update(self, *a, **k):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    k115.configure()
    cl.MAX_TRAIN_WALL_CLOCK_S = 45
    core = Core()
    core.review_prompts = []
    k115.count_calls(core)
    core.generate_many = core.generate_many   # counted
    ledger = k115.LocalLedger(1e9, 0.0, out / "ledger.json")
    results: dict = {"mode": "measured", "ids": [], "weights_verified_after": True}
    save = lambda: (out / "results.json").write_text(json.dumps(results, default=str))  # noqa: E731
    k115.k108.session(core, ledger, out, TimedProgress(), lambda n: SessionLogger(n, sessions_dir=out / "sessions"), "cpu",
                      results, save, tasks=LEARN, order=list(LEARN), hard_end_s=10 * 3600, probe_fn=fake_probe,
                      base_gate=e107.passing_gate, gate_answer_fn=lambda model, tokenizer, q, device: e104.truth(q),
                      answer_fn=e107.FakeOrganAnswer())
    results["summary"] = an115.summarize(results, out / "sessions")
    save()
    knowledge.ACTIVE = False
    j, s = results["ids"][0], results["summary"]
    rows = {r["task"]: r["outcome"] for r in s["runs"]}
    seen: dict = {}
    for p in (out / "sessions").rglob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "core_decision" and rec.get("prompt"):
                seen.setdefault(rec.get("kind"), []).append(rec["prompt"])
    print("per task", json.dumps(s["per_task"], default=str)[:1500])
    print("rows", rows, "verdicts", json.dumps(s["verdicts"], default=str))
    for n, st in j["stages"].items():
        print(n, "acq", st.get("acq"), "registered", st.get("registered"), "error", st.get("run_error"),
              "actions", [r.get("actions") for r in st.get("recipes") or []],
              "holdout", (st.get("label_review") or {}).get("holdout_checks"))
    good = j.get("status") == "done" and rows == {"swap": "WORKING", "stamp": "REFUSED"} and not s["leaks"]
    for kind, wanted in WANTED.items():
        text = "\n".join(seen.get(kind, []))
        for w in wanted:
            ok = w in text
            good &= ok
            print(f"{kind}: {w!r}: {'seen' if ok else 'MISSING'}")
    good &= not any("General knowledge" in p for kind, ps in seen.items() if kind not in WANTED and kind not in
                    ("user_check", "holdout_amount", "remediation", "loop_propose") for p in ps)
    swap = j["stages"]["swap"]
    good &= [r.get("actions") for r in swap.get("recipes") or []] == [["TRY", "CURVE 1", "TRAIN 1"]]
    good &= bool((swap.get("label_review") or {}).get("holdout_checks")) and "holdout_amount" in seen
    good &= any("score against data volume, recipe 1" in p for p in seen.get("loop_action", []))
    good &= core.call_count > 0
    print("model calls counted:", core.call_count)
    print("offline gate:", "PASS" if good else "FAIL", f"{time.time() - t0:.0f}s")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
