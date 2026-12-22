"""Ep116 offline gate: the case stage in the company-task run, whole, on CPU (zero-shot, then each task through the case stage,
learned, certified and audited), with the REAL lifecycle (label review, experiment loop with real trials, trainer, card tool,
check stage), the SIMULATED user of organism/eval/simulated_user.py and a scripted core in the place of the 7B (Ep115's gate
core plus scripted replies to the stage's prompts). The registration gate is stubbed to pass and the organs' answers are the
task's answers, as in Ep115's gate. It checks that the stage runs first, that what it gives is what the rest uses (worked
examples, inputs the core wrote, kept-back answers kept out of labelling and training), that the guide reaches the stage's prompts,
and that the analysis scores the run. It says nothing about any core.

Scripted replies. Stage, swap: draft three cases (a request, scope refusal, malformed refusal), place the first examples, ask for
an example of every case, 20 real inputs, 4 answers kept back, 300 inputs written by the core, READY. Stage, stamp: an example of
case 1, then STOP (the core refuses the task at the stage). The core then goes back to the asks twice for swap: from the first
label review (one more example of case 1, 10 real inputs, 3 answers kept back, READY) and from the experiment loop (20 more
written inputs, READY). Everything else after the stage is Ep115's script.

    python scripts/ep116_cpu_e2e.py --out <scratch dir>
"""
from __future__ import annotations

import argparse
import json
import random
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
import ep115_cpu_e2e as e115  # noqa: E402
import lifecycle_ep115_analyze as an115  # noqa: E402
import lifecycle_ep116_run as k116  # noqa: E402
from organism.eval import company_tasks as ct  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop import decide as dc  # noqa: E402
from organism.loop import knowledge  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep99_driver import fake_probe  # noqa: E402

LEARN = {n: e104.TASKS[n] for n in ("swap", "stamp")}
STAGE_ASKS = {"swap": ["CASE 1", "CASE 2", "CASE 3", "INPUTS 20", "ANSWER 4", "WRITE 300", "READY",
                       "CASE 1", "INPUTS 10", "ANSWER 3", "READY",        # the return from the label review
                       "WRITE 20", "READY"],                              # the return from the experiment loop
              "stamp": ["STOP"]}
DRAFT = {"swap": "CATEGORY Requests\nCELL a swap pair request\nCATEGORY Refusals\nCELL a request that is out of scope\n"
                 "CELL a malformed request",
         "stamp": "CATEGORY Requests\nCELL a stamp item request\nCATEGORY Refusals\nCELL a request that is out of scope"}
WANTED = {
    "cases": ("Ask for the cases first", "Too hard? Say so"),
    "case_ask": ("Keep asking until the case list is closed", "The closing rule, as it stands"),
    "write_inputs": ("Make varied inputs", "Write 20 different new inputs"),
    "label_review": ("Label by reading", "equals every one of n kept-back answers", "limits of the label review: actions left",
                     "go back to asking the user", "full trainings of this task"),
    "case_ask": ("Keep asking until the case list is closed", "The closing rule, as it stands", "Limits: asks left",
                 "What the later step measured"),
    "loop_action": ("Volume, size and settings", "1M parameters was enough", "ASK = go back to asking the user"),
}


class Core(e115.Core):
    """Ep115's scripted core, plus the stage."""

    def __init__(self):
        super().__init__()
        self.asks = {n: list(v) for n, v in STAGE_ASKS.items()}
        self.stage_prompts: list = []
        self.n_written = 0
        self.came_back = 0
        self.plan["swap"] = ["ASK"] + self.plan["swap"]

    @staticmethod
    def _skill(prompt: str) -> str:
        return "swap" if "Swap pair" in prompt else "stamp"

    def _task_prompt(self, prompt: str) -> bool:
        return ("Write the checklist of this task's cases" in prompt or "For each input write the numbers of the cases" in prompt
                or "which ask do you make next" in prompt or "Write 20 different new inputs" in prompt
                or re.search(r"Write \d+ different new inputs", prompt) is not None)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if self._task_prompt(prompt):
            self.stage_prompts.append(prompt)
            if prompt.rstrip().endswith(dc.REASON_REQUEST):
                return "I read the examples and decide what is missing."
            skill = "stamp" if "Stamp item" in prompt else "swap"
            if "Write the checklist of this task's cases" in prompt:
                return DRAFT[skill]
            if "For each input write the numbers of the cases" in prompt:
                n = len(re.findall(r"^\d+: ", prompt.split("Real inputs the user gave")[1], re.MULTILINE))
                return "\n".join(f"{i}: 1" for i in range(1, n + 1))
            if "which ask do you make next" in prompt:
                return self.asks[skill].pop(0) if self.asks[skill] else "STOP"
            m = re.search(r"Write (\d+) different new inputs", prompt)       # the core writes inputs
            k = int(m.group(1))
            rng = random.Random(f"written:{self.n_written}")
            self.n_written += 1
            if "swap" in prompt.lower().split("belong to this case")[1][:80]:
                return "\n".join(f"Swap pair {e104._word(rng)} {e104._word(rng)}" for _ in range(k))
            return "\n".join(f"Stamp item {rng.randint(10000, 99999)}" for _ in range(k))
        if (not self.came_back and prompt.startswith("You are responsible for the training data")
                and not prompt.rstrip().endswith(dc.REASON_REQUEST) and "Before choosing" not in prompt):
            base = prompt.split("\nYour reasoning about this decision:\n")[0]
            option = [x for x in base.splitlines() if re.match(r"[A-L]: go back to asking the user", x)]
            if option and "swap pair" in base.lower():
                self.came_back = 1
                return option[0][0]
        return super().generate(prompt, temperature, max_new_tokens)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    k116.configure(order=list(LEARN))
    cl.MAX_TRAIN_WALL_CLOCK_S = 45
    core = Core()
    core.review_prompts = []
    k116.k115.count_calls(core)
    ledger = k116.k115.LocalLedger(1e9, 0.0, out / "ledger.json")
    results: dict = {"mode": "measured", "ids": [], "weights_verified_after": True}
    save = lambda: (out / "results.json").write_text(json.dumps(results, default=str))  # noqa: E731
    k116.k108.session(core, ledger, out, e115.TimedProgress(), lambda n: SessionLogger(n, sessions_dir=out / "sessions"), "cpu",
                      results, save, tasks=LEARN, order=list(LEARN), hard_end_s=10 * 3600, probe_fn=fake_probe,
                      base_gate=e107.passing_gate, gate_answer_fn=lambda model, tokenizer, q, device: e104.truth(q),
                      answer_fn=e107.FakeOrganAnswer())
    ct.TASKS.update(LEARN)          # the analysis reads the kinds from the company tasks' table; this gate's tasks are made up
    results["summary"] = an115.summarize(results, out / "sessions")
    save()
    knowledge.activate_guide(False)
    j, s = results["ids"][0], results["summary"]
    rows = {r["task"]: r["outcome"] for r in s["runs"]}
    print("rows", rows, "verdicts", json.dumps(s["verdicts"], default=str))
    good = j.get("status") == "done" and not s["leaks"]
    swap, stamp = j["stages"]["swap"], j["stages"]["stamp"]
    cs, cs2 = swap["case_stage"], stamp["case_stage"]
    print("swap stage", {k: cs[k] for k in ("simulated", "items_asked", "seeds", "real_inputs", "written", "kept_back", "refusal_inputs", "first_examples")})
    print("swap history", *cs["history"], sep="\n  ")
    print("stamp stage", cs2["declined"], cs2["history"])
    checks = {
        "swap and stamp scored": rows == {"swap": "WORKING", "stamp": "REFUSED"},
        "the stage ran first, with a simulated user": cs["simulated"] and "simulated user" in cs["user"],
        "items asked counted (examples, real inputs and answers, of the stage and the returns)":
            cs["items_asked"] == (2 + 20 + 4) + (1 + 10 + 3),
        "the core went back from the label review and from the loop": [r["from"] for r in cs["returns"]]
            == ["the label review", "the experiment loop"] and cs["later_asks_left"] == 10 - 6,
        "the new example, inputs and kept-back answers arrived": len(cs["returns"][0]["new_examples"]) == 1
            and 0 < cs["returns"][0]["new_inputs"] <= 10 and len(cs["returns"][0]["new_kept_back"]) == 3
            and cs["returns"][1]["new_inputs"] == 20,
        "worked examples are the user's 3 first examples (cases 2 and 3 are refusals: no output)": cs["seeds"] == 4 and len(swap["seeds"]) == 3,
        "the core wrote inputs": cs["written"] == 320,
        "answers kept back": cs["kept_back"] == 7 and (swap["label_review"].get("holdout_checks") or [{}])[0].get("n") == 4,
        "refusal requests recorded, not trained on": cs["refusal_inputs"] == 2 and not any("out of scope" in q for q, _a in swap["seeds"]),
        "stamp refused at the stage": cs2["declined"] and stamp["acq"]["reason"].startswith("declined at the case stage")
        and not stamp["registered"],
        "gate unchanged": cs["gate"] == {"user_val": 30, "gate_eval": 30, "gate_includes_kept_back": False},
    }
    labelled = {row[0] for call in swap["supply"] for row in call.get("labeled", [])}
    kept_back = set(cs["kept_back_queries"])
    checks["the user's kept-back answers never labelled"] = len(kept_back) == 7 and not (kept_back & labelled)
    checks["...nor in the training pool or the worked examples"] = not (kept_back & {e[0] for call in swap["pool"] for e in call["examples"]}) and not (
        kept_back & {x[0] for x in swap["seeds"]})
    seen: dict = {}
    for p in (out / "sessions").rglob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") in ("core_decision", "case_stage") and rec.get("prompt"):
                seen.setdefault(rec.get("kind"), []).append(rec["prompt"])
    seen["write_inputs"] = [p for p in core.stage_prompts if "different new inputs" in p]
    for kind, wanted in WANTED.items():
        text = "\n".join(seen.get(kind, []))
        for w in wanted:
            checks[f"{kind} carries {w!r}"] = w in text
    checks["the core is told the new example is a worked and training example"] = any(
        "examples the user gave when you went back to ask: 1" in p for p in seen.get("label_review", []) + seen.get("loop_action", []))
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
        good &= bool(ok)
    print("model calls counted:", core.call_count)
    print("offline gate:", "PASS" if good else "FAIL", f"{time.time() - t0:.0f}s")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
