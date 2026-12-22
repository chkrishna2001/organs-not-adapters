"""Ep107 offline gate: the measured program of scripts/lifecycle_ep107_run.py on CPU, whole (zero-shot, then each task
learned, certified and audited), with the REAL lifecycle (data tool, the experiment loop with real trials, trainer, card
tool, check stage), the REAL router embedder and production routing, and a scripted core in the place of the 7B. The
registration gate is stubbed to pass and the organs' answers are the task's answers, because CPU organs are not trained
far enough: this checks that every stage runs and that the analysis scores it, not that organs learn. Nothing here says
anything about any core.

The training guide is offered as in the measured run; the scripted core asks for section 2, or 8 when writing
should-refuse requests. Two made-up tasks (Ep104's gate). The scripted loop actions: swap: TRY (with recipe lines appended, as the real 7B wrote
them), TRAIN 1; stamp: MORE 40, TRY, CHECK, STOP.

    python scripts/ep107_cpu_e2e.py --out <scratch dir>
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
import lifecycle_ep107_analyze as an107  # noqa: E402
import lifecycle_ep107_run as k  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop import decide as dc  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402
from organism.loop.orchestrator import OrganAnswer  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress  # noqa: E402
from organism.tests.test_ep99_driver import fake_probe  # noqa: E402

LEARN = {n: e104.TASKS[n] for n in ("swap", "stamp")}
ANY = "|".join(p.replace("(", "(?:") for p, _a in e104.TRUTH.values())
RECIPE = "RECIPE layers=1 width=32 heads=2 recur=1 lr=0.003 epochs=2 batch=32 wd=0.01"


class Core(e104.ScriptedCore):
    ACTIONS = {"swap": ["TRY\nlayers=1 width=32 heads=2 recur=1", "TRAIN 1"],
            "stamp": ["MORE 40", "TRY", "CHECK", "STOP"]}

    def __init__(self):
        super().__init__()
        self.plan = {n: list(v) for n, v in self.ACTIONS.items()}
        self.loop_prompts: list = []
        self.unhandled: list = []
        self.consulted = self.guided = 0

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if "Reply with the numbers of the sections you want" in prompt:
            self.consulted += 1
            return "8" if "should be refused. To test this" in prompt or "further requests that should be refused" in prompt else "2"
        self.guided += "From the training guide (the sections you asked to read" in prompt
        if prompt.startswith("From the training guide"):  # sections put before a writing prompt
            prompt = prompt[prompt.index("A new small specialist model"):]
        if "You design the recipe of a new small neural network" in prompt:
            self.loop_prompts.append(prompt)
            if dc.REASON_REQUEST in prompt:
                return "I reason about the task and the machine."
            skill = next(s for s in e104.HEADS if e104.HEADS[s] in prompt)
            if "what do you do next?" in prompt:
                return self.plan[skill].pop(0) if self.plan[skill] else "STOP"
            if "which recipes do you want to try now" in prompt:
                return f"SECONDS 10\n{RECIPE}"
            self.unhandled.append(prompt)
            return "?"
        if "labelling inputs that the user supplied" in prompt:
            return "300"
        if prompt.startswith(prompts.AMPLIFY_CHECK_SYSTEM_PROMPT[:50]):
            return e104.truth(re.findall(ANY, prompt)[-1])
        if "Keep your choice or change it." in prompt:
            if "Before choosing, write your reasoning" in prompt or prompt.rstrip().endswith(dc.REASON_REQUEST):
                return "thinking"
            return next(x[0] for x in re.findall(r"^[A-Z]: .*$", prompt, flags=re.M) if "keep this choice" in x)
        try:
            return super().generate(prompt, temperature, max_new_tokens)
        except AssertionError:
            self.unhandled.append(prompt)
            raise


class FakeOrganAnswer:
    def __call__(self, query, card, organ_cache, core, device="cpu", **_kw):
        mine = re.fullmatch(e104.TRUTH[card.name][0], query)
        return OrganAnswer(card.name, e104.truth(query) if mine else "UNKNOWN", 0.9 if mine else 0.1, bool(mine))


def passing_gate(model, tokenizer, seeds, val_examples, device):
    return GateResult(True, 1.0, 1.0, 0.9, 0.8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    k.configure()
    cl.MAX_TRAIN_WALL_CLOCK_S = 45

    class Progress(FakeProgress):
        last = 0.0

        def update(self, phase, force=False, **detail):
            if force or time.time() - self.last > 30:
                self.last = time.time()
                print(f"[e2e {time.time() - t0:6.0f}s] {phase} {detail}", flush=True)

    from organism.organs import trainer

    progress = Progress()
    trainer.PROGRESS_HOOK = lambda d: progress.update("training", epoch=d["epoch"], val_loss=round(d["val_loss"], 4))
    core = Core()
    results: dict = {"mode": "measured", "ids": [], "weights_verified_after": True}
    save = lambda: (out / "results.json").write_text(json.dumps(results, default=str))  # noqa: E731
    k.session(core, out, progress, lambda n: SessionLogger(n, sessions_dir=out / "sessions"), "cpu", results, save,
              tasks=LEARN, order=list(LEARN), hard_end_s=10 * 3600, probe_fn=fake_probe, base_gate=passing_gate,
              gate_answer_fn=lambda model, tokenizer, q, device: e104.truth(q), answer_fn=FakeOrganAnswer())
    results["summary"] = an107.summarize(results, out / "sessions")
    save()
    j = results["ids"][0]
    s = results["summary"]
    print("run", j.get("status"), j.get("error"), j.get("traceback"))
    for name, st in j.get("stages", {}).items():
        print(name, "acq", st.get("acq"), "registered", st.get("registered"), "certified",
              st.get("certification", {}).get("certified"), st.get("certification", {}).get("reason"),
              "audit", st.get("audit_status"))
    print("loop", json.dumps(s["loop"], default=str))
    print("rows", json.dumps([{x: r.get(x) for x in ("task", "outcome", "why", "lost_at")} for r in s["runs"]]))
    print("verdicts", json.dumps(s["verdicts"], default=str))
    print("checkpoint", s["checkpoint"], "leaks", s["leaks"])
    swap, stamp = (j.get("stages", {}).get(n) or {} for n in ("swap", "stamp"))
    outcome = {r["task"]: r["outcome"] for r in s["runs"]}
    good = (j.get("status") == "done" and bool(swap.get("registered")) and not stamp.get("registered")
            and [r.get("actions") for r in swap.get("recipes") or []] == [["TRY", "TRAIN 1"]]
            and [r.get("actions") for r in stamp.get("recipes") or []] == [["MORE 40", "TRY", "CHECK", "STOP"]]
            and (stamp.get("acq") or {}).get("reason") == "core chose to stop"
            and all(st.get("audit_status") == "done" for st in (swap, stamp))
            and outcome == {"swap": "WORKING", "stamp": "REFUSED"} and not s["leaks"])
    guide = s["guide"]
    print("guide", json.dumps(guide), "consulted", core.consulted, "prompts with sections", core.guided)
    good = good and core.consulted > 0 and core.guided > 0 and all(
        "loop_action" in g and "write_refusals" in g for n, g in guide.items() if n == "swap") and "swap" in guide
    good = good and not any(k_["unreadable"] for g in guide.values() for k_ in g.values())
    for x in core.unhandled[:2]:
        print("UNHANDLED PROMPT:", x[-3500:])
    good = good and not core.unhandled
    print("offline gate:", "PASS" if good else "FAIL", f"{time.time() - t0:.0f}s")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
