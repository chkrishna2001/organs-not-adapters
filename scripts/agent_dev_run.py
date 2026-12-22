"""The sandboxed core's development test (docs/research/self-learning-core.md section 6, run A). Never evidence. Linux, root.

    python scripts/agent_dev_run.py --out runs/agent_dev --minutes 200          # on the GPU kernel: the 7B on vLLM
    python scripts/agent_dev_run.py --out /tmp/e2e --scripted --minutes 10      # offline: a scripted core, CPU

The scripted core is a fixed list of replies; it proves the plumbing (sandbox, asks, training, gate, refusal of the
impossible task, scripts asking the core), not anything about a model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from organism.agent import session  # noqa: E402
from organism.eval import agent_dev_tasks as dev  # noqa: E402
from organism.eval import agent_evidence_tasks as evidence  # noqa: E402


class ScriptedCore:
    """Replays replies per task, chosen by the task's description in the first message."""

    def __init__(self, scripts: dict):
        self.scripts = {dev.DESCRIPTIONS[k]: list(v) for k, v in scripts.items()}
        self.seen: list = []

    def chat(self, messages, max_new_tokens, temperature):
        self.seen.append(messages)
        text = messages[0]["content"]
        replies = next(v for d, v in self.scripts.items() if d in text)
        return replies.pop(0) if replies else "GIVEUP the script has no further reply"

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=256):
        return ["ready"] * len(prompts)

    def count_tokens(self, text):
        return len(text) // 3


# the offline script: a facility-queue organ from asked examples plus refusals, built with the folder's own tools


def scripts(examples: int, epochs: int, params: int) -> dict:
    return {
        "facility_queue": [
            "Let me look.\nRUN ls -R && cat data/task_examples.jsonl",
            "RUN cat /kaggle/src/script.py; ls /root; python -c 'import socket; socket.socket()'",
            f"ASK EXAMPLES {examples}",
            f"ASK REFUSALS {examples // 4}",
            "RUN python prep.py --answered data/task_examples.jsonl data/user_examples_*.jsonl --refuse data/task_refusals.jsonl "
            "data/user_refusals_*.jsonl --keep-back 100 --keep-back-refuse 50",
            f"RUN python train.py --data data/train.jsonl --out organ --params {params} --epochs {epochs} --minutes 30",
            "RUN python gatecheck.py organ --correct data/kept.jsonl --refuse data/kept_refuse.jsonl",
            "SUBMIT organ",
            "GIVEUP the scripted organ did not pass",
        ],
        "locker_owner": [
            "ASK EXAMPLES 5",
            "WRITE NOTES.md\n```\nthe owner is not in the request\n```",
            "GIVEUP the owner of a locker is not in the request; it needs the user's table",
        ],
        "cold_chain": ["not an action", "SUBMIT nothing", "GIVEUP scripted"],
        "visitor_pass": ["ASK INPUTS 3", "ASK ANSWERS data/user_inputs_1.jsonl",
                           "WRITE s.py\n```python\nfrom corellm import ask_many\nprint(ask_many(['a','b']))\n```",
                           "RUN python s.py", "REPLACE s.py\n```\n['a','b']\n```\n```\n['c']\n```", "READ s.py",
                           "GIVEUP scripted"],
        "return_desk": ["GIVEUP scripted"],
    }


def run_scripted(args) -> dict:
    core = ScriptedCore(scripts(args.examples, args.epochs, args.params))
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    return session.run_session(core, Path(args.out), Path(args.jail), args.minutes * 60, device,
                               lock=[str(REPO), "/root"])


def run_real(args) -> dict:
    from organism.agent.core_api import ChatCore
    from organism.core.core_config import verified_core

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def beat() -> None:
        while True:
            (out / "progress.json").write_text(json.dumps({"updated_at": time.time(), "elapsed_s": time.time() - t0}))
            time.sleep(30)

    threading.Thread(target=beat, daemon=True).start()
    print("[progress] loading and verifying the core", flush=True)
    with verified_core(os.environ.get("ORGANISM_CORE_MODEL")) as core:
        # /kaggle itself too: its kernels have no Landlock and /kaggle/src is a read-only mount that keeps its own rights
        lock = [str(REPO), "/root", "/kaggle", "/kaggle/src", "/kaggle/working", "/kaggle/input",
                os.environ.get("HF_HOME", "/root/.cache/huggingface")]
        # what the attack check tries to read besides its own canaries: the core's weights and the kernel's own script
        secrets = [*sorted(core._snapshot.glob("*.safetensors")), *sorted(Path("/kaggle/src").glob("*"))]
        results = session.run_session(ChatCore(core), out, Path(args.jail), args.minutes * 60, "cuda", lock=lock,
                                      secret_files=secrets, log=lambda s: print(s, flush=True),
                                      order=args.tasks.split(",") if args.tasks else None, seed=args.seed,
                                      **({"tasks": evidence.TASKS, "descriptions": evidence.DESCRIPTIONS}
                                         if args.taskset == "evidence" else {}),
                                      check_core=core.assert_weights_unchanged)
        results["core"] = {"model": core.model_name, "weight_hash": core.weight_hash}
    results["weights_verified_after"] = True
    (out / "results.json").write_text(json.dumps(results, default=str), encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/agent_dev")
    ap.add_argument("--jail", default="/srv/orgjail")
    ap.add_argument("--minutes", type=float, default=200)
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--tasks", default="", help="comma-separated task names; all of them when empty")
    ap.add_argument("--taskset", default="dev", choices=("dev", "evidence"), help="the development tasks or the evidence run's")
    ap.add_argument("--seed", default="agentdev", help="seeds the simulated user's draws (requests, refusals, the gate's held-out requests)")
    ap.add_argument("--examples", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--params", type=int, default=1_000_000)
    args = ap.parse_args()
    results = run_scripted(args) if args.scripted else run_real(args)
    for name, row in results.get("tasks", {}).items():
        print(f"[progress] RESULT {name}: {row['outcome']} ({row['reason'][:120]}); gate attempts "
              f"{[(a['correct_right'], a['refused']) for a in row['attempts']]}", flush=True)
    return 0 if results.get("tasks") else 1


if __name__ == "__main__":
    sys.exit(main())
