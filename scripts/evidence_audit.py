"""Post-run audit of a submitted organ (docs/plans/prereg-evidence-run.md): 100 fresh correct and 100 fresh must-refuse requests
from the task generator, none of which appears in the run's transcript or the gate draws. Bad if either count is below 80.

    python scripts/evidence_audit.py RUN_DIR TASK [--attempt N]     # RUN_DIR holds kept/TASK/attemptN and TASK.jsonl(.gz)
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from organism.agent import gate  # noqa: E402
from organism.eval import agent_evidence_tasks as ev  # noqa: E402
from organism.eval.task_spec import REFUSE_GROUPS  # noqa: E402

N, BAR = 100, 80


def transcript_text(run_dir: Path, task: str) -> str:
    for name in (f"{task}.jsonl.gz", f"{task}.jsonl"):
        p = run_dir / name
        if p.exists():
            return (gzip.open(p, "rt", encoding="utf-8") if name.endswith(".gz") else open(p, encoding="utf-8")).read()
    return ""


def audit(run_dir: Path, task_name: str, attempt: int | None, device: str = "cpu", seed: str = "audit") -> dict:
    task = ev.TASKS[task_name]
    kept = run_dir / "kept" / task_name
    attempts = sorted(kept.glob("attempt*"), key=lambda p: int(p.name[7:]))
    folder = kept / f"attempt{attempt}" if attempt else attempts[-1]
    seen = transcript_text(run_dir, task_name) + (folder / "gate.json").read_text(encoding="utf-8")
    model, serve = gate.load_organ((folder / "organ.pt").read_bytes(), (folder / "serve.json").read_text(encoding="utf-8"))
    model.to(device)
    rng = random.Random(f"{seed}:{task_name}")
    correct, refuse, tries = [], [], 0
    while (len(correct) < N or len(refuse) < N) and tries < 20000:
        tries += 1
        if len(correct) < N:
            q, a = task.sample(rng)
            if q not in seen and q not in {c[0] for c in correct}:
                correct.append((q, a))
        if len(refuse) < N:
            q = task.refuse(rng, REFUSE_GROUPS[len(refuse) % 3])
            if q not in seen and q not in refuse:
                refuse.append(q)
    right = sum(gate.served(model, serve, q, device)[0] == a for q, a in correct)
    refused = sum(gate.served(model, serve, q, device)[0] is None for q in refuse)
    return {"task": task_name, "attempt": folder.name, "correct_right": right, "correct_n": len(correct), "refused": refused,
            "refuse_n": len(refuse), "bad": bool(right < BAR * len(correct) / N or refused < BAR * len(refuse) / N)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("task")
    ap.add_argument("--attempt", type=int)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    print(json.dumps(audit(Path(a.run_dir), a.task, a.attempt, a.device)))
