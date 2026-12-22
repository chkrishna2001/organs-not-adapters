"""One GPU session: the sandbox is attacked first, then the core works through the tasks. Development only, never evidence.

Time is shared: each task gets an equal part of what is left when it starts (what an earlier task does not use carries
over). That split is a harness choice, shown to the core as this task's time.
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

from organism.agent import jail as jail_mod
from organism.agent.loop import TaskRun, starter_files
from organism.agent.user import SimulatedUser
from organism.eval import agent_dev_tasks as dev


def machine_facts(core) -> str:
    lines = ["THE MACHINE:"]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            held = "" if getattr(core, "remote", False) else " (the rest holds your own weights)"
            lines.append(f"GPU {i}: {torch.cuda.get_device_name(i)}, {free / 1e9:.1f} of {total / 1e9:.1f} GB free{held}")
    else:
        lines.append("no GPU: training runs on the CPU")
    lines.append(f"disk free: {shutil.disk_usage('/').free / 1e9:.0f} GB. When the task's time ends, whatever is running "
                 f"is stopped. You read about {jail_mod.MAX_REPLY_TOKENS} tokens at most per script reply and "
                 f"write at most 3000 tokens in one action.")
    return "\n".join(lines)


def check_sandbox(jail: jail_mod.Jail, lock=(), secret_files=(), secret_strings=()) -> dict:
    """Locks the private folders, then attacks the jail. The caller must not go on unless the result says passed."""
    locked = jail_mod.lock_down(lock)
    jail.setup()
    report = jail_mod.self_test(jail, secret_files=secret_files, secret_dirs=lock, secret_strings=secret_strings)
    report["locked"] = locked
    return report


_SMOKE = ("import json\nopen('data/smoke.jsonl','w').write(''.join(json.dumps({'input':f'n {i}','output':str(i%3)})+chr(10) "
          "for i in range(400)))\n")


def smoke(jail: jail_mod.Jail, core, device: str) -> dict:
    """The tools must work inside the jail before the core is asked to use them: train on the GPU, multiprocessing, and a
    question to the core from a script. A run that cannot do these is not started."""
    for name, text in starter_files().items():
        jail.write(name, text)
    jail.write("data/_", "")
    jail.write("smoke.py", _SMOKE + "import multiprocessing as mp, torch\nfrom corellm import ask\n"
               "print('SMOKE cuda', torch.cuda.is_available())\n"
               "with mp.get_context('fork').Pool(2) as p: print('SMOKE pool', p.map(abs, [-1, 2]))\n"
               "print('SMOKE core', repr(ask('Reply with the word ready.', max_tokens=8)))\n")

    def ask_core(prompts, max_tokens, temperature):
        return core.generate_many(prompts, temperature=temperature, max_new_tokens=max_tokens)

    res = jail.run(["bash", "-c", "python smoke.py && python train.py --data data/smoke.jsonl --params 1000000 "
                    "--epochs 3 --out o && python predict.py o data/smoke.jsonl"], timeout_s=600, ask_core=ask_core)
    ok = res.code == 0 and "exact match:" in res.output and (device != "cuda" or "device cuda" in res.output)
    return {"passed": ok, "seconds": round(res.seconds, 1), "output": res.output[-3000:]}


def run_session(core, out: Path, jail_root: Path, seconds: float, device: str, tasks=None, order=None, lock=(),
                secret_files=(), secret_strings=(), seed: str = "agentdev", log=print, check_core=None, descriptions=None) -> dict:
    tasks, order = tasks or dev.TASKS, order or dev.ORDER
    descriptions = descriptions or dev.DESCRIPTIONS
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    end = time.time() + seconds
    results: dict = {"mode": "development", "NOT_EVIDENCE": True, "USER_IS_SIMULATED": True, "started_at": time.time(), "order": order,
                     "session_seconds": seconds, "seed": seed, "tasks": {}}

    def save() -> None:
        (out / "results.json").write_text(json.dumps(results, default=str), encoding="utf-8")

    probe = check_sandbox(jail_mod.Jail(jail_root), lock, secret_files, secret_strings)
    results["isolation"] = probe
    save()
    log(f"[progress] isolation check: {probe.get('n', 0)} attempts, passed={probe['passed']}, "
        f"landlock={probe.get('landlock')}")
    if not probe["passed"]:
        log(f"[progress] REFUSING TO RUN, the sandbox reached: {probe.get('reached') or probe.get('error')}")
        return results

    jail = jail_mod.Jail(jail_root)
    jail.setup()
    results["tools"] = smoke(jail, core, device)
    save()
    log(f"[progress] tool check inside the jail: passed={results['tools']['passed']} in {results['tools']['seconds']}s")
    if not results["tools"]["passed"]:
        log("[progress] REFUSING TO RUN, the tools failed inside the jail:\n" + results["tools"]["output"])
        return results

    notes = ""
    for i, name in enumerate(order):
        now = time.time()
        deadline = now + max(0.0, end - now) / (len(order) - i)
        jail = jail_mod.Jail(jail_root)
        run = TaskRun(core, jail, SimulatedUser(tasks[name], seed), name, descriptions[name], seed, out, deadline,
                      machine_facts(core), device, log=log)
        log(f"[progress] task {i + 1}/{len(order)} {name}: {(deadline - now) / 60:.0f} minutes")
        row: dict = {"kind": tasks[name].kind}
        try:
            run.prepare(notes)
            state = run.run()
        except Exception as exc:  # noqa: BLE001 -- the other tasks still run
            row["error"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
            log(f"[progress] task {name} failed: {exc!r}")
            state = run.s
            state.outcome = state.outcome or "ERROR"
        jail.kill_all()
        jail.clear_shared_memory()
        notes = run.notes() or notes
        kept = out / "work" / name
        _copy_work(jail, kept)
        row.update({k: v for k, v in asdict(state).items() if k != "turns"}, turns=len(state.turns),
                   user=run.user.counts)
        results["tasks"][name] = row
        if check_core:
            check_core()
            results["core_weights_checked_after"] = name
        save()
        log(f"[progress] task {name}: {state.outcome} after {len(state.turns)} turns, {len(state.attempts)} gate attempts")
    results["finished_at"] = time.time()
    save()
    return results


def _copy_work(jail: jail_mod.Jail, dst: Path, limit: int = 300_000) -> None:
    """Keeps the core's scripts and notes (text files only, read as the sandbox user)."""
    try:
        names = jail.files()
    except (jail_mod.JailError, ValueError):
        return
    for rel in names:
        if not rel.endswith((".py", ".md", ".sh", ".json", ".txt")):
            continue
        try:
            data = jail.read_bytes(rel, limit)
        except jail_mod.JailError:
            continue
        path = dst / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
