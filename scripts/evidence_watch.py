"""EVIDENCE run watcher (docs/plans/prereg-evidence-run.md), adapted from the sandbox session's watcher. Never retries a job.
Runs the evidence set on two Kaggle accounts, one notebook per account, one push per job, no retries.
Keys come from `o` straight into the child environment; nothing is written to disk.
Usage: python watch_set.py   (log: scratchpad/set/log.txt; per-job results: scratchpad/set/<job>/)"""
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=True)
PY = r"python"
CTL = r"kaggle_ctl.py"
SLUG = "organism-dev-agent-core"
ACCOUNTS = {"main": {"key": "<vault key A>", "owner": "account-A"},
            "account B": {"key": "<vault key B>", "owner": None},
            "account C": {"key": "<vault key C>", "owner": None}}
# accounts this watcher may push to (EVIDENCE_ACCOUNTS=account C,main,account B); account A and account B only once set 2 has finished there
ACCOUNTS = {k: v for k, v in ACCOUNTS.items() if k in os.environ.get("EVIDENCE_ACCOUNTS", "account C").split(",")}
MINUTES, TIMEOUT = int(sys.argv[2]), int(sys.argv[3])
NEED_HOURS = MINUTES / 60 + 0.4      # the run plus model loading
JOBS = [tuple(j.split(":")) for j in sys.argv[4].split(",")]     # task:seed,...


def log(msg):
    line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}"
    print(line, flush=True)
    with (OUT / "log.txt").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def env_for(acct):
    key = subprocess.run(["o", acct["key"], "-r"], capture_output=True, text=True, shell=True).stdout.strip()
    return {**os.environ, "KAGGLE_API_TOKEN": key, "ORGANISM_PY": PY, "PYTHONIOENCODING": "utf-8"}


def kaggle(acct, *args, timeout=300):
    return subprocess.run(["py", "-3", "-m", "kaggle", *args], capture_output=True, text=True, env=env_for(acct), timeout=timeout)


def owner_of(name, acct):
    if acct["owner"]:
        return acct["owner"]
    r = kaggle(acct, "config", "view")
    m = re.search(r"username:\s*(\S+)", r.stdout)
    acct["owner"] = m.group(1)
    return acct["owner"]


def used_hours(acct):
    r = subprocess.run(["py", "-3", CTL, "quota"], capture_output=True, text=True, env=env_for(acct), timeout=120)
    m = re.search(r"GPU:\s*([\d.]+)h used / ([\d.]+)h total", r.stdout)
    return (float(m.group(1)), float(m.group(2))) if m else None


def status(name, acct):
    r = kaggle(acct, "kernels", "status", f"{owner_of(name, acct)}/{SLUG}")
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", r.stdout + r.stderr)
    return m.group(1) if m else "UNKNOWN"


def main():
    results = json.loads((OUT / "jobs.json").read_text(encoding="utf-8")) if (OUT / "jobs.json").exists() else []
    done = {r["id"] for r in results} | {p.name for p in OUT.iterdir() if (p / "agent_dev" / "results.json").exists()}
    queue = [j for j in JOBS if f"{j[0]}_{j[1]}" not in done]
    state = OUT / "running.json"
    running = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}      # account -> job info
    queue = [j for j in queue if f"{j[0]}_{j[1]}" not in {r["id"] for r in running.values()}]
    log(f"resuming: done {sorted(done)}; {len(queue)} to run")
    while queue or running:
        try:
            step(queue, running, results)
        except Exception:  # noqa: BLE001 -- a failed quota or status call must not end the set
            import traceback
            log("step failed: " + traceback.format_exc()[-600:])
        (OUT / "running.json").write_text(json.dumps(running), encoding="utf-8")
        time.sleep(120 if running else 600)
    log("set finished")


def step(queue, running, results):
        for name, acct in ACCOUNTS.items():
            if name in running:
                job = running[name]
                if time.time() - job["pushed"] < 420:
                    continue
                st = status(name, acct)
                if st in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
                    folder = OUT / job["id"]
                    folder.mkdir(exist_ok=True)
                    kaggle(acct, "kernels", "output", f"{owner_of(name, acct)}/{SLUG}", "-p", str(folder), timeout=900)
                    after = used_hours(acct)
                    job.update(finished=time.time(), status=st, hours_after=after[0] if after else None)
                    log(f"{job['id']} on {name}: {st}; GPU used {job['hours_before']} -> {job['hours_after']}")
                    results.append(job)
                    (OUT / "jobs.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
                    del running[name]
                elif time.time() - job["pushed"] > (TIMEOUT + 1800):
                    log(f"{job['id']} on {name}: still {st} after {(time.time() - job['pushed']) / 60:.0f} min; not touching it")
                    job["pushed"] = time.time()
                continue
            if not queue:
                continue
            q = used_hours(acct)
            if q is None or q[1] - q[0] < NEED_HOURS:
                if not acct.get("noted_low"):
                    log(f"{name}: {q} GPU h used/total: not enough left for a run; waiting for the refresh")
                    acct["noted_low"] = True
                continue
            acct["noted_low"] = False
            if status(name, acct) not in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
                log(f"{name}: kernel not idle, not pushing")
                continue
            task, seed = queue.pop(0)
            jid = f"{task}_{seed}"
            cmd = ["py", "-3", "scripts/kaggle_push_agent_dev.py", "--minutes", str(MINUTES), "--timeout-sec", str(TIMEOUT),
                   "--tasks", task, "--seed", seed, "--taskset", "evidence", "--owner", owner_of(name, acct)]
            r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env_for(acct), timeout=600)
            ok = "successfully pushed" in r.stdout
            log(f"{jid} on {name}: push {'ok' if ok else 'FAILED'}: {(r.stdout + r.stderr).strip().splitlines()[-1][:200] if (r.stdout + r.stderr).strip() else ''}")
            if ok:
                running[name] = {"id": jid, "task": task, "seed": seed, "account": name, "pushed": time.time(),
                                 "hours_before": q[0], "commit": re.search(r"local commit (\w+)", r.stdout).group(1)[:7] if re.search(r"local commit (\w+)", r.stdout) else ""}
            else:
                results.append({"id": jid, "task": task, "seed": seed, "account": name, "status": "PUSH_FAILED"})
            (OUT / "running.json").write_text(json.dumps(running), encoding="utf-8")
            time.sleep(5)


if __name__ == "__main__":
    sys.exit(main())
