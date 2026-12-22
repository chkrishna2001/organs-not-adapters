"""Keeps ui/server.py running as a child process; restarts it when it exits with
RESTART_EXIT_CODE (the UI's "restart process" button -- the persistence beat), stops
when it exits 0 (the UI's "end session" button) or with any other code.

Every restart is a brand-new Python process: the frozen core, the registry and every
organ are reloaded from disk. The port (and therefore any tunnel pointing at it)
stays the same.

    python ui/supervisor.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESTART_EXIT_CODE = 3
MAX_RESTARTS = 50


def main() -> int:
    log_path = Path(os.environ.get("ORGANISM_DEMO_DIR", REPO / "runs" / "demo")) / "supervisor_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    restarts = 0
    while True:
        t0 = time.time()
        proc = subprocess.Popen([sys.executable, "-u", str(REPO / "ui" / "server.py")], cwd=REPO)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": t0, "event": "server_started", "pid": proc.pid, "restart_n": restarts}) + "\n")
        print(f"[supervisor] server pid {proc.pid} started (restart #{restarts})", flush=True)
        rc = proc.wait()
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "event": "server_exited", "pid": proc.pid, "rc": rc,
                                "uptime_s": round(time.time() - t0, 1)}) + "\n")
        print(f"[supervisor] server pid {proc.pid} exited rc={rc}", flush=True)
        if rc != RESTART_EXIT_CODE or restarts >= MAX_RESTARTS:
            return 0 if rc == 0 else rc
        restarts += 1


if __name__ == "__main__":
    sys.exit(main())
