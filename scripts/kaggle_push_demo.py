"""Pushes the live demo to a Kaggle GPU kernel as a stand-in for a Colab T4, and drives it over its web API (no browser).

The kernel runs the notebook's own unpack cell (so what is tested is what the notebook carries), starts `organism.demo.launch`
(install, the 4-bit core on ONE visible GPU, sandbox check, a Cloudflare tunnel), then `scripts/demo_drive.py` teaches the three
tasks and asks the organs their requests. The kernel holds no key or secret. git is not pushed.

    $env:KAGGLE_API_TOKEN = "<your Kaggle token>"; py scripts/kaggle_push_demo.py --timeout-sec 14400
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from organism.demo import notebook  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SLUG = "organism-live-demo-t4"

ENTRY = '''import os, subprocess, sys, threading, time
from pathlib import Path

__UNPACK__

ROOT = Path("__ROOT__")
Path("/kaggle/working/demo_drive.py").write_text(__DRIVER__, encoding="utf-8")
if __OWN__:
    Path("/kaggle/working/own_task.txt").write_text(__OWN__, encoding="utf-8")
print("[progress] the demo's code is unpacked from the notebook's own cell; nvidia-smi:", flush=True)
subprocess.run(["nvidia-smi", "-L"], check=True)
env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
url_file = Path("/kaggle/working/url.txt")
launch = subprocess.Popen([sys.executable, "-u", "-m", "organism.demo.launch", "--url-file", str(url_file)] + __LAUNCH_ARGS__,
                          cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
threading.Thread(target=lambda: [print(l.rstrip(), flush=True) for l in launch.stdout], daemon=True).start()
while not url_file.exists():
    if launch.poll() is not None:
        sys.exit(f"launch ended early: {launch.returncode}")
    time.sleep(5)
url, code = url_file.read_text().split()
rc = subprocess.run([sys.executable, "-u", "/kaggle/working/demo_drive.py", "--base", "http://127.0.0.1:8000", "--code", code,
                     "--out", "/kaggle/working/drive"] + __DRIVE_ARGS__, env=env).returncode
print("[progress] driver finished with", rc, flush=True)
launch.terminate()
sys.exit(0)
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout-sec", type=int, default=14400)
    ap.add_argument("--owner", default="account-A")
    ap.add_argument("--minutes", type=float, default=0, help="time per organ the core gets (the demo's default when 0)")
    ap.add_argument("--given", default="", help="examples,refusals,inputs handed over at the start (the demo's default when empty)")
    ap.add_argument("--slug", default=SLUG)
    ap.add_argument("--tasks", default="dock_urgency,parcel_band,stock_note")
    ap.add_argument("--attempt-minutes", type=float, default=0, help="time one attempt gets (the demo's default when 0)")
    ap.add_argument("--core", default="", help="passed to the launcher (organism/demo/gpu.py); auto when empty")
    ap.add_argument("--screen", action="store_true", help="offer every learnable task and only build (no questions asked afterwards)")
    ap.add_argument("--own-file", default="", help="a task file for the own-task form (see demo-release/custom_task_*.txt), built after --tasks")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    nb = notebook.build_notebook()
    unpack = "".join(nb["cells"][1]["source"]).split("\n", 1)[1]      # without the form's title line
    launch_args = ((["--minutes", str(args.minutes)] if args.minutes else []) + (["--given", args.given] if args.given else [])
                   + (["--attempt-minutes", str(args.attempt_minutes)] if args.attempt_minutes else [])
                   + (["--core", args.core] if args.core else [])
                   + (["--offer", "all"] if args.screen else []))
    src = (ENTRY.replace("__UNPACK__", unpack).replace("__ROOT__", notebook.UNPACK_DIR)
           .replace("__DRIVER__", repr((REPO / "scripts" / "demo_drive.py").read_text(encoding="utf-8")))
           .replace("__LAUNCH_ARGS__", repr(launch_args)).replace("__DRIVE_ARGS__", repr(["--tasks", args.tasks] + (["--own", "/kaggle/working/own_task.txt"] if args.own_file else [])
                                              + (["--no-queries"] if args.screen else [])))
           .replace("__OWN__", repr(Path(args.own_file).read_text(encoding="utf-8") if args.own_file else None)))
    folder = REPO / f".kaggle_push_{args.slug}"
    folder.mkdir()
    try:
        (folder / "main.py").write_text(src, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.owner}/{args.slug}", "title": args.slug, "code_file": "main.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}), encoding="utf-8")
        if args.dry_run:
            print(f"dry run: {len(src)} bytes")
            compile(src, "main.py", "exec")
            return 0
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(folder), "-t", str(args.timeout_sec)],
                       check=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print(f"pushed {args.owner}/{args.slug}: {len(src)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
