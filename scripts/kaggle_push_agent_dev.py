"""Push the sandboxed core's development test (never evidence) to Kaggle T4x2. The kernel holds no key or secret: the
core's weights are public, the live log is read with `kaggle kernels logs -f`, results come back as the kernel's output.
git is not pushed.

    KAGGLE_API_TOKEN=... ORGANISM_PY=<project python> py scripts/kaggle_push_agent_dev.py --minutes 190 --timeout-sec 14400
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SLUG = "organism-dev-agent-core"
DATA_FILES = ["organism/configs/core.yaml", "organism/guide/core_guide.md", "organism/agent/jail_launch.py",
              "scripts/agent_dev_run.py"]

ENTRY = '''import base64, json, os, subprocess, sys, zlib
from pathlib import Path

FILES = json.loads(zlib.decompress(base64.b64decode("__FILES__")).decode())
ROOT = Path("/tmp/Organism")
for rel, text in FILES.items():
    dst = ROOT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
print("[progress] embedded", len(FILES), "files from commit __COMMIT__", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)


def pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", *args], capture_output=True, text=True)
    print(f"[progress] pip {' '.join(args)} -> rc {r.returncode}", flush=True)
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-2000:], flush=True)
        sys.exit(1)


pip("install", "-q", "vllm")
pip("uninstall", "-y", "torchaudio")
import yaml

cfg_path = ROOT / "organism/configs/core.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
# room beside the core's weights for organ training; the context the agent loop assumes
cfg["known_cores"]["qwen2.5-7b"].update(gpu_memory_utilization=0.72, parallel_batches=24, max_model_len=16384)
cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print("[progress] starting the run", flush=True)
env = {**os.environ, "PYTHONPATH": str(ROOT), "ORGANISM_CORE_MODEL": "qwen2.5-7b", "PYTHONUNBUFFERED": "1"}
sys.exit(subprocess.run([sys.executable, "-u", "scripts/agent_dev_run.py", "--out", "/kaggle/working/agent_dev",
                         "--minutes", "__MINUTES__", "--tasks", "__TASKS__", "--seed", "__SEED__", "--taskset", "__TASKSET__"], cwd=ROOT, env=env).returncode)
'''


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


def closure() -> set:
    """The organism modules the run actually imports (checked in a fresh interpreter)."""
    code = ("import sys, json, pathlib; sys.path[:0] = ['.', 'scripts']; import agent_dev_run; "
            "import organism.agent.core_api, organism.core.core_config, organism.core.vllm_core, organism.agent.session; "
            "root = pathlib.Path('.').resolve(); print(json.dumps(sorted(pathlib.Path(m.__file__).resolve()"
            ".relative_to(root).as_posix() for n, m in list(sys.modules.items()) if n.split('.')[0] == 'organism' "
            "and getattr(m, '__file__', None))))")
    r = subprocess.run([os.environ.get("ORGANISM_PY", sys.executable), "-c", code], cwd=REPO_ROOT, capture_output=True,
                       text=True, check=True)
    return set(json.loads(r.stdout.strip().splitlines()[-1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, required=True, help="time for the sandbox check and the five tasks")
    ap.add_argument("--timeout-sec", type=int, required=True)
    ap.add_argument("--tasks", default="", help="comma-separated task names; all of them when empty")
    ap.add_argument("--owner", default="account-A")
    ap.add_argument("--seed", default="agentdev")
    ap.add_argument("--taskset", default="dev", choices=("dev", "evidence"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    assert args.minutes * 60 + 1500 <= args.timeout_sec <= 12 * 3600      # Kaggle's GPU session limit
    dirty = git("status", "--porcelain", "--untracked-files=no").strip()
    assert not dirty, f"commit first: {dirty}"
    head = git("rev-parse", "HEAD").strip()
    starter = [x for x in git("ls-files", "organism/agent/starter").split() if x.endswith((".py", ".md"))]
    files = {rel: git("show", f"HEAD:{rel}") for rel in sorted(closure() | set(DATA_FILES) | set(starter))}
    blob = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode()
    src = ENTRY.replace("__FILES__", blob).replace("__COMMIT__", head).replace("__MINUTES__", str(args.minutes)).replace("__TASKS__", args.tasks).replace("__SEED__", args.seed).replace("__TASKSET__", args.taskset)
    assert len(src) < 1_000_000, len(src)
    folder = REPO_ROOT / f".kaggle_push_{SLUG}"
    folder.mkdir()
    try:
        (folder / "main.py").write_text(src, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.owner}/{SLUG}", "title": SLUG, "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": []}), encoding="utf-8")
        if args.dry_run:
            out = Path(os.environ.get("DRY_OUT", folder / "copy"))
            shutil.copytree(folder, out, dirs_exist_ok=True)
            print(f"dry run: {len(files)} files, {len(src)} bytes: {sorted(files)}")
            return 0
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(folder), "-t",
                        str(args.timeout_sec)], check=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print(f"pushed {args.owner}/{SLUG} from local commit {head}, {len(src)} bytes, time limit {args.timeout_sec}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
