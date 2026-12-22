"""The live demo with a bigger core, served from a Modal GPU: Llama 3.3 70B (4-bit AWQ, an ungated copy, pinned revision) on one
A100-80GB answers the core calls; the demo itself (the page's server, the sandbox, organ training) runs in a T4 container, and a
driver teaches a task of the person's own through the page's web API, exactly as the page's form does.

    modal run scripts/modal_demo_run.py::fetch                       # weights into a Volume, hashes checked (CPU only)
    modal deploy scripts/modal_demo_run.py                           # the server and the run function
    python scripts/modal_demo_run.py secret --access-file FILE      # new key and access code (before the first deploy)
    python scripts/modal_demo_run.py run --out DIR --task demo-release/custom_task_it_helpdesk.txt --minutes 25

Modal credentials come from the environment. The server key is a random token held in the Modal secret `organism-demo-key`;
it reaches the demo server over a pipe, never in an environment variable or a file. Stop the apps afterwards (`stop`).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import secrets as pysecrets
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

APP = "organism-demo-70b"
KEY_NAME, SECRET = "ORGANISM_DEMO_KEY", "organism-demo-key"
MODEL = {"served": "llama-3.3-70b", "repo": "casperhansen/llama-3.3-70b-instruct-awq",
         "revision": "64d255621f40b42adaf6d1f32a47e1d4534c0f14", "label": "Llama 3.3 70B Instruct (4-bit AWQ, casperhansen copy)"}
WEIGHTS = "/weights"
# $ per hour, from `modal billing rates` on 2026-12-22: A100-80GB, T4, CPU core, GiB
SERVER_USD_H, T4_USD_H = 2.69, 0.54 + 2 * 0.0473 + 16 * 0.008 + 0.0

ACCESS_NAME = "ORGANISM_DEMO_ACCESS"
BUNDLE = Path(__import__("tempfile").gettempdir()) / "organism_modal_bundle"

app = modal.App(APP)
volume = modal.Volume.from_name("organism-demo-weights", create_if_missing=True)
server_image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.35.0")
run_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.11.0", "numpy", "pyyaml", "requests", "transformers==4.57.1", "fastapi", "uvicorn", "huggingface_hub")


def _bundle() -> Path:
    """The demo's code (organism.demo.notebook's file list: no organ, weights or card) as a folder for the image."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from organism.demo import notebook

    files = notebook.collect_files()
    notebook.check_bundle(files)
    import shutil

    shutil.rmtree(BUNDLE, ignore_errors=True)
    for rel, text in files.items():
        (BUNDLE / rel).parent.mkdir(parents=True, exist_ok=True)
        (BUNDLE / rel).write_text(text, encoding="utf-8")
    return BUNDLE


demo_image = run_image.add_local_dir(str(_bundle()), "/app", copy=True) if modal.is_local() else run_image   # in the container /app exists


@app.function(image=server_image, volumes={WEIGHTS: volume}, cpu=4.0, memory=8192, timeout=3600, retries=0)
def fetch() -> None:
    """The pinned revision, every safetensors file checked against the hub's sha256."""
    from huggingface_hub import HfApi, snapshot_download

    want = {s.rfilename: s.lfs.sha256 for s in HfApi().model_info(MODEL["repo"], revision=MODEL["revision"], files_metadata=True)
            .siblings if s.rfilename.endswith(".safetensors")}
    path = Path(snapshot_download(MODEL["repo"], revision=MODEL["revision"], local_dir=f"{WEIGHTS}/llama70b",
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"]))
    got = {}
    for name in sorted(want):
        h = hashlib.sha256()
        with open(path / name, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        got[name] = h.hexdigest()
    assert got == want, "downloaded weights differ from the hub's hashes"
    (path / "verified.json").write_text(json.dumps({"repo": MODEL["repo"], "revision": MODEL["revision"], "sha256": got}, indent=1))
    volume.commit()
    print(f"verified {len(got)} files of {MODEL['repo']}@{MODEL['revision']}")


@app.function(image=server_image, gpu="A100-80GB", cpu=4.0, memory=32 * 1024, volumes={WEIGHTS: volume}, timeout=3 * 3600,
              max_containers=1, scaledown_window=300, secrets=[modal.Secret.from_name(SECRET)])
@modal.concurrent(max_inputs=64)
@modal.web_server(8000, startup_timeout=1500)
def serve() -> None:
    info = json.loads(Path(f"{WEIGHTS}/llama70b/verified.json").read_text())
    assert info["revision"] == MODEL["revision"]
    print(f"serving {info['repo']}@{info['revision']} as {MODEL['served']}", flush=True)
    subprocess.Popen(["vllm", "serve", f"{WEIGHTS}/llama70b", "--served-model-name", MODEL["served"], "--max-model-len", "16384",
                      "--gpu-memory-utilization", "0.92", "--seed", "0", "--port", "8000", "--api-key", os.environ[KEY_NAME]])


@app.function(image=demo_image, gpu="T4", cpu=2.0, memory=16 * 1024, timeout=4 * 3600, max_containers=1,
              scaledown_window=600, secrets=[modal.Secret.from_name(SECRET)])
@modal.concurrent(max_inputs=100)
@modal.web_server(8000, startup_timeout=600)
def demo() -> None:
    """The chat page, for a person to open as a link. It holds all state in memory: one container, and it scales to zero 10
    minutes after the last request (an open page polls, so an open tab keeps it up). The access code is in the link's #code=."""
    key, code = os.environ.pop(KEY_NAME), os.environ.pop(ACCESS_NAME)
    url = serve.get_web_url()
    env = {**os.environ, "PYTHONPATH": "/app", "PYTHONUNBUFFERED": "1", "ORGANISM_DEMO_CODE": code}
    proc = subprocess.Popen([sys.executable, "-u", "-m", "organism.demo.server", "--out", "/root/organism_out", "--minutes", "60",
                             "--core-url", url + "/v1", "--core-model", MODEL["served"], "--core-label", MODEL["label"],
                             "--port", "8000", "--host", "0.0.0.0"], cwd="/app", env=env, stdin=subprocess.PIPE, text=True)
    proc.stdin.write(key + "\n")
    proc.stdin.close()


def _unpack(files: dict) -> Path:
    root = Path("/tmp/Organism")
    for rel, text in files.items():
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
    return root


@app.function(image=run_image, gpu="T4", cpu=2.0, memory=16 * 1024, timeout=3 * 3600, retries=0, max_containers=1,
              single_use_containers=True, secrets=[modal.Secret.from_name(SECRET)])
def run_task(files: dict, driver: str, task_text: str, url: str, minutes: float, attempt_minutes: float, commit: str) -> dict:
    """One demo server and one driver that types the person's task into the page's API."""
    t0 = time.time()
    root = _unpack(files)
    key = os.environ.pop(KEY_NAME)
    out = Path("/root/organism_out")
    (out / "drive").mkdir(parents=True)
    (root / "scripts").mkdir(exist_ok=True)
    (root / "scripts/demo_drive.py").write_text(driver, encoding="utf-8")
    Path("/root/own_task.txt").write_text(task_text, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(root), "PYTHONUNBUFFERED": "1", "ORGANISM_DEMO_CODE": "test-code-modal"}
    print(f"[progress] {len(files)} files from commit {commit}; core {MODEL['label']} at the server; T4 container", flush=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    server = subprocess.Popen([sys.executable, "-u", "-m", "organism.demo.server", "--out", str(out / "demo"), "--minutes", str(minutes),
                               "--attempt-minutes", str(attempt_minutes), "--core-url", url + "/v1", "--core-model", MODEL["served"],
                               "--core-label", MODEL["label"], "--port", "8000"],
                              cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors="replace")
    server.stdin.write(key + "\n")
    server.stdin.close()
    log = (out / "server.log").open("w", encoding="utf-8")

    import threading

    def pump() -> None:
        for line in server.stdout:
            print("  server |", line, end="", flush=True)
            log.write(f"{time.time() - t0:8.1f}s {line}")
            log.flush()

    threading.Thread(target=pump, daemon=True).start()
    rc = subprocess.run([sys.executable, "-u", str(root / "scripts/demo_drive.py"), "--base", "http://127.0.0.1:8000", "--code",
                         "test-code-modal", "--out", str(out / "drive"), "--tasks", "", "--own", "/root/own_task.txt",
                         "--ready-minutes", "30", "--build-minutes", str(minutes + 20)], cwd=root, env=env).returncode
    server.terminate()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:        # build records, transcripts, logs; never organ weights
        tar.add(out, arcname="out", filter=lambda ti: None if ti.name.endswith((".pt", ".pth", ".safetensors")) else ti)
    return {"rc": rc, "seconds": time.time() - t0, "commit": commit, "archive": buf.getvalue()}


# ---------------------------------------------------------------------- local side


def metered() -> float:
    out = subprocess.run([sys.executable, "-m", "modal", "billing", "summary"], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"}).stdout
    for line in out.splitlines():
        if "Metered Cost" in line:
            return float(__import__("re").findall(r"-?\d+\.\d+", line)[-1])
    raise RuntimeError("cannot read the metered cost: " + out[-300:])


def make_secret(access_file: str) -> None:
    """A random server key and a random access code for the link (the code is written to `access_file`, outside the repo; a
    Modal secret cannot be read back)."""
    letters = "abcdefghjkmnpqrstuvwxyz23456789"
    code = "-".join("".join(pysecrets.choice(letters) for _ in range(4)) for _ in range(3))
    try:
        modal.Secret.objects.delete(SECRET)
    except Exception:  # noqa: BLE001 -- none yet
        pass
    modal.Secret.objects.create(SECRET, {KEY_NAME: pysecrets.token_hex(24), ACCESS_NAME: code})
    Path(access_file).write_text(code, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("secret", "run", "cost"))
    ap.add_argument("--out", default="runs/modal_demo")
    ap.add_argument("--task", default="")
    ap.add_argument("--access-file", default="")
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--attempt-minutes", type=float, default=12)
    ap.add_argument("--stop-metered", type=float, default=0, help="refuse to start if the metered cost is above this")
    a = ap.parse_args()
    if a.command == "secret":
        make_secret(a.access_file)
        return 0
    if a.command == "cost":
        print(metered())
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from organism.demo import notebook

    start = metered()
    print(f"metered before: {start:.2f}", flush=True)
    if a.stop_metered and start > a.stop_metered:
        print("over the stop line; not starting")
        return 3
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    assert not status, f"commit first: {status}"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    files = notebook.collect_files()
    driver = Path(__file__).with_name("demo_drive.py").read_text(encoding="utf-8")
    url = modal.Function.from_name(APP, "serve").get_web_url()
    task_text = Path(a.task).read_text(encoding="utf-8")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    call = modal.Function.from_name(APP, "run_task").spawn(files, driver, task_text, url, a.minutes, a.attempt_minutes, commit)
    (out / "call.json").write_text(json.dumps({"call_id": call.object_id, "commit": commit, "task": a.task, "start_metered": start}))
    print("spawned", call.object_id, flush=True)
    res = call.get()
    (out / "archive.tgz").write_bytes(res.pop("archive"))
    (out / "result.json").write_text(json.dumps(res))
    print(f"rc {res['rc']} in {res['seconds']:.0f} s; metered after: {metered():.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
