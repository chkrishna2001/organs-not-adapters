"""The demo as a service on your own Modal account: one command to deploy, one to stop. See deploy/README.md.

    ORGANISM_ACCESS_CODE=<your own code> modal deploy deploy/modal_app.py

Two containers: vLLM serves the core on a large GPU; the page, the sandbox for the core's scripts and organ training run on a
second, smaller GPU. Both scale to zero. The weights are downloaded and checked while the image is built, on CPU. No account
name, key or address is written here: the key between the two containers is made at each deploy, and the access code is
yours. Nothing is trained until you say yes on the page.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# name -> what is served. `tested` says what has actually been run, and nothing else.
MODELS = {
    "llama-3.3-70b-awq": {
        "repo": "casperhansen/llama-3.3-70b-instruct-awq", "revision": "64d255621f40b42adaf6d1f32a47e1d4534c0f14",
        "label": "Llama 3.3 70B Instruct (4-bit AWQ)", "gpu": "A100-80GB", "license": "Llama 3.3 Community License"},
    "qwen3-coder-30b": {
        "repo": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "revision": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
        "label": "Qwen3-Coder-30B-A3B-Instruct", "gpu": "A100-80GB", "license": "Apache-2.0"},
    "qwen2.5-coder-32b-awq": {
        "repo": "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ", "revision": "1ed0a6145da0ce550c628e8e8b678f51e695995d",
        "label": "Qwen2.5-Coder-32B-Instruct (4-bit AWQ)", "gpu": "A100-40GB", "license": "Apache-2.0"},
    "qwen3-coder-next-fp8": {
        "repo": "Qwen/Qwen3-Coder-Next-FP8", "revision": "da6e2ed27304dd39abadd9c82ef50e8de67bdd4c",
        "label": "Qwen3-Coder-Next (80B, FP8)", "gpu": "H200", "license": "Apache-2.0"},
}
DEFAULT_MODEL = "llama-3.3-70b-awq"      # the only one this demo has been run with
SETTINGS = ("ORGANISM_CORE_MODEL", "ORGANISM_CORE_REVISION", "ORGANISM_CORE_GPU", "ORGANISM_TRAIN_GPU", "ORGANISM_ACCESS_CODE",
            "ORGANISM_SERVER_KEY")
MIN_CODE = 8
WEIGHTS = "/weights"
DAY = 24 * 3600                          # the longest Modal lets a function run


def settings(env) -> dict:
    """The deployer's choices. ORGANISM_CORE_MODEL is a name in MODELS, or a Hugging Face repository with
    ORGANISM_CORE_REVISION (its commit) and ORGANISM_CORE_GPU."""
    name = env.get("ORGANISM_CORE_MODEL") or DEFAULT_MODEL
    if name in MODELS:
        model = dict(MODELS[name])
    elif "/" in name and env.get("ORGANISM_CORE_REVISION") and env.get("ORGANISM_CORE_GPU"):
        model = {"repo": name, "revision": env["ORGANISM_CORE_REVISION"], "label": name, "gpu": env["ORGANISM_CORE_GPU"],
                 "license": "see the model card"}
    else:
        raise SystemExit(f"ORGANISM_CORE_MODEL={name!r}: give one of {', '.join(MODELS)}, or a Hugging Face repository together "
                         "with ORGANISM_CORE_REVISION and ORGANISM_CORE_GPU")
    model["gpu"] = env.get("ORGANISM_CORE_GPU") or model["gpu"]
    model["name"] = name
    return {"model": model, "train_gpu": env.get("ORGANISM_TRAIN_GPU") or "T4"}


def access_code(env) -> str:
    code = env.get("ORGANISM_ACCESS_CODE", "")
    if len(code) < MIN_CODE or any(c.isspace() or c in "#&?" for c in code):
        raise SystemExit(f"Set ORGANISM_ACCESS_CODE to your own code before deploying: at least {MIN_CODE} characters, no spaces, "
                         "#, & or ?. Whoever has the link and this code can spend your Modal credit.")
    return code


CHOSEN = settings(os.environ)
MODEL, TRAIN_GPU = CHOSEN["model"], CHOSEN["train_gpu"]

# what the containers are given: the choices, the code, and a key for the core's server that is new at every deploy
passed = {}
if modal.is_local():
    passed = {k: os.environ[k] for k in SETTINGS if os.environ.get(k)}
    passed["ORGANISM_ACCESS_CODE"] = access_code(os.environ)
    passed["ORGANISM_SERVER_KEY"] = secrets.token_hex(24)
config = modal.Secret.from_dict(passed)


def bundle() -> str:
    """The demo's code (the notebook's file list: no organ, weights or card) as a folder for the image."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from organism.demo import notebook

    files = notebook.collect_files()
    notebook.check_bundle(files)
    root = Path(tempfile.mkdtemp(prefix="organism_modal_"))
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    return str(root)


def folder(repo: str, revision: str) -> str:
    return f"{WEIGHTS}/{repo.replace('/', '--')}--{revision[:12]}"


def fetch_weights(repo: str, revision: str) -> None:
    """The pinned revision, every safetensors file checked against the hub's sha256."""
    from huggingface_hub import HfApi, snapshot_download

    want = {s.rfilename: s.lfs.sha256 for s in HfApi().model_info(repo, revision=revision, files_metadata=True).siblings
            if s.rfilename.endswith(".safetensors")}
    path = Path(snapshot_download(repo, revision=revision, local_dir=folder(repo, revision),
                                  ignore_patterns=["*.pth", "*.bin", "*.gguf", "original/*"]))
    for name, sha in sorted(want.items()):
        h = hashlib.sha256()
        with open(path / name, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        assert h.hexdigest() == sha, f"{name}: the download differs from the hub's hash"
    (path / "verified.json").write_text(json.dumps({"repo": repo, "revision": revision, "sha256": want}, indent=1))
    volume.commit()
    print(f"verified {len(want)} files of {repo}@{revision}")


app = modal.App("organism-demo")
volume = modal.Volume.from_name("organism-weights", create_if_missing=True)
server_image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.35.0").run_function(
    fetch_weights, volumes={WEIGHTS: volume}, cpu=4.0, memory=8192, timeout=4 * 3600,
    kwargs={"repo": MODEL["repo"], "revision": MODEL["revision"]})
demo_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.11.0", "numpy", "pyyaml", "requests", "transformers==4.57.1", "fastapi", "uvicorn", "huggingface_hub")
if modal.is_local():
    demo_image = demo_image.add_local_dir(bundle(), "/app", copy=True)


@app.function(image=server_image, gpu=MODEL["gpu"], cpu=4.0, memory=32 * 1024, volumes={WEIGHTS: volume}, secrets=[config],
              timeout=DAY, max_containers=1, scaledown_window=300)
@modal.concurrent(max_inputs=64)
@modal.web_server(8000, startup_timeout=1800)
def core() -> None:
    model = settings(os.environ)["model"]
    path = folder(model["repo"], model["revision"])
    assert Path(path, "verified.json").exists(), "the weights are missing from the volume: deploy again"
    print(f"serving {model['repo']}@{model['revision']}", flush=True)
    subprocess.Popen(["vllm", "serve", path, "--served-model-name", model["name"], "--max-model-len", "16384",
                      "--gpu-memory-utilization", "0.92", "--seed", "0", "--port", "8000",
                      "--api-key", os.environ["ORGANISM_SERVER_KEY"]])


@app.function(image=demo_image, gpu=TRAIN_GPU, cpu=2.0, memory=16 * 1024, secrets=[config], timeout=DAY, max_containers=1,
              scaledown_window=900)
@modal.concurrent(max_inputs=100)
@modal.web_server(8000, startup_timeout=600)
def page() -> None:
    """The chat page. It holds everything in memory (organs included): one container, gone 15 minutes after the last request.
    An open page polls, so keep the tab open while a build runs."""
    model = settings(os.environ)["model"]
    key, code = os.environ.pop("ORGANISM_SERVER_KEY"), os.environ.pop("ORGANISM_ACCESS_CODE")
    env = {**os.environ, "PYTHONPATH": "/app", "PYTHONUNBUFFERED": "1", "ORGANISM_DEMO_CODE": code}
    proc = subprocess.Popen([sys.executable, "-u", "-m", "organism.demo.server", "--out", "/root/organism_out",
                             "--core-url", core.get_web_url() + "/v1", "--core-model", model["name"],
                             "--core-label", model["label"], "--port", "8000", "--host", "0.0.0.0"],
                            cwd="/app", env=env, stdin=subprocess.PIPE, text=True)
    proc.stdin.write(key + "\n")
    proc.stdin.close()


@app.local_entrypoint()
def show() -> None:
    print(f"core: {MODEL['label']} on {MODEL['gpu']} ({MODEL['license']}); training on {TRAIN_GPU}")
    print("deploy with: modal deploy deploy/modal_app.py")
