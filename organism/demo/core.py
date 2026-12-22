"""Loads the demo's core with the progress a person needs: download with sizes, checksums, then the GPU.

By default the core is Qwen2.5-7B-Instruct in 4-bit AWQ, the only 7B form that fits one T4 beside organ training. Every episode
and the evidence run used the same model in fp16, so this core is a different, unmeasured one; the chat says so. Bigger GPUs can
take another core (organism/demo/gpu.py); the launcher passes the choice in ORGANISM_DEMO_CORE.
"""
from __future__ import annotations

import dataclasses
import os
import threading
from pathlib import Path

from organism.agent.core_api import ChatCore
from organism.core import core_config as cc
from organism.demo import gpu
from organism.demo.state import DemoState

CORE_KEY = os.environ.get("ORGANISM_DEMO_CORE", "") or gpu.DEFAULT_KEY


def _dir_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file() and not f.is_symlink():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def download(state: DemoState, cfg: cc.CoreConfig) -> None:
    """Fetches the weights, showing how many GB have arrived."""
    from huggingface_hub import HfApi, constants

    total = None
    try:
        info = HfApi().model_info(cfg.model_name, files_metadata=True)
        total = sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))
    except Exception as exc:  # noqa: BLE001 -- only the total is missing from the progress line
        print(f"could not read the model size: {exc!r}", flush=True)
    cache = Path(constants.HF_HUB_CACHE) / ("models--" + cfg.model_name.replace("/", "--"))
    done = threading.Event()

    def watch() -> None:
        while not done.wait(3):
            got = _dir_bytes(cache) / 1e9 if cache.exists() else 0.0
            state.set_status("downloading the core's weights", f"{got:.1f} GB" + (f" of {total / 1e9:.1f} GB" if total else ""))

    threading.Thread(target=watch, daemon=True).start()
    try:
        cc.snapshot_dir(cfg.model_name)
    finally:
        done.set()


def load(state: DemoState):
    """Returns (context manager, ChatCore, raw core). The caller enters the context manager's __exit__ when done."""
    choice = gpu.BY_KEY[CORE_KEY]
    cfg = cc.load_core_config(CORE_KEY)
    if choice.share:      # beside organ training on this GPU; the weight checks below are unchanged
        cfg = dataclasses.replace(cfg, gpu_memory_utilization=choice.share, max_model_len=16384, parallel_batches=24)
    state.emit("system", "Loading the core", f"{choice.label}. {choice.tested} Weights are downloaded, their checksums "
               "checked, then they are loaded onto the GPU; the weights are never changed.")
    state.set_status("downloading the core's weights")
    download(state, cfg)
    state.set_status("checking checksums and loading the core onto the GPU", "a few minutes")
    context = cc.verified_core(cfg, log=lambda event, **kw: print(f"{event}: {kw.get('model_name', '')}", flush=True))
    core = context.__enter__()
    return context, ChatCore(core), core
