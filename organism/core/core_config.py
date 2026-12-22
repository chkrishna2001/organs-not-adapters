"""Which frozen core to load, and weight-integrity checks around every run.

`load_core_config()` resolves organism/configs/core.yaml (env override
ORGANISM_CORE_MODEL = a `known_cores` key). `verified_core()` is the run wrapper:
before loading it checks every safetensors file of the snapshot against the pinned
sha256; after the run it re-checks the files and the in-memory state-dict hash
(FrozenCore.assert_weights_unchanged). Any mismatch raises CoreWeightMismatch.
"""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import yaml

CORE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "core.yaml"


class CoreWeightMismatch(RuntimeError):
    pass


@dataclass
class CoreConfig:
    key: str
    model_name: str
    dtype: str
    device_map: Optional[str]
    safetensors_sha256: dict[str, str]
    backend: str = "hf"  # "hf" (transformers generate) or "vllm"
    parallel_batches: int = 1
    gpu_memory_utilization: float = 0.80  # vLLM only; leaves room to train organs on the same GPUs
    ollama_digest: str = ""  # backend "ollama_cloud" only: pinned library digest / modified_at (see ollama_cloud_core)
    ollama_modified_at: str = ""
    reasoning_allowance: int = 0  # backend "openai_compat": extra max_tokens for hidden-reasoning models
    base_url: str = ""  # backend "openai_compat" only: OpenAI-schema gateway root (see openai_compat_core)
    max_model_len: int = 4096  # vLLM only: prompt plus output tokens per request
    chat_template_kwargs: Optional[dict] = None  # vLLM only, e.g. {"enable_thinking": False}: part of the text interface
    llm_kwargs: Optional[dict] = None  # vLLM only: further arguments of vllm.LLM a model needs


def load_core_config(key: Optional[str] = None, path: Path = CORE_CONFIG_PATH) -> CoreConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    key = key or os.environ.get("ORGANISM_CORE_MODEL") or raw["default"]
    if key not in raw["known_cores"]:
        raise KeyError(f"unknown core {key!r}; known: {sorted(raw['known_cores'])}")
    c = raw["known_cores"][key]
    return CoreConfig(key=key, model_name=c["model_name"], dtype=c["dtype"], device_map=c.get("device_map"),
                      safetensors_sha256=dict(c.get("safetensors_sha256") or {}),
                      backend=os.environ.get("ORGANISM_CORE_BACKEND") or c.get("backend", "hf"),
                      parallel_batches=int(c.get("parallel_batches", 1)),
                      gpu_memory_utilization=float(c.get("gpu_memory_utilization", 0.80)),
                      ollama_digest=str(c.get("ollama_digest", "")), ollama_modified_at=str(c.get("ollama_modified_at", "")),
                      base_url=str(c.get("base_url", "")), max_model_len=int(c.get("max_model_len", 4096)),
                      reasoning_allowance=int(c.get("reasoning_allowance", 0)),
                      chat_template_kwargs=dict(c.get("chat_template_kwargs") or {}),
                      llm_kwargs=dict(c.get("llm_kwargs") or {}))


def snapshot_dir(model_name: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))


def safetensors_hashes(directory: Path) -> dict[str, str]:
    out = {}
    for f in sorted(Path(directory).glob("*.safetensors")):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        out[f.name] = h.hexdigest()
    return out


def check_files(cfg: CoreConfig, directory: Path, when: str) -> dict[str, str]:
    got = safetensors_hashes(directory)
    if not got:
        raise CoreWeightMismatch(f"{when}: no safetensors files in {directory}")
    if cfg.safetensors_sha256 and got != cfg.safetensors_sha256:
        raise CoreWeightMismatch(f"{when}: {cfg.model_name} safetensors differ from the pinned hashes: {got}")
    return got


@contextmanager
def verified_core(key: Optional[str] = None, log: Optional[Callable[..., None]] = None) -> Iterator:
    """Load the configured core with weight checks before and after the run:

        with verified_core(log=logger.log) as core:
            ...  # the run
    """
    from organism.core.frozen_core import FrozenCore

    cfg = key if isinstance(key, CoreConfig) else load_core_config(key)
    if cfg.backend in ("ollama_cloud", "openai_compat"):
        if cfg.backend == "openai_compat":
            from organism.core.openai_compat_core import OpenAICompatCore as _HostedCore
        else:
            from organism.core.ollama_cloud_core import OllamaCloudCore as _HostedCore
        # Hosted model: "frozen" = pinned tag + digest, re-checked at the end (no local weights).
        core = _HostedCore(cfg, parallel_batches=cfg.parallel_batches)
        if log:
            log("core_verified_before", core_key=cfg.key, model_name=cfg.model_name, backend=cfg.backend,
                parallel_batches=cfg.parallel_batches, pin=core.pin, sampling=core.sampling_settings(),
                state_dict_sha256_at_load=core.weight_hash)
        yield core
        core.assert_weights_unchanged()
        if log:
            log("core_verified_after", pin_unchanged=True, pin=core.pin, call_stats=core.stats_summary())
        return
    snap = snapshot_dir(cfg.model_name)
    before = check_files(cfg, snap, "before run")
    if cfg.backend == "vllm":
        from organism.core.vllm_core import VLLMFrozenCore

        core = VLLMFrozenCore(cfg, str(snap), parallel_batches=cfg.parallel_batches,
                              gpu_memory_utilization=cfg.gpu_memory_utilization, max_model_len=cfg.max_model_len)
    else:
        core = FrozenCore(config=cfg, snapshot_path=str(snap))
        core.parallel_batches = cfg.parallel_batches
    if log:
        log("core_verified_before", core_key=cfg.key, model_name=cfg.model_name, dtype=cfg.dtype, backend=cfg.backend,
            parallel_batches=cfg.parallel_batches,
            device_map=cfg.device_map, device=core.device, safetensors_sha256=before,
            state_dict_sha256_at_load=core.weight_hash)
    yield core
    core.assert_weights_unchanged()
    after = check_files(cfg, snap, "after run")
    if after != before:
        raise CoreWeightMismatch("safetensors files changed during the run")
    if log:
        log("core_verified_after", state_dict_unchanged=True, safetensors_sha256=after)
