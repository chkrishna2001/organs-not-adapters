"""vLLM backend for the frozen core (core-managed lifecycle task; user-approved).

Same FrozenCore interface and prompts; only the generation engine changes:
  * generate_many() runs many prompts as one vLLM batch (tensor parallel over every
    visible GPU), so batched amplify() and the decision calls share one engine;
  * sampling uses the model's own generation_config (top_p / top_k / repetition
    penalty), as the HF backend does implicitly; greedy calls keep the repetition
    penalty, as HF greedy does;
  * vLLM holds its own copy of the weights (possibly split across processes), so the
    in-memory state-dict hash is not available: `weight_hash` is the hash of the
    snapshot's safetensors files instead, re-checked by assert_weights_unchanged().
    Inference never writes weights; core_config.verified_core() also re-checks the
    files against the pinned hashes after every run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import torch

from organism.core.frozen_core import FrozenCore, WeightIntegrityError

DEFAULT_PARALLEL_BATCHES = 16


class VLLMFrozenCore(FrozenCore):
    def __init__(self, config, snapshot_path: str, parallel_batches: int = DEFAULT_PARALLEL_BATCHES,
                 max_model_len: int = 4096, gpu_memory_utilization: float = 0.90, seed: int = 0):
        from vllm import LLM  # noqa: PLC0415 -- optional dependency, GPU kernels only

        self.model_name = config.model_name
        self.dtype = getattr(torch, config.dtype)
        self.device = "cuda"
        self.device_map = f"vllm tp={max(1, torch.cuda.device_count())}"
        self.model = None  # no HF module: vLLM owns the weights
        self._snapshot = Path(snapshot_path)
        self.parallel_batches = parallel_batches
        self.llm = LLM(str(self._snapshot), tensor_parallel_size=max(1, torch.cuda.device_count()),
                       dtype="half" if config.dtype == "float16" else config.dtype,
                       max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization, seed=seed,
                       **(config.llm_kwargs or {}))
        self.chat_template_kwargs = dict(config.chat_template_kwargs or {})
        self.tokenizer = self.llm.get_tokenizer()
        gen = {}
        gc_path = self._snapshot / "generation_config.json"
        if gc_path.exists():
            gen = json.loads(gc_path.read_text(encoding="utf-8"))
        self._top_p = float(gen.get("top_p", 1.0))
        self._top_k = int(gen.get("top_k", -1) or -1)
        self._repetition_penalty = float(gen.get("repetition_penalty", 1.0))
        self._initial_hash = self._compute_state_dict_hash()

    def _compute_state_dict_hash(self) -> str:
        h = hashlib.sha256()
        for f in sorted(self._snapshot.glob("*.safetensors")):
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
        return h.hexdigest()

    def assert_weights_unchanged(self) -> None:
        current = self._compute_state_dict_hash()
        if current != self._initial_hash:
            raise WeightIntegrityError(f"core weight files changed: expected {self._initial_hash}, got {current}")

    def _sampling(self, temperature: float, max_new_tokens: int):
        from vllm import SamplingParams  # noqa: PLC0415

        if temperature > 0:
            return SamplingParams(temperature=temperature, top_p=self._top_p, top_k=self._top_k,
                                  repetition_penalty=self._repetition_penalty, max_tokens=max_new_tokens)
        return SamplingParams(temperature=0.0, repetition_penalty=self._repetition_penalty, max_tokens=max_new_tokens)

    def generate_many(self, prompts_: list[str], temperature: float = 0.0, max_new_tokens: int = 256) -> list[str]:
        if not prompts_:
            return []
        texts = [self.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                    add_generation_prompt=True, **self.chat_template_kwargs)
                 for p in prompts_]
        outs = self.llm.generate(texts, self._sampling(temperature, max_new_tokens), use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outs]

    def generate(self, prompt: str, temperature: float = 0.0, max_new_tokens: int = 256) -> str:
        return self.generate_many([prompt], temperature=temperature, max_new_tokens=max_new_tokens)[0]
