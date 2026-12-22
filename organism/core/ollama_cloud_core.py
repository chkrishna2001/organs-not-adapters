"""Ollama-cloud backend for the frozen core (Episode 81; user-approved).

Same FrozenCore interface and prompts as the local backends; only the generation engine
changes: each prompt is one `/api/chat` call to a hosted model. There are no local weights
to hash, so "frozen" means a pinned tag:

  * `tag` + `digest` + `modified_at` are pinned in core.yaml and re-read from the cloud
    library (`/api/tags`) at load, by `check_pinned()` (the runner calls it before and
    after every cell) and by `assert_weights_unchanged()` at the end of the run. Any
    drift raises PinChanged; the runner marks the affected cell INVALID.
  * `weight_hash` is the sha256 of "tag|digest|modified_at", not a weight hash.
  * Sampling settings are fixed and recorded (`sampling_settings()`): extended reasoning
    off (`think: false`), temperature as the caller passes it (0.0 decisions, 0.8
    amplify), seed 0 for greedy calls, `num_predict` = the caller's max_new_tokens.
  * `probe()` runs a fixed greedy prompt and returns its raw output, so a run can log it
    at start and end.
Call statistics (count, latency, tokens, retries) are kept for the cost/latency report.
The key is read from OLLAMA_API_KEY and never logged.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from organism.core.frozen_core import FrozenCore, WeightIntegrityError

HOST = "https://ollama.com"
PROBE_PROMPT = "Pick one: A) continue training, B) stop training, C) extend training. Answer with a single letter."
RETRY_STATUS = (429, 500, 502, 503, 504)
MAX_RETRIES = 5
REQUEST_TIMEOUT_S = 300


class PinChanged(WeightIntegrityError):
    """The cloud tag no longer resolves to the pinned digest / modified_at."""


class OllamaCloudCore(FrozenCore):
    def __init__(self, config, parallel_batches: int = 8, host: str = HOST, api_key: Optional[str] = None):
        import requests  # noqa: PLC0415

        self._requests = requests
        self.model_name = config.model_name
        self.host = host
        self.device = "ollama-cloud"
        self.device_map = None
        self.model = None
        self.tokenizer = None
        self.parallel_batches = parallel_batches
        self._key = api_key or os.environ.get("OLLAMA_API_KEY")
        if not self._key:
            raise RuntimeError("OLLAMA_API_KEY is not set")
        self._pin = {"tag": config.model_name, "digest": config.ollama_digest, "modified_at": config.ollama_modified_at}
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "retries": 0, "failures": 0, "latency_s": [], "prompt_tokens": 0, "output_tokens": 0}
        live = self.resolve_pin()
        if config.ollama_digest and live != self._pin:
            raise PinChanged(f"pinned {self._pin}, cloud library has {live}")
        self._pin = live
        self._initial_hash = self._pin_hash(live)

    # ---- pin
    @staticmethod
    def _pin_hash(pin: dict) -> str:
        return hashlib.sha256(f"{pin['tag']}|{pin['digest']}|{pin['modified_at']}".encode()).hexdigest()

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._key}"}

    def resolve_pin(self) -> dict:
        r = self._requests.get(f"{self.host}/api/tags", headers=self._headers(), timeout=60)
        r.raise_for_status()
        for m in r.json().get("models", []):
            if m.get("name") == self.model_name:
                return {"tag": m["name"], "digest": m["digest"], "modified_at": m["modified_at"]}
        raise PinChanged(f"{self.model_name} is not in the cloud library any more")

    def check_pinned(self) -> dict:
        live = self.resolve_pin()
        if live != self._pin:
            raise PinChanged(f"pinned {self._pin}, cloud library now has {live}")
        return live

    @property
    def pin(self) -> dict:
        return dict(self._pin)

    def assert_weights_unchanged(self) -> None:
        self.check_pinned()

    def sampling_settings(self) -> dict:
        return {"think": False, "temperature_decisions": 0.0, "temperature_amplify": 0.8, "seed_greedy": 0,
                "num_predict": "caller max_new_tokens", "top_p": "model default", "top_k": "model default"}

    # ---- generation
    def _chat(self, prompt: str, temperature: float, max_new_tokens: int) -> str:
        options = {"temperature": temperature, "num_predict": max_new_tokens}
        if temperature <= 0:
            options["seed"] = 0
        body = {"model": self.model_name, "stream": False, "think": False,
                "messages": [{"role": "user", "content": prompt}], "options": options}
        last = None
        for attempt in range(MAX_RETRIES + 1):
            t0 = time.time()
            try:
                r = self._requests.post(f"{self.host}/api/chat", headers=self._headers(), json=body,
                                        timeout=REQUEST_TIMEOUT_S)
                if r.status_code in RETRY_STATUS:
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                else:
                    r.raise_for_status()
                    j = r.json()
                    with self._lock:
                        self.stats["calls"] += 1
                        self.stats["latency_s"].append(round(time.time() - t0, 3))
                        self.stats["prompt_tokens"] += j.get("prompt_eval_count") or 0
                        self.stats["output_tokens"] += j.get("eval_count") or 0
                    return (j.get("message", {}).get("content") or "").strip()
            except (self._requests.ConnectionError, self._requests.Timeout) as exc:
                last = repr(exc)
            with self._lock:
                self.stats["retries"] += 1
            time.sleep(min(2 ** attempt, 30))
        with self._lock:
            self.stats["failures"] += 1
        raise RuntimeError(f"ollama cloud call failed after {MAX_RETRIES} retries: {last}")

    def generate(self, prompt: str, temperature: float = 0.0, max_new_tokens: int = 256) -> str:
        return self._chat(prompt, temperature, max_new_tokens)

    def generate_many(self, prompts_: list[str], temperature: float = 0.0, max_new_tokens: int = 256) -> list[str]:
        if not prompts_:
            return []
        with ThreadPoolExecutor(max_workers=max(1, self.parallel_batches)) as pool:
            return list(pool.map(lambda p: self.generate(p, temperature=temperature, max_new_tokens=max_new_tokens),
                                 prompts_))

    def probe(self) -> str:
        return self.generate(PROBE_PROMPT, temperature=0.0, max_new_tokens=4)

    def stats_summary(self) -> dict:
        lat = sorted(self.stats["latency_s"])
        pct = (lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]) if lat else (lambda q: None)
        return {"calls": self.stats["calls"], "retries": self.stats["retries"], "failures": self.stats["failures"],
                "latency_p50_s": pct(0.5), "latency_p95_s": pct(0.95), "prompt_tokens": self.stats["prompt_tokens"],
                "output_tokens": self.stats["output_tokens"]}
