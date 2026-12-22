"""OpenAI-compatible hosted backend for the frozen core (Episode 83 baseline; user-approved).

Same FrozenCore interface and prompts as OllamaCloudCore; only the wire format differs: each
prompt is one `POST {base_url}/chat/completions` (OpenAI schema) to a router/gateway model alias.
There are no local weights and no library digest, so "frozen" is weaker than for a pinned
Ollama tag and is stated as such:

  * the pin is {tag: model alias, base_url, listed: True}; `check_pinned()` re-reads
    `{base_url}/models` and raises PinChanged if the alias is no longer listed;
  * the `model` / `system_fingerprint` echoed by the gateway on every call are recorded, and
    `check_pinned()` raises PinChanged if more than one distinct echoed id is seen;
  * `weight_hash` is sha256 of "tag|base_url", not a weight hash. A gateway can re-point an
    alias to another backend without changing either, so the start/end `probe()` output and the
    echoed ids are the only drift evidence (reported, not proof of identity).
Sampling: temperature as the caller passes it, `max_tokens` = the caller's max_new_tokens plus
`reasoning_allowance` (config; 0 for a non-reasoning model), seed 0 for greedy calls. A hidden-reasoning
model (nemotron: ~166 reasoning tokens to answer one letter) returns EMPTY content at max_tokens=4,
so it needs an allowance; the allowance only raises the budget, the content is not truncated. The key is read from AIR_API_KEY and never logged.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from typing import Optional

from organism.core.ollama_cloud_core import (
    MAX_RETRIES, REQUEST_TIMEOUT_S, RETRY_STATUS, OllamaCloudCore, PinChanged,
)


class OpenAICompatCore(OllamaCloudCore):
    def __init__(self, config, parallel_batches: int = 8, base_url: Optional[str] = None,
                 api_key: Optional[str] = None):
        import requests  # noqa: PLC0415

        self._requests = requests
        self.model_name = config.model_name
        self.host = (base_url or getattr(config, "base_url", "") or "").rstrip("/")
        if not self.host:
            raise RuntimeError("openai_compat core needs base_url")
        self.device = "openai-compat"
        self.device_map = None
        self.model = None
        self.tokenizer = None
        self.parallel_batches = parallel_batches
        self.reasoning_allowance = int(getattr(config, "reasoning_allowance", 0) or 0)
        self._key = api_key or os.environ.get("AIR_API_KEY")
        if not self._key:
            raise RuntimeError("AIR_API_KEY is not set")
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "retries": 0, "failures": 0, "latency_s": [], "prompt_tokens": 0, "output_tokens": 0}
        self.echoed: set[tuple] = set()
        self._pin = self.resolve_pin()
        self._initial_hash = self._pin_hash(self._pin)

    @staticmethod
    def _pin_hash(pin: dict) -> str:
        return hashlib.sha256(f"{pin['tag']}|{pin['base_url']}".encode()).hexdigest()

    def resolve_pin(self) -> dict:
        r = self._requests.get(f"{self.host}/models", headers=self._headers(), timeout=60)
        r.raise_for_status()
        if self.model_name not in {m.get("id") for m in r.json().get("data", [])}:
            raise PinChanged(f"{self.model_name} is not listed by {self.host}/models any more")
        return {"tag": self.model_name, "base_url": self.host, "listed": True}

    def check_pinned(self) -> dict:
        live = self.resolve_pin()
        with self._lock:
            if len(self.echoed) > 1:
                raise PinChanged(f"gateway echoed more than one model id / fingerprint: {sorted(self.echoed)}")
        return live

    def sampling_settings(self) -> dict:
        return {"temperature_decisions": 0.0, "temperature_amplify": 0.8, "seed_greedy": 0,
                "max_tokens": f"caller max_new_tokens + {self.reasoning_allowance}", "top_p": "model default", "reasoning": "none requested",
                "echoed_ids": sorted(self.echoed)}

    def _chat(self, prompt: str, temperature: float, max_new_tokens: int) -> str:
        body = {"model": self.model_name, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": max_new_tokens + self.reasoning_allowance, "stream": False}
        if temperature <= 0:
            body["seed"] = 0
        last = None
        for attempt in range(MAX_RETRIES + 1):
            t0 = time.time()
            try:
                r = self._requests.post(f"{self.host}/chat/completions", headers=self._headers(), json=body,
                                        timeout=REQUEST_TIMEOUT_S)
                if r.status_code in RETRY_STATUS:
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                else:
                    r.raise_for_status()
                    j = r.json()
                    usage = j.get("usage") or {}
                    with self._lock:
                        self.stats["calls"] += 1
                        self.stats["latency_s"].append(round(time.time() - t0, 3))
                        self.stats["prompt_tokens"] += usage.get("prompt_tokens") or 0
                        self.stats["output_tokens"] += usage.get("completion_tokens") or 0
                        self.echoed.add((j.get("model"), j.get("system_fingerprint")))
                    return ((j["choices"][0].get("message") or {}).get("content") or "").strip()
            except (self._requests.ConnectionError, self._requests.Timeout) as exc:
                last = repr(exc)
            with self._lock:
                self.stats["retries"] += 1
            time.sleep(min(2 ** attempt, 30))
        with self._lock:
            self.stats["failures"] += 1
        raise RuntimeError(f"openai-compat call failed after {MAX_RETRIES} retries: {last}")
