"""A core served by an OpenAI-compatible vLLM server (a bigger model than one T4 holds, on another machine). It offers what the
agent loop needs of any core: chat, generate_many, count_tokens. Its weights are on the server, so the page says which model
answers and that its weights are not checked by this process. The key lives in this object's memory only: it is never put in
the environment (the sandbox self-test scans every process's environment for secrets), a file or the log.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 522, 524}


class RemoteCoreError(RuntimeError):
    """The server did not answer after every retry."""


class RemoteChatCore:
    remote = True

    def __init__(self, base_url: str, model: str, key: str, workers: int = 8, retries: int = 12, timeout_s: float = 300.0,
                 sleep=time.sleep):
        assert key, "no key"
        self.base_url, self.model_name, self._key = base_url.rstrip("/"), model, key      # base_url ends in /v1
        self.root = self.base_url.removesuffix("/v1")                                   # /tokenize lives outside /v1
        self.workers, self.retries, self.timeout_s, self._sleep = workers, retries, timeout_s, sleep
        self.calls = 0

    def _request(self, path: str, body: dict) -> dict:
        last = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request((self.root if path == "/tokenize" else self.base_url) + path, json.dumps(body).encode(),
                                         {"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:       # noqa: S310 -- the server we were told
                    return json.loads(r.read())
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code}"
                if exc.code not in RETRY_STATUS:
                    raise RemoteCoreError(f"{path}: {last}") from None
            except (urllib.error.URLError, OSError, ValueError) as exc:
                last = type(exc).__name__
            self._sleep(min(5.0 * 2 ** attempt, 60.0))
        raise RemoteCoreError(f"{path}: no answer after {self.retries + 1} tries ({last})")

    def chat(self, messages: list, max_new_tokens: int, temperature: float) -> str:
        self.calls += 1
        out = self._request("/chat/completions", {"model": self.model_name, "messages": messages,
                                                     "max_tokens": max_new_tokens, "temperature": temperature})
        return out["choices"][0]["message"]["content"].strip()

    def generate_many(self, prompts: list, temperature: float = 0.0, max_new_tokens: int = 256) -> list:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self.chat([{"role": "user", "content": p}], max_new_tokens, temperature), prompts))

    def count_tokens(self, text: str) -> int:
        try:
            return int(self._request("/tokenize", {"model": self.model_name, "prompt": text})["count"])
        except RemoteCoreError:                # a hosted API without vLLM's /tokenize: the loop only budgets with the count
            return len(text) // 3

    def wait_ready(self, say=lambda text: None, minutes: float = 30.0) -> None:
        """A server that scaled to zero wakes on its first request, which can take minutes (the weights load from disk)."""
        end, started = time.time() + minutes * 60, time.time()
        while time.time() < end:
            say(f"waking the core's server: {int(time.time() - started)} s so far (a cold start takes a few minutes)")
            req = urllib.request.Request(self.base_url + "/models", headers={"Authorization": "Bearer " + self._key})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:          # noqa: S310
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            self._sleep(5)
        raise RemoteCoreError(f"the core's server did not wake within {minutes:.0f} minutes")
