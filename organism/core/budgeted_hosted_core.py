"""A paid hosted core with a spending cap enforced in code (Episode 108; user-approved 2026-12-13: Qwen3 235B on
OpenRouter, at most $3.50 for the run, test calls included). Called directly, not through the AI router: the router
tried 17 other accounts before OpenRouter on every call (25-32 s a call), and the user then gave the notebook the
OpenRouter key.

Same FrozenCore interface and prompts as OpenAICompatCore. Added here:

  * **Spending cap.** Every call reserves its largest possible cost before it is sent and is settled on the cost
    OpenRouter reports for it (`usage.cost`, the price of the provider that served it). The request refuses upstreams
    priced above PRICE_IN / PRICE_OUT, so the reservation is an upper bound. A call with no reported cost, or one that
    timed out, may still have been billed, so its whole reservation stays charged.
  * **Per-phase allowance.** The run opens a phase (a task's learning, or its certification and audit) with its own
    dollar and call limits, so later tasks are not starved.
  * **BudgetExhausted** is a BaseException: no `except Exception` in the harness turns it into an ordinary stage error.
    HTTP 402 (the account has no credit left) raises it too.
  * **Riding out a rate limit (Episode 112, off by default).** With `rate_limit_wait_s` > 0 a call refused with HTTP 429
    is sent again, unchanged, until it has waited that long; the resends belong to the one reserved call, so they cost
    nothing and are not counted against the call limits.
    `max_in_flight` caps the requests sent at once without changing `parallel_batches`.
  * **Errors, timeouts and empty replies** are retried (the plain backend returns an empty reply as an answer).

"Frozen" here is weaker than for local weights: the model id, the base URL and the single echoed model id are pinned;
the upstream provider may differ between calls and is recorded.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Optional

from organism.core.ollama_cloud_core import MAX_RETRIES, PinChanged
from organism.core.openai_compat_core import OpenAICompatCore

PRICE_IN = 0.14e-6      # $ per prompt token, the ceiling sent with every call (Parasail's list price)
PRICE_OUT = 0.825e-6    # $ per completion token, the ceiling (DeepInfra priority's list price)
CHARS_PER_TOKEN = 2.0   # for a reservation only: deliberately high token count
TIMEOUT_S = 180
RETRY_STATUS = (408, 429, 500, 502, 503, 504, 520, 522, 524)
MAYBE_BILLED = (408, 504, 520, 522, 524)   # the upstream may have finished after the reply was given up
EMPTY_RETRIES = 2


class BudgetExhausted(BaseException):
    """`scope` is "run" (the whole cap) or "phase" (this task's share or call limit)."""

    def __init__(self, scope: str, why: str):
        super().__init__(f"{scope}: {why}")
        self.scope, self.why = scope, why


def cost(prompt_tokens: float, completion_tokens: float) -> float:
    return prompt_tokens * PRICE_IN + completion_tokens * PRICE_OUT


class Ledger:
    def __init__(self, cap_usd: float, spent_before_usd: float = 0.0, path: Optional[Path] = None):
        self.cap, self.spent_before = cap_usd, spent_before_usd
        self.spent, self.reserved, self.calls = 0.0, 0.0, 0
        self.path = Path(path) if path else None
        self.phase: Optional[dict] = None
        self.phases: list[dict] = []
        self._lock = threading.Lock()
        self._written = 0.0

    @property
    def total(self) -> float:
        return self.spent_before + self.spent

    @property
    def left(self) -> float:
        return max(0.0, self.cap - self.total)

    def open(self, name: str, usd: float, calls: int) -> None:
        with self._lock:
            self.phase = {"name": name, "usd": usd, "calls_cap": calls, "calls": 0, "spent": 0.0, "stopped": None}
            self.phases.append(self.phase)

    def close(self) -> None:
        with self._lock:
            self.phase = None
        self.save()

    def calls_left(self) -> Optional[int]:
        p = self.phase
        return None if p is None else max(0, p["calls_cap"] - p["calls"])

    def reserve(self, prompt_chars: int, max_tokens: int) -> float:
        most = cost(prompt_chars / CHARS_PER_TOKEN + 20, max_tokens)
        with self._lock:
            p = self.phase
            if self.total + self.reserved + most > self.cap:
                raise BudgetExhausted("run", f"spending cap ${self.cap:.2f} reached (spent ${self.total:.4f})")
            if p is not None:
                if p["calls"] >= p["calls_cap"]:
                    p["stopped"] = "calls"
                    raise BudgetExhausted("phase", f"{p['name']}: all {p['calls_cap']} model calls used")
                if p["spent"] + most > p["usd"]:
                    p["stopped"] = "usd"
                    raise BudgetExhausted("phase", f"{p['name']}: share of ${p['usd']:.3f} used")
                p["calls"] += 1
            self.reserved += most
            self.calls += 1
        return most

    def settle(self, reservation: float, charged: float) -> None:
        with self._lock:
            self.reserved -= reservation
            self.spent += charged
            if self.phase is not None:
                self.phase["spent"] += charged
        if time.time() - self._written > 30:
            self.save()

    def snapshot(self) -> dict:
        with self._lock:
            return {"cap_usd": self.cap, "spent_before_usd": self.spent_before, "spent_usd": round(self.spent, 6),
                    "total_usd": round(self.total, 6), "calls": self.calls, "price_in": PRICE_IN, "price_out": PRICE_OUT,
                    "phases": [dict(p) for p in self.phases]}

    def save(self) -> None:
        if self.path is None:
            return
        self._written = time.time()
        self.path.write_text(json.dumps(self.snapshot()), encoding="utf-8")


class BudgetedHostedCore(OpenAICompatCore):
    rate_limit_wait_s = 0.0                 # > 0: ride out HTTP 429 this long per call (see the module docstring)
    max_in_flight: Optional[int] = None     # requests sent at once; None: as many as parallel_batches

    def __init__(self, config, ledger: Ledger, parallel_batches: int = 32, base_url: Optional[str] = None,
                 api_key: Optional[str] = None):
        self.ledger = ledger
        self._gate = threading.BoundedSemaphore(self.max_in_flight) if self.max_in_flight else None
        super().__init__(config, parallel_batches=parallel_batches, base_url=base_url,
                         api_key=api_key or os.environ.get("OPENROUTER_API_KEY"))
        self.stats.update(empty=0, gave_up_empty=0, maybe_billed=0, statuses={}, providers={}, cost_reported=0,
                          rate_limit_wait_s=0.0)

    def resolve_pin(self) -> dict:
        """The model id must be listed."""
        r = self._requests.get(f"{self.host}/models", headers=self._headers(), timeout=60)
        r.raise_for_status()
        listed = self.model_name in {m.get("id") for m in r.json().get("data", [])}
        if not listed:
            raise PinChanged(f"{self.model_name} is not listed by {self.host}/models any more")
        return {"tag": self.model_name, "base_url": self.host, "listed": listed}

    def _post(self, body: dict):
        return self._requests.post(f"{self.host}/chat/completions", headers=self._headers(), json=body, timeout=TIMEOUT_S)

    def _count(self, key: str, status=None) -> None:
        with self._lock:
            self.stats[key] += 1
            if status is not None:
                self.stats["statuses"][str(status)] = self.stats["statuses"].get(str(status), 0) + 1

    def _send(self, body: dict):
        """The provider's reply. While rate_limit_wait_s lasts, a call refused with 429 is sent again, unchanged."""
        waited, n = 0.0, 0
        while True:
            r = self._post(body)
            if r.status_code != 429 or not self.rate_limit_wait_s:
                return r
            if waited >= self.rate_limit_wait_s:       # given up once: the outer retries do not wait all over again
                self._count("failures")
                raise RuntimeError(f"hosted call still rate-limited after {waited:.0f} s: HTTP 429: {r.text[:200]}")
            self._count("retries", 429)
            pause = min(2 ** min(n, 5), 30) * random.uniform(0.5, 1.5)
            time.sleep(pause)
            waited, n = waited + pause, n + 1
            with self._lock:
                self.stats["rate_limit_wait_s"] += pause

    def _chat(self, prompt: str, temperature: float, max_new_tokens: int) -> str:
        if self._gate is None:
            return self._chat_now(prompt, temperature, max_new_tokens)
        with self._gate:
            return self._chat_now(prompt, temperature, max_new_tokens)

    def _chat_now(self, prompt: str, temperature: float, max_new_tokens: int) -> str:
        max_tokens = max_new_tokens + self.reasoning_allowance
        last, empties = None, 0
        for attempt in range(MAX_RETRIES + 1 + EMPTY_RETRIES):
            body = {"model": self.model_name, "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature + 0.001 * attempt, "max_tokens": max_tokens, "stream": False,
                    "usage": {"include": True},
                    "provider": {"max_price": {"prompt": PRICE_IN * 1e6, "completion": PRICE_OUT * 1e6}}}
            if temperature <= 0 and attempt == 0:
                body.update(temperature=0.0, seed=0)
            held = self.ledger.reserve(len(prompt), max_tokens)
            charged = 0.0
            t0 = time.time()
            try:
                r = self._send(body)
                if r.status_code == 402:
                    raise BudgetExhausted("run", "OpenRouter: no credit left (HTTP 402)")
                if r.status_code in RETRY_STATUS:
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                    if r.status_code in MAYBE_BILLED:
                        charged = held
                        self._count("maybe_billed")
                    self._count("retries", r.status_code)
                else:
                    r.raise_for_status()
                    j = r.json()
                    if not j.get("choices"):      # an upstream error delivered with HTTP 200
                        last = f"no choices: {str(j.get('error'))[:200]}"
                        charged = held
                        self._count("maybe_billed")
                        self._count("retries", "no_choices")
                        raise self._requests.ConnectionError(last)
                    usage = j.get("usage") or {}
                    used_in, used_out = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
                    billed = usage.get("cost")
                    charged = (billed if billed is not None
                               else cost(used_in, used_out) if (used_in or used_out) else held)
                    text = ((j["choices"][0].get("message") or {}).get("content") or "").strip()
                    with self._lock:
                        self.stats["calls"] += 1
                        self.stats["latency_s"].append(round(time.time() - t0, 3))
                        self.stats["prompt_tokens"] += used_in
                        self.stats["output_tokens"] += used_out
                        self.echoed.add((j.get("model"), j.get("system_fingerprint")))
                        self.stats["cost_reported"] += billed is not None
                        name = str(j.get("provider"))
                        self.stats["providers"][name] = self.stats["providers"].get(name, 0) + 1
                    if text:
                        return text
                    self._count("empty")
                    empties += 1
                    if empties > EMPTY_RETRIES:
                        self._count("gave_up_empty")
                        return ""
                    continue
            except (self._requests.ConnectionError, self._requests.Timeout) as exc:
                if not charged:      # not already counted above
                    last = repr(exc)
                    charged = held
                    self._count("maybe_billed")
                    self._count("retries", type(exc).__name__)
            finally:
                self.ledger.settle(held, charged)
            if attempt - empties >= MAX_RETRIES:
                break
            time.sleep(min(2 ** (attempt - empties), 30))
        self._count("failures")
        raise RuntimeError(f"hosted call failed after {MAX_RETRIES} retries: {last}")

    def check_pinned(self) -> dict:
        live = self.resolve_pin()
        with self._lock:
            ids = {m for m, _f in self.echoed}
            if len(ids) > 1:
                raise PinChanged(f"gateway echoed more than one model id: {sorted(map(str, ids))}")
        return live

    def stats_summary(self) -> dict:
        out = super().stats_summary()
        out.update({k: self.stats[k] for k in ("empty", "gave_up_empty", "maybe_billed", "statuses", "providers", "cost_reported")})
        return out
