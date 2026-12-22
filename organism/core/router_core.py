"""A free hosted core through the public AI router (Episode 109; the user, 2026-12-14: "run 2 then after that try
another 2 and see how many tasks it can take"). BudgetedHostedCore's retries, empty-reply handling and call limits,
without money, and without the OpenRouter-only request fields. The router runs on free daily quotas: when calls keep
failing after their retries, the run is over (BudgetExhausted "run") and what finished stays.
"""
from __future__ import annotations

import os
from typing import Optional

from organism.core.budgeted_hosted_core import TIMEOUT_S, BudgetedHostedCore, BudgetExhausted, Ledger

GIVE_UP_AFTER = 3   # calls in a row that failed every retry


class FreeLedger(Ledger):
    """Call limits only: nothing is charged."""

    def settle(self, reservation: float, charged: float) -> None:
        super().settle(reservation, 0.0)


class RouterCore(BudgetedHostedCore):
    def __init__(self, config, ledger: Ledger, parallel_batches: int = 8, base_url: Optional[str] = None,
                 api_key: Optional[str] = None):
        self._in_a_row = 0
        super().__init__(config, ledger, parallel_batches=parallel_batches, base_url=base_url,
                         api_key=api_key or os.environ["AIR_API_KEY"])

    def _post(self, body: dict):
        body = {k: v for k, v in body.items() if k not in ("usage", "provider")}
        return self._requests.post(f"{self.host}/chat/completions", headers=self._headers(), json=body, timeout=TIMEOUT_S)

    def _chat(self, prompt: str, temperature: float, max_new_tokens: int) -> str:
        try:
            text = super()._chat(prompt, temperature, max_new_tokens)
        except RuntimeError as exc:
            with self._lock:
                self._in_a_row += 1
                out = self._in_a_row >= GIVE_UP_AFTER
            if out:
                self.ledger.cap = self.ledger.total     # nothing left: later tasks are not started
                raise BudgetExhausted("run", f"router capacity used up: {str(exc)[:200]}") from exc
            raise
        with self._lock:
            self._in_a_row = 0
        return text
