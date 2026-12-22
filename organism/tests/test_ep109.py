"""Ep109: the router core (no money, gives up when the router is exhausted) and the two-task configuration."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from organism.core import budgeted_hosted_core as b
from organism.core import router_core as r
from organism.core.core_config import load_core_config


class _Reply:
    def __init__(self, status, content=""):
        self.status_code, self.text, self._content = status, "x", content

    def json(self):
        return {"model": "m", "choices": [{"message": {"content": self._content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    def raise_for_status(self):
        pass


def test_router_core_charges_nothing_and_ends_the_run_when_calls_keep_failing(monkeypatch):
    monkeypatch.setattr(b.BudgetedHostedCore, "resolve_pin", lambda self: {"tag": self.model_name, "base_url": self.host})
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    core = r.RouterCore(load_core_config("router-llama-3-3-70b"), r.FreeLedger(1e9), api_key="k")
    sent = []

    class Requests:
        ConnectionError, Timeout = core._requests.ConnectionError, core._requests.Timeout

    Requests.post = staticmethod(lambda url, **kw: (sent.append(kw["json"]), _Reply(200, "B"))[1])
    core._requests = Requests
    assert core.generate("q", 0.0, 4) == "B"
    assert "usage" not in sent[0] and "provider" not in sent[0] and core.ledger.total == 0.0
    Requests.post = staticmethod(lambda url, **kw: _Reply(429))
    for _ in range(r.GIVE_UP_AFTER - 1):
        with pytest.raises(RuntimeError):
            core.generate("q", 0.0, 4)
    with pytest.raises(b.BudgetExhausted) as exc:
        core.generate("q", 0.0, 4)
    assert exc.value.scope == "run" and core.ledger.left == 0.0


def test_each_run_learns_one_copy_and_one_choose_task():
    import lifecycle_ep109_run as k109
    from organism.eval import company_tasks as ct

    ids = [i for i, _o in k109.RUNS.values()]
    assert len(set(ids)) == 2 and 280 not in ids
    for _i, order in k109.RUNS.values():
        assert order[0] in ct.COPY and order[1] in ct.CHOOSE
