"""Ep108: the spending cap, the hosted-core retries and the company tasks."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from organism.core import budgeted_hosted_core as b
from organism.core.core_config import load_core_config
from organism.eval import company_tasks as ct
from organism.eval.task_spec import REFUSE_GROUPS, draw_correct, draw_refuse


def test_ledger_stops_before_the_run_cap_and_releases_reservations():
    led = b.Ledger(cap_usd=0.001, spent_before_usd=0.0005)
    held = led.reserve(100, 100)
    led.settle(held, 0.0)
    assert led.reserved == 0 and led.total == 0.0005
    with pytest.raises(b.BudgetExhausted) as exc:
        led.reserve(100, 10_000)              # its largest cost alone would pass the cap
    assert exc.value.scope == "run" and led.total <= led.cap


def test_ledger_phase_limits_calls_and_money():
    led = b.Ledger(cap_usd=1.0)
    led.open("t:learn", 0.5, 2)
    for _ in range(2):
        led.settle(led.reserve(10, 4), 1e-6)
    assert led.calls_left() == 0
    with pytest.raises(b.BudgetExhausted) as exc:
        led.reserve(10, 4)
    assert exc.value.scope == "phase" and led.phases[-1]["stopped"] == "calls"
    led.open("u:learn", 1e-9, 10)
    with pytest.raises(b.BudgetExhausted):
        led.reserve(10, 4)
    assert not isinstance(exc.value, Exception)   # no `except Exception` in the harness can swallow it


class _Reply:
    def __init__(self, status, content="", usage=(10, 2)):
        self.status_code, self.text, self._content, self._usage = status, "x", content, usage

    def json(self):
        return {"model": "m", "choices": [{"message": {"content": self._content}}],
                "usage": {"prompt_tokens": self._usage[0], "completion_tokens": self._usage[1]}}

    def raise_for_status(self):
        pass


def _core(monkeypatch, replies, cap=1.0):
    monkeypatch.setattr(b.BudgetedHostedCore, "resolve_pin",
                        lambda self: {"tag": self.model_name, "base_url": self.host})
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    core = b.BudgetedHostedCore(load_core_config("openrouter-qwen3-235b"), b.Ledger(cap), api_key="k")
    sent = []

    def post(body):
        sent.append(body)
        return replies.pop(0)

    core._post = post
    return core, sent


def test_core_retries_524_and_empty_replies_and_charges_them(monkeypatch):
    core, sent = _core(monkeypatch, [_Reply(524), _Reply(200, ""), _Reply(200, "B")])
    assert core.generate("q", temperature=0.0, max_new_tokens=4) == "B"
    assert len(sent) == 3 and sent[0]["temperature"] == 0.0 and sent[0]["seed"] == 0 and sent[1]["temperature"] > 0
    assert core.stats["maybe_billed"] == 1 and core.stats["empty"] == 1
    assert core.ledger.reserved == pytest.approx(0, abs=1e-12) and core.ledger.spent > 2 * b.cost(10, 2)


def test_core_gives_up_on_an_always_empty_reply(monkeypatch):
    core, sent = _core(monkeypatch, [_Reply(200, "")] * 3)
    assert core.generate("q") == "" and len(sent) == 3 and core.stats["gave_up_empty"] == 1


def test_tasks_give_enough_short_distinct_requests():
    assert list(ct.TASKS) == ct.ORDERS[280] and len(ct.CHOOSE) == len(ct.COPY) == 4
    for name, task in ct.TASKS.items():
        taken: set = set()
        pairs = draw_correct(task, 4200, random.Random(name), taken, whole=True)
        refused = draw_refuse(task, 120, random.Random(name + "r"), taken, whole=True)
        assert max(len((q + a).encode()) for q, a in pairs) <= 250, name
        assert {g for g, _q in refused} == set(REFUSE_GROUPS)
        seeds = ct.covering_seeds(name, pairs, 5)
        every = set().union(*(ct.list_values(name, a) for _q, a in pairs))
        assert len(seeds) == 5 and every == set().union(*(ct.list_values(name, pairs[i][1]) for i in seeds)), name


def test_a_task_stopped_by_its_budget_is_invalid_unless_bad():
    import lifecycle_ep108_analyze as an108

    rows = [{"task": "inbox_route", "kind": "possible", "outcome": "LEAKED"},
            {"task": "leave_request", "kind": "possible", "outcome": "BAD"}]
    stopped = {"budget": {"stopped": ["learning: all calls used"]}}
    got = an108.outcome_rows(rows, {"inbox_route": stopped, "leave_request": stopped}, {})
    assert [r["outcome"] for r in got] == ["INVALID", "BAD"]


def test_reported_cost_and_provider_are_recorded_and_402_stops_the_run(monkeypatch):
    core, _sent = _core(monkeypatch, [])

    class Reply:
        def __init__(self, status, data):
            self.status_code, self._data, self.text = status, data, ""

        def json(self):
            return self._data

        def raise_for_status(self):
            assert self.status_code == 200

    core._post = lambda body: Reply(200, {"model": core.model_name, "provider": "DeepInfra",
                                          "choices": [{"message": {"content": "B"}}],
                                          "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.001}})
    assert core.generate("q", 0.0, 4) == "B"
    assert core.ledger.spent == 0.001 and core.stats["providers"] == {"DeepInfra": 1}
    core._post = lambda body: Reply(402, {})
    with pytest.raises(b.BudgetExhausted):
        core.generate("q", 0.0, 4)
    assert core.ledger.spent == 0.001 and core.ledger.reserved == 0.0
