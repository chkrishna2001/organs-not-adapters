"""OpenAICompatCore: request shape, empty-content handling, pin/echo drift, retries. No network."""
import threading

import pytest

from organism.core.ollama_cloud_core import PinChanged
from organism.core.openai_compat_core import OpenAICompatCore


class FakeResp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body, self.text = status, body or {}, "x"

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeRequests:
    ConnectionError = ConnectionError
    Timeout = TimeoutError

    def __init__(self, listed, chats):
        self.listed, self.chats, self.posts = listed, list(chats), []

    def get(self, url, **kw):
        assert url.endswith("/models")
        return FakeResp(200, {"data": [{"id": i} for i in self.listed]})

    def post(self, url, json=None, **kw):
        assert url.endswith("/chat/completions")
        self.posts.append(json)
        return self.chats.pop(0)


def ok(text, model="m", fp=None):
    return FakeResp(200, {"model": model, "system_fingerprint": fp, "choices": [{"message": {"content": text}}],
                          "usage": {"prompt_tokens": 3, "completion_tokens": 1}})


def make(monkeypatch, listed=("m",), chats=()):
    fake = FakeRequests(listed, chats)
    monkeypatch.setattr("time.sleep", lambda s: None)
    core = OpenAICompatCore.__new__(OpenAICompatCore)
    core._requests, core.host, core._key, core._lock = fake, "http://h/v1", "k", threading.Lock()
    core.model_name, core.parallel_batches, core.echoed = "m", 2, set()
    core.reasoning_allowance = 0
    core.stats = {"calls": 0, "retries": 0, "failures": 0, "latency_s": [], "prompt_tokens": 0, "output_tokens": 0}
    core._pin = core.resolve_pin()
    return core, fake


def test_request_shape_and_greedy_seed(monkeypatch):
    core, fake = make(monkeypatch, chats=[ok(" B \n"), ok("x")])
    assert core.generate("p", temperature=0.0, max_new_tokens=4) == "B"
    assert fake.posts[0] == {"model": "m", "messages": [{"role": "user", "content": "p"}], "temperature": 0.0,
                             "max_tokens": 4, "stream": False, "seed": 0}
    core.generate("p", temperature=0.8, max_new_tokens=9)
    assert "seed" not in fake.posts[1] and fake.posts[1]["max_tokens"] == 9
    assert core.stats_summary()["prompt_tokens"] == 6


def test_empty_content_is_empty_string_not_crash(monkeypatch):
    core, _ = make(monkeypatch, chats=[FakeResp(200, {"choices": [{"message": {"content": None}}]})])
    assert core.generate("p") == ""


def test_retry_on_429_then_success_and_exhaustion(monkeypatch):
    core, fake = make(monkeypatch, chats=[FakeResp(429), ok("A")])
    assert core.generate("p") == "A" and core.stats["retries"] == 1
    core2, _ = make(monkeypatch, chats=[FakeResp(429)] * 6)
    with pytest.raises(RuntimeError, match="after 5 retries"):
        core2.generate("p")
    assert core2.stats["failures"] == 1


def test_unlisted_alias_and_echo_drift_raise_pin_changed(monkeypatch):
    core, fake = make(monkeypatch, chats=[ok("A", model="m-v1"), ok("A", model="m-v2")])
    core.generate("p")
    core.check_pinned()
    core.generate("p")
    with pytest.raises(PinChanged):
        core.check_pinned()
    core3, fake3 = make(monkeypatch)
    fake3.listed = ["other"]
    with pytest.raises(PinChanged):
        core3.check_pinned()


def test_reasoning_allowance_raises_budget_only(monkeypatch):
    core, fake = make(monkeypatch, chats=[ok("B")])
    core.reasoning_allowance = 100
    assert core.generate("p", temperature=0.0, max_new_tokens=4) == "B"
    assert fake.posts[0]["max_tokens"] == 104
