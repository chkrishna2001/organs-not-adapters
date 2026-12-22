"""OllamaCloudCore: pin checks, request shape, retries, stats. No network."""
from types import SimpleNamespace

import pytest

from organism.core.ollama_cloud_core import OllamaCloudCore, PinChanged

PIN = {"name": "kimi-k3", "digest": "d1", "modified_at": "2026-07-27T08:00:00-07:00"}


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

    def __init__(self, models, chats):
        self.models, self.chats, self.posts = models, list(chats), []

    def get(self, url, **kw):
        return FakeResp(200, {"models": self.models})

    def post(self, url, json=None, **kw):
        self.posts.append(json)
        return self.chats.pop(0)


def make(monkeypatch, models=None, chats=(), digest="d1"):
    fake = FakeRequests(models if models is not None else [PIN], chats)
    monkeypatch.setattr("time.sleep", lambda s: None)
    cfg = SimpleNamespace(model_name="kimi-k3", ollama_digest=digest, ollama_modified_at=PIN["modified_at"])
    core = OllamaCloudCore.__new__(OllamaCloudCore)
    import threading
    core._requests, core.host, core._key, core._lock = fake, "h", "k", threading.Lock()
    core.model_name, core.parallel_batches = "kimi-k3", 2
    core.stats = {"calls": 0, "retries": 0, "failures": 0, "latency_s": [], "prompt_tokens": 0, "output_tokens": 0}
    core._pin = {"tag": "kimi-k3", "digest": cfg.ollama_digest, "modified_at": cfg.ollama_modified_at}
    return core, fake


def test_request_shape_and_stats(monkeypatch):
    ok = FakeResp(200, {"message": {"content": " B "}, "prompt_eval_count": 5, "eval_count": 1})
    core, fake = make(monkeypatch, chats=[ok, ok])
    assert core.generate("p", temperature=0.0, max_new_tokens=4) == "B"
    body = fake.posts[0]
    assert body["think"] is False and body["options"] == {"temperature": 0.0, "num_predict": 4, "seed": 0}
    core.generate("p", temperature=0.8, max_new_tokens=9)
    assert "seed" not in fake.posts[1]["options"]
    s = core.stats_summary()
    assert s["calls"] == 2 and s["prompt_tokens"] == 10 and s["output_tokens"] == 2


def test_retries_then_succeeds_and_gives_up(monkeypatch):
    ok = FakeResp(200, {"message": {"content": "A"}})
    core, _ = make(monkeypatch, chats=[FakeResp(429), FakeResp(503), ok])
    assert core.generate("p") == "A" and core.stats["retries"] == 2
    core, _ = make(monkeypatch, chats=[FakeResp(500)] * 6)
    with pytest.raises(RuntimeError):
        core.generate("p")
    assert core.stats["failures"] == 1


def test_pin_change_detected(monkeypatch):
    core, _ = make(monkeypatch)
    assert core.check_pinned()["digest"] == "d1"
    core, _ = make(monkeypatch, models=[{**PIN, "digest": "d2"}])
    with pytest.raises(PinChanged):
        core.assert_weights_unchanged()
    core, _ = make(monkeypatch, models=[])
    with pytest.raises(PinChanged):
        core.check_pinned()


def test_generate_many_order(monkeypatch):
    chats = [FakeResp(200, {"message": {"content": "x"}})] * 3
    core, _ = make(monkeypatch, chats=chats)
    assert core.generate_many(["a", "b", "c"]) == ["x", "x", "x"]
