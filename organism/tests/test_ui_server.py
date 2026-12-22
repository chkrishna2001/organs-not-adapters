"""Phase 5 UI backend: the websocket bridge around the unmodified orchestrator.

Uses a stub core (no model load) and a stub handle_query that drives the same
elicitation hooks the real loop calls, so this checks the server's plumbing --
event streaming, UI round-trips for elicitation, routing-verdict wrapping, auth,
the boot log -- not the loop itself.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


class StubCore:
    model_name = "stub-core"
    device = "cpu"
    weight_hash = "f" * 64

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        return "YES" if "lights" in prompt else "NO"

    def _card_matches(self, query, card):
        return self.generate(query) == "YES"

    def verify(self, query, organ_answer, card):
        return True

    def _compute_state_dict_hash(self):
        return self.weight_hash


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("ORGANISM_DEMO_DIR", str(tmp_path / "demo"))
    monkeypatch.setenv("ORGANISM_UI_TOKEN", "tok")
    sys.path.insert(0, str(REPO))
    import organism.core.frozen_core as fc

    monkeypatch.setattr(fc, "FrozenCore", StubCore)
    sys.modules.pop("ui.server", None)
    srv = importlib.import_module("ui.server")

    def fake_handle_query(query, core, registry, organ_cache, **kw):
        registry.retrieve(query)
        matched = core._card_matches(query, {"name": "smart_home"})
        if matched:
            from organism.loop.orchestrator import HandledQuery

            return HandledQuery(answer='{"cmd": "LIGHT_ON"}', organ="smart_home", routing=None)
        seeds = srv.elicitation.collect_seed_examples(min_k=3)
        kw["logger"].log("seeds_collected", n=len(seeds))
        from organism.loop.orchestrator import HandledQuery

        return HandledQuery(answer=None, organ=None, routing=None)

    monkeypatch.setattr(srv, "handle_query", fake_handle_query)
    yield srv
    sys.modules.pop("ui.server", None)


def _drain_until(ws, pred, limit=200):
    seen = []
    for _ in range(limit):
        ev = ws.receive_json()
        seen.append(ev)
        if pred(ev):
            return ev, seen
    raise AssertionError(f"condition not met; saw {[e.get('type') for e in seen]}")


def test_auth_required(server):
    with TestClient(server.app) as client:
        assert client.get("/").status_code == 403
        assert client.get("/?t=tok").status_code == 200
        assert client.get("/api/state").status_code == 403


def test_query_streams_internals_and_elicitation_round_trip(server):
    with TestClient(server.app) as client:
        for _ in range(100):
            if client.get("/api/state?t=tok").json()["ready"]:
                break
            time.sleep(0.05)
        boot_log = json.loads((Path(server.BOOT_LOG)).read_text())
        assert boot_log[-1]["weight_hash"] == "f" * 64

        with client.websocket_connect("/ws?t=tok") as ws:
            ws.send_json({"type": "query", "text": "Lock the door in the zork"})
            ask, seen = _drain_until(ws, lambda e: e["type"] == "ask")
            assert ask["kind"] == "seeds" and ask["min_k"] == 3
            assert any(e["type"] == "card_verdict" and e["verdict"] == "NO" for e in seen)
            assert any(e["type"] == "retrieval" for e in seen)

            hb, _ = _drain_until(ws, lambda e: e["type"] == "heartbeat")
            assert hb["phase"] == "waiting for you" and hb["core_calls"] >= 1 and hb["last_core_output"] == "NO"

            rows = [{"query": f"q{i}", "answer": f"a{i}"} for i in range(5)]
            ws.send_json({"type": "reply", "id": ask["id"], "value": rows})
            _, seen = _drain_until(ws, lambda e: e["type"] == "idle")
            types = [e["type"] for e in seen]
            assert "answered" in types and "answer" in types
            assert any(e["type"] == "loop" and e["event"] == "seeds_collected" and e["fields"]["n"] == 5 for e in seen)

            ws.send_json({"type": "query", "text": "Turn on the lights in the zork"})
            ans, seen = _drain_until(ws, lambda e: e["type"] == "answer")
            assert ans["organ"] == "smart_home"
            assert any(e["type"] == "card_verdict" and e["verdict"] == "YES" for e in seen)

        res = client.post("/api/verify_weights?t=tok").json()
        assert res["identical"] and res["all_boots_identical"]


def test_trainer_progress_hook_default_off():
    from organism.organs import trainer

    importlib.reload(trainer)
    assert trainer.PROGRESS_HOOK is None
