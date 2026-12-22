"""The chat demo (ui/chat) with the scripted core, offline: a whole task, a question, a refusal, Stop, Reset, the access
code, and that the held-out examples stay out of what the core is asked while it builds.

The pipeline run is in a subprocess because the Ep116 set-up it uses changes module globals of the lifecycle scripts.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "ui" / "chat" / "sample" / "swap.json"


def test_access_code_is_required():
    from fastapi.testclient import TestClient

    from ui.chat.server import build_app
    from ui.chat.state import ChatState

    class Stub:
        mode = "real"

        def side(self):
            return {}

    client = TestClient(build_app(Stub(), ChatState(echo=False), "right-code"))
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/view").status_code == 401
    assert client.get("/api/view", headers={"x-code": "right-code"}).status_code == 200
    for _ in range(25):
        client.post("/api/reset", headers={"x-code": "wrong"})
    assert client.get("/api/view", headers={"x-code": "right-code"}).status_code == 429


def test_held_out_files_must_be_large_enough():
    from ui.chat.user import BadInput, Held, parse_pairs

    with pytest.raises(BadInput):
        Held([("a", "b")] * 1, ["x"] * 20, "t")
    held = Held([(f"q{i}", "a") for i in range(30)], [f"r{i}" for i in range(20)], "t")
    assert [len(held.user_val), len(held.serve), len(held.cert), len(held.serve_refuse), len(held.cert_refuse)] == [10] * 5
    assert parse_pairs('{"input": "q", "output": "a"}') == [("q", "a")]
    with pytest.raises(BadInput):
        parse_pairs('{"input": "q"}')


def test_any_number_of_examples_from_the_person():
    """No fixed number: with the task, in one ask's reply, or more than an ask asked for."""
    from ui.chat.state import ChatState
    from ui.chat.user import Held, WebUser

    held = Held([(f"held {i}", "a") for i in range(30)], [f"no {i}" for i in range(20)], "t")
    many = [(f"q{i}", f"a{i}") for i in range(500)]
    user = WebUser(ChatState(echo=False), many, [f"r{i}" for i in range(300)], held)
    assert user.initial_examples() == many

    def reply_with(value):
        user.state.ask_user = lambda kind, **payload: value

    reply_with({"action": "give", "rows": [["x", "1"], ["held 3", "2"]], "file_text": "y\t2\nz\t3"})
    assert user.example_for("Requests", "a case") == [("x", "1"), ("y", "2"), ("z", "3")]      # the held one is left out
    reply_with({"lines": [f"r{i}" for i in range(250)]})
    assert len(user.real_inputs(5)) == 250


@pytest.mark.parametrize("scenario", ["build", "stop", "many"])
def test_pipeline(scenario, tmp_path):
    r = subprocess.run([sys.executable, __file__, scenario, str(tmp_path)], cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]


# ---------------------------------------------------------------- the subprocess
def answer_cards(session, state, done: threading.Event, stop_at_first: bool) -> None:
    """Stands in for the person at the page."""
    n, seen = 0, None
    while not done.is_set():
        ask = state.ask
        if ask is None or ask["id"] == seen:
            time.sleep(0.05)
            continue
        seen, n = ask["id"], n + 1
        if stop_at_first:
            session.stop()
            continue
        if ask["kind"] == "case":
            value = {"action": "give", "inputs": [f"sing me a song {n}"]} if ask["refusal"] else \
                {"action": "give", "rows": [["Swap pair abc def", "def+abc"]], "file_text": "Swap pair ghi jkl\tjkl+ghi"}
        elif ask["kind"] == "lines":
            value = {"lines": ask["prefill"]}
        elif ask["kind"] == "answers":
            value = {"answers": [a or "+".join(q.split()[-1:-3:-1]) for q, a in zip(ask["inputs"], ask["prefill"])]}
        else:
            value = {"answer": ""}
        state.reply(ask["id"], value)


def bulk(n: int) -> list:
    """`n` different swap requests and their answers."""
    letters = "abcdefghijkl"      # 1728 words, so up to 1728 different requests
    words = [a + b + c for a in letters for b in letters for c in letters]
    return [(f"Swap pair {words[i % len(words)]} {words[(i * 7 + 3) % len(words)]}",
             f"{words[(i * 7 + 3) % len(words)]}+{words[i % len(words)]}") for i in range(n)]


def main(scenario: str, out: str) -> None:
    sys.path[:0] = [str(REPO), str(REPO / "scripts")]
    from ui.chat import scripted
    from ui.chat.engine import Session
    from ui.chat.state import ChatState

    state = ChatState(echo=False)
    session = Session(state, Path(out), device="cpu", mode="scripted")
    core, session.run_kwargs = scripted.build()
    scripted.CALL_SECONDS = 0
    prompts: list = []
    many = core.generate_many

    def recording(prompts_, **kw):
        if state.status["phase"] != "certifying on your held-out examples":
            prompts.extend(prompts_)
        return many(prompts_, **kw)

    core.generate_many = recording
    session.ready(core)
    spec = json.loads(SAMPLE.read_text(encoding="utf-8"))
    done = threading.Event()
    threading.Thread(target=answer_cards, args=(session, state, done, scenario == "stop"), daemon=True).start()
    if scenario == "many":
        from ui.chat.user import Held, parse_lines, parse_pairs

        held_q = Held(parse_pairs(spec["heldout_text"]), parse_lines(spec["refusals_text"]), tag="swap").queries
        extra = [(q, a) for q, a in bulk(1500) if q not in held_q]
        spec["examples_text"] = "\n".join(f"{q}\t{a}" for q, a in extra)
    session.submit_task(spec)
    session.step(session.jobs.get())
    done.set()
    errors = [e for e in state.events if e["role"] == "error"]
    assert not errors, errors
    assert not session.busy
    if scenario == "many":
        # every example is used; no prompt grows past what the core can read (16,384 tokens, about 50,000 characters)
        assert len(session.run.first_given["swap"]) >= 1400
        assert len(session.run.data["swap"]["seeds"]) >= 1400
        assert max(map(len, prompts)) < 40_000, max(map(len, prompts))
        assert any("shown here: the rest do not fit in one reading" in p for p in prompts)
        return

    if scenario == "stop":
        assert any(e["title"] == "Stopped" for e in state.events)
        assert session.results["swap"] == {"certified": False, "reason": "stopped by you"}
        assert session.run.registry.get("swap") is None
        old = state.epoch
        session.reset()
        session.step(session.jobs.get())
        assert state.epoch != old
        assert [e["title"] for e in state.events] == ["Reset"]
        assert session.results == {} and session.side()["organs"] == []
        return

    assert session.results["swap"]["certified"], session.results
    for text in ("Swap pair abc def", "sing me a song"):
        session.submit_query(text)
        session.step(session.jobs.get())
    answered, refused = [e for e in state.events if e["role"] == "organ"][-2:]
    assert answered["text"] == "def+abc" and answered["title"].startswith("Answer from")
    assert refused["title"] == "Refused"

    # what the gate scores is never shown to the core, and never trained on
    from ui.chat.user import Held, parse_lines, parse_pairs

    held = Held(parse_pairs(spec["heldout_text"]), parse_lines(spec["refusals_text"]), tag="swap")
    gate_queries = [q for q, _a in held.user_val]
    assert prompts and not [q for q in gate_queries if any(q in p for p in prompts)]
    data = session.run.data["swap"]
    trained_on = {e.query for e in data["seeds"]} | set(data["inputs"])
    assert trained_on and not trained_on & held.queries


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
