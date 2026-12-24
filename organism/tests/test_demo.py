"""The live demo: its state, routing and tasks everywhere; the whole loop (sandbox, scripted core, real training and gate,
organs answering through routing) on Linux as root."""
import os
import sys
import time
import uuid
from pathlib import Path

import pytest
import torch

from organism.agent import gate
from organism.demo import organs, scripted, tasks
from organism.demo.state import DemoState, Stopped
from organism.organs.model import TinyLM, TinyLMConfig

LINUX_ROOT = sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0


def test_the_chosen_tasks_are_the_three_that_passed_the_evidence_run():
    assert tasks.CHOSEN == ("dock_urgency", "facility_queue", "parcel_band")
    assert [t["name"] for t in tasks.listing()] == list(tasks.CHOSEN)
    with pytest.raises(ValueError):
        tasks.task("crate_contents")


def test_state_updates_events_in_place_and_serves_only_what_is_new():
    st = DemoState(echo=False)
    a = st.emit("action", "RUN ls", running=True)
    first = st.view(0, st.epoch)
    assert [e["id"] for e in first["events"]] == [a]
    st.update(a, text="done", running=False)
    again = st.view(first["ver"], st.epoch)
    assert [(e["id"], e["running"], e["text"]) for e in again["events"]] == [(a, False, "done")]
    assert st.view(again["ver"], st.epoch)["events"] == []
    assert len(st.view(again["ver"], "another-epoch")["events"]) == 1      # a page from another epoch starts over


def test_state_claims_one_job_at_a_time_and_stop_raises():
    st = DemoState(echo=False)
    assert st.begin("one") and not st.begin("two")
    st.stop_requested = True
    with pytest.raises(Stopped):
        st.check_stop()
    st.end()
    assert st.begin("two") and not st.stop_requested


def test_training_points_start_a_new_curve_when_a_new_run_begins():
    st = DemoState(echo=False)
    for e in (1, 2, 3):
        st.train_point(e, 10, 1.0, 1.0, 1.0)
    st.train_point(1, 10, 1.0, 1.0, 1.0)
    assert st.train_run == 2 and len(st.train) == 1


def _tiny_organ(name: str, answer: str, card: str) -> organs.Organ:
    model = TinyLM(TinyLMConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32)).eval()
    return organs.Organ(name=name, card=card, model=model, serve={"refusal_text": "REFUSE", "floor": None}, params=1, gate={}, seconds=1)


class _YesIfCardMentions:
    def generate_many(self, prompts, temperature=0.0, max_new_tokens=256):
        return ["YES." if "parcel" in p.split("\n\nA new request")[0] and "parcel" in p.split("arrives:")[1] else "no" for p in prompts]


def test_routing_asks_one_question_per_card_and_refuses_when_no_card_takes_it():
    store = organs.OrganStore("cpu")
    store.add(_tiny_organ("parcel_band", "x", "a parcel card"))
    store.add(_tiny_organ("dock_urgency", "x", "a dock card"))
    routes = store.route(_YesIfCardMentions(), "weigh this parcel")
    assert {r["organ"]: r["takes"] for r in routes} == {"parcel_band": True, "dock_urgency": False}
    nothing = store.serve(_YesIfCardMentions(), "what is the weather")
    assert nothing["tried"] == [] and nothing["winner"] is None


def test_an_organ_that_answers_the_refusal_text_has_refused_and_the_best_confidence_wins(monkeypatch):
    store = organs.OrganStore("cpu")
    store.add(_tiny_organ("a", "x", "card a"))
    store.add(_tiny_organ("b", "x", "card b"))
    outs = {"a": ("REFUSE", -0.1), "b": ("heavy", -0.5)}
    monkeypatch.setattr(gate, "answer", lambda model, q, device: outs["a" if model is store.organs["a"].model else "b"])

    class AllYes:
        def generate_many(self, prompts, **kw):
            return ["YES"] * len(prompts)

    out = store.serve(AllYes(), "q")
    assert out["winner"]["organ"] == "b" and out["winner"]["raw"] == "heavy"
    assert [t["refused"] for t in out["tried"]] == [True, False]
    assert (store.organs["a"].refused, store.organs["b"].answered) == (1, 1)


def test_the_package_holds_no_organ_weights_or_cards():
    root = Path(__file__).resolve().parents[1] / "demo"
    names = {p.suffix for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "example_prompt.txt"}
    assert names <= {".py", ".html"}, names


# ---------------------------------------------------------------------------------------------- the whole loop
needs_jail = pytest.mark.skipif(not LINUX_ROOT, reason="the sandbox needs Linux and root")


def _wait(engine, seconds=900):
    end = time.time() + seconds
    while engine.state.busy and time.time() < end:
        time.sleep(0.5)
    assert not engine.state.busy, "the job did not finish"


@needs_jail
def test_the_loop_end_to_end_with_a_scripted_core(tmp_path_factory):
    from organism.demo.engine import Engine

    repo = Path(__file__).resolve().parents[2]
    work = Path(f"/tmp/orgdemo_{uuid.uuid4().hex[:6]}")
    work.mkdir()
    state = DemoState(echo=False)
    engine = Engine(state, scripted.ScriptedCore(), work / "out", work / "jail", "cpu", minutes=20,
                    lock=[str(repo), str(work / "out"), "/root"])
    assert engine.prepare(), [e["text"] for e in state.events]
    assert engine.build("dock_urgency")
    assert not engine.ask("hello")                       # busy: one job at a time
    _wait(engine)
    kinds = [e["kind"] for e in state.events]
    assert "gate" in kinds and "ask" in kinds and state.train_run >= 1
    organ_events = [e for e in state.events if e["kind"] == "organ"]
    assert organ_events, [(e["kind"], e["title"], e["text"][:300]) for e in state.events if e["kind"] == "gate"]
    assert state.organs and state.organs[0]["name"] == "dock_urgency"
    task = tasks.task("dock_urgency")
    import random
    kinds = []
    for seed in range(5):
        assert engine.ask(task.sample(random.Random(seed))[0])
        _wait(engine)
        kinds.append(state.events[-1]["kind"])
    assert kinds.count("answer") >= 4, kinds           # the organ answers what it was built for
    assert state.organs[0]["answered"] >= 4
    assert engine.ask("completely unrelated question about the moon")
    _wait(engine)
    assert state.events[-1]["kind"] == "refusal"


# ---------------------------------------------------------------------------------------------- the notebook
def test_the_notebook_carries_its_own_code_and_no_organ(tmp_path):
    import base64
    import json
    import subprocess
    import zlib

    from organism.demo import notebook

    nb = notebook.build_notebook()
    unpack = "".join(nb["cells"][1]["source"])
    blob = unpack.split('BUNDLE = "')[1].split('"')[0]
    files = json.loads(zlib.decompress(base64.b64decode(blob)))
    assert files == notebook.collect_files()
    assert not [p for p in files if p.endswith(notebook.FORBIDDEN_SUFFIXES) or p.startswith(("docs/", "runs/", "data/"))]
    assert "organism/demo/static/index.html" in files and "organism/agent/starter/train.py" in files
    for rel, text in files.items():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
    # the unpacked copy, alone, imports (nothing is taken from the repository)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import organism, organism.demo.server, organism.demo.launch, "
            "organism.demo.scripted, organism.demo.core, organism.agent.session; from organism.demo import tasks; "
            "assert organism.__file__.startswith(sys.argv[1]); print(len(tasks.listing()))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "3", out.stderr[-800:]


def test_the_bundle_check_rejects_weights_cards_and_run_records():
    from organism.demo import notebook

    for bad in ("organs/x/organ.pt", "organism/x/serve.json", "docs/analysis/evidence/organs/a/gate.json", "kept/a/organ.bin"):
        with pytest.raises(ValueError):
            notebook.check_bundle({bad: "x"})
    notebook.check_bundle({"organism/demo/engine.py": "print(1)\n"})


# ---------------------------------------------------------------------------------------------- the server and launcher
def _client(engine_box):
    from fastapi.testclient import TestClient

    from organism.demo import server

    state = DemoState(echo=False)
    return TestClient(server.build_app(state, engine_box, "right-code", "a notice")), state


def test_every_api_call_needs_the_access_code_and_the_page_does_not():
    client, _ = _client([])
    assert client.get("/").status_code == 200 and client.get("/api/health").status_code == 200
    assert client.get("/api/view").status_code == 401
    assert client.get("/api/view", headers={"x-code": "wrong"}).status_code == 401
    ok = client.get("/api/view", headers={"x-code": "right-code"}).json()
    assert ok["ready"] is False and ok["notice"] == "a notice" and [t["name"] for t in ok["tasks"]] == list(tasks.CHOSEN)


def test_the_server_refuses_work_while_the_core_loads_and_bad_requests():
    client, _ = _client([])
    h = {"x-code": "right-code"}
    assert "still loading" in client.post("/api/build", json={"task": "dock_urgency"}, headers=h).json()["error"]
    assert client.post("/api/query", json={"text": ""}, headers=h).status_code == 400
    assert "still loading" in client.post("/api/query", json={"text": "hi"}, headers=h).json()["error"]


def test_the_server_starts_one_job_and_says_when_it_is_busy():
    class FakeEngine:
        def __init__(self):
            self.built, self.free = [], True

        def build(self, name):
            tasks.task(name)
            self.built.append(name)
            return self.free

        def ask(self, text):
            return self.free

        def stop(self):
            self.stopped = True

    engine = FakeEngine()
    client, state = _client([engine])
    h = {"x-code": "right-code"}
    assert client.post("/api/build", json={"task": "parcel_band"}, headers=h).json() == {"ok": True}
    assert client.post("/api/build", json={"task": "crate_contents"}, headers=h).status_code == 400
    engine.free, state.busy = False, "building the parcel_band organ"
    assert "Busy: building the parcel_band organ" in client.post("/api/query", json={"text": "x"}, headers=h).json()["error"]
    assert client.post("/api/query", json={"text": "x" * 500}, headers=h).status_code == 400


def test_the_launcher_reads_the_tunnel_address_and_wants_root():
    from organism.demo import launch

    line = "INF |  https://quiet-river-1234.trycloudflare.com  |"
    assert launch.TUNNEL_URL.search(line).group(0) == "https://quiet-river-1234.trycloudflare.com"
    if not LINUX_ROOT:
        with pytest.raises(SystemExit, match="root"):
            launch.check_machine()


# ---------------------------------------------------------------------------------------------- what the engine shows
def _watching_engine(tmp_path):
    from organism.demo.engine import Engine

    return Engine(DemoState(echo=False), scripted.ScriptedCore(), tmp_path / "out", tmp_path / "jail", "cpu")


def test_the_engine_shows_each_step_of_the_loop_as_it_happens(tmp_path):
    engine = _watching_engine(tmp_path)
    st, see = engine.state, engine._observe
    see({"kind": "thinking", "turn": 3, "minutes_left": 21.4})
    assert st.status["phase"] == "the core is writing step 3" and st.status["detail"] == "21 min left for this task"
    see({"kind": "reply", "turn": 3, "text": "RUN ls", "seconds": 4.26})
    see({"kind": "action_start", "turn": 3, "name": "ASK", "arg": "EXAMPLES 20"})
    running = st.events[-1]
    assert (running["kind"], running["running"]) == ("ask", True)
    see({"kind": "action", "turn": 3, "name": "ASK", "arg": "EXAMPLES 20", "ok": True, "result": "the user gave 20 examples"})
    assert (running["running"], running["ok"], running["text"]) == (False, True, "the user gave 20 examples")
    see({"kind": "output", "line": "epoch 2/10 train_loss 0.5000 val_loss 0.4000 best 0.4000 (12s)"})
    assert st.status["phase"] == "training the organ: epoch 2/10" and st.train[-1]["val_loss"] == 0.4
    assert "epoch 2/10" in st.tail[-1]
    see({"kind": "gate", "attempt": 1, "passed": False, "line": "NOT PASSED.", "first_right": 90, "first_n": 100,
         "correct_right": 20, "correct_n": 30, "refused": 30, "refuse_n": 30})
    gate_event = st.events[-1]
    assert gate_event["kind"] == "gate" and gate_event["scores"]["correct_right"] == 20 and not gate_event["passed"]


def test_stop_ends_the_loop_from_the_next_step(tmp_path):
    engine = _watching_engine(tmp_path)
    engine.state.begin("building")
    engine.stop()
    with pytest.raises(Stopped):
        engine._observe({"kind": "output", "line": "x"})
    idle = _watching_engine(tmp_path)
    idle.stop()                                  # nothing to stop: no effect
    assert not idle.state.stop_requested


def test_a_failed_attempt_is_followed_by_a_fresh_one_until_it_passes_or_time_ends(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("organism.demo.engine.time.time", lambda: clock[0])
    engine = _watching_engine(tmp_path)
    engine.minutes, engine.attempt_minutes = 30, 10
    calls = []

    def attempt(name, minutes, n):
        calls.append((n, minutes))
        clock[0] += minutes * 60
        return n == 2, {"outcome": "PASSED" if n == 2 else "TIME", "reason": "r", "gate_attempts": 0}

    engine._attempt = attempt
    engine._build("dock_urgency")
    assert [c[0] for c in calls] == [1, 2] and all(m <= 10 for _, m in calls)
    titles = [e["title"] for e in engine.state.events]
    assert "Attempt 1 of the Dock urgency organ" in titles and "Attempt 2 of the Dock urgency organ" in titles
    assert "Attempt 1 ended: TIME" in titles and not any(t.startswith("No organ for") for t in titles)

    clock[0], calls[:] = 1000.0, []
    engine = _watching_engine(tmp_path / "two")
    engine.minutes, engine.attempt_minutes = 25, 10
    engine._attempt = lambda name, minutes, n: (calls.append(n), clock.__setitem__(0, clock[0] + minutes * 60),
                                                (False, {"outcome": "TIME", "reason": "r", "gate_attempts": 1}))[2]
    engine._build("parcel_band")
    assert calls == [1, 2, 3]                           # 10 + 10 + 5 minutes; then none is left
    assert engine.state.events[-1]["title"] == "No organ for Parcel band" and "none passed" in engine.state.events[-1]["text"]


def test_the_core_is_shown_what_repeats_as_a_fact():
    from organism.agent.loop import repeated_failure

    assert repeated_failure([]) == "" and repeated_failure(["a"]) == "" and repeated_failure(["b", "a"]) == ""
    said = repeated_failure(["x", "error: bad flag --out", "error: bad flag --out"])
    assert "last 2 RUN commands all failed" in said and "error: bad flag --out" in said


def test_every_screened_candidate_is_a_learnable_task_with_a_description_and_a_title():
    for name in tasks.CANDIDATES:
        assert tasks.task(name).kind == "possible" if hasattr(tasks.task(name), "kind") else True
        assert tasks.description(name) and tasks.TITLES[name]
    assert set(tasks.CHOSEN) <= set(tasks.CANDIDATES)


def test_the_card_shows_every_kind_of_answer_the_organ_gives():
    from organism.demo.organs import diverse

    rows = [("a", "urgent")] * 5 + [("b", "normal"), ("c", "low"), ("d", "normal")]
    shown = diverse(rows, 4)
    assert {a for _q, a in shown} == {"urgent", "normal", "low"} and len(shown) == 4
    assert diverse([("x", "1"), ("y", "2")], 8) == [("x", "1"), ("y", "2")]


# ---------------------------------------------------------------- a task of the person's own
def _form(**over):
    base = dict(title="Ticket priority", description="Support emails come in. Say the priority: high or low.",
                examples="\n".join(f"email {i} server is down => high" if i % 2 else f"email {i} just a question => low" for i in range(10)),
                refusals="what is the weather", held_correct="\n".join(f"held {i} outage now => high" for i in range(10)),
                held_refuse="\n".join(f"held refuse {i} book a flight" for i in range(10)))
    base.update(over)
    return base


def test_the_persons_form_is_checked_and_says_what_to_fix():
    from organism.demo import person

    spec = person.make_spec(**_form())
    assert len(spec["examples"]) == 10 and spec["held_refuse"][0] == "held refuse 0 book a flight"
    for bad, words in ((dict(title=""), "name"), (dict(description="short"), "Describe"),
                       (dict(examples="no separator here"), "line 1"), (dict(examples=""), "At least 1"),
                       (dict(held_refuse="x"), "At least 3"),
                       (dict(held_correct="\n".join(f"email {i} server is down => high" for i in range(10))), "held-out request is also"),
                       (dict(held_refuse="\n".join(f"held {i} outage now" for i in range(10))), "both held out")):
        with pytest.raises(person.SpecError, match=words):
            person.make_spec(**_form(**bad))


def test_the_person_is_asked_for_more_only_after_set_up_and_held_out_never_goes_to_the_core():
    from organism.demo import person

    spec = person.make_spec(**_form())
    asked = []
    user = person.PersonUser(spec, more=lambda kind, n: asked.append((kind, n)) or [("extra request", "high"), ("extra two", "low"), ("extra three", "low")])
    first = user.examples(300)                                 # the set-up hands over everything typed, asking nobody
    assert len(first) == 10 and asked == []
    user.asking = True
    assert len(user.examples(3)) == 3 and asked == [("examples", 3)]
    assert user.answers(["extra request", "held 0 outage now"]) == [("extra request", "high")]        # a held-out request has no answer to give
    handed = {q for q, _a in first} | {"extra request"}
    correct, refuse = user.held_out("seed", 30, 30)
    assert len(correct) == 10 and len(refuse) == 10 and not handed & ({q for q, _a in correct} | set(refuse))
    user2 = person.PersonUser(spec, more=lambda kind, n: [])
    user2.asking = True
    user2.examples(300)
    assert user2.examples(5) == [] and user2.examples(5) == []   # told there are no more once; not asked again
    assert user2.refusals(5) == ["what is the weather"]


def test_the_server_takes_the_persons_task_and_what_the_core_asked_for():
    class FakeEngine:
        def __init__(self):
            self.specs, self.provided = [], []

        def build_own(self, spec):
            self.specs.append(spec)
            return True

        def provide(self, kind, text):
            if kind != "examples":
                raise ValueError("The core is not asking for that now.")
            self.provided.append(text)

    engine = FakeEngine()
    client, _ = _client([engine])
    h = {"x-code": "right-code"}
    assert client.post("/api/own", json=_form(), headers=h).json() == {"ok": True} and engine.specs[0]["title"] == "Ticket priority"
    assert "At least 1" in client.post("/api/own", json=_form(examples=""), headers=h).json()["error"]
    assert client.post("/api/provide", json={"kind": "examples", "text": "q => a"}, headers=h).json() == {"ok": True}
    assert client.post("/api/provide", json={"kind": "refusals", "text": "q"}, headers=h).status_code == 400
    assert client.post("/api/own", json=_form(), headers={"x-code": "wrong"}).status_code == 401


def test_waiting_for_the_person_ends_when_they_answer_stop_or_time_runs_out():
    from organism.demo import person

    box = []
    assert person.wait_for(lambda: box.pop(0) if box else None, lambda: None, seconds=0.2) is None
    box.append([("a", "b")])
    assert person.wait_for(lambda: box.pop(0) if box else None, lambda: None, seconds=5) == [("a", "b")]
    state = DemoState(echo=False)
    state.begin("x")
    state.stop_requested = True
    with pytest.raises(Stopped):
        person.wait_for(lambda: None, state.check_stop, seconds=5)


@pytest.mark.skipif(not LINUX_ROOT, reason="the sandbox needs Linux and root")
def test_a_task_of_the_persons_own_fails_honestly_with_the_gate_score_and_registers_nothing():
    from organism.demo import person
    from organism.demo.engine import Engine

    repo = Path(__file__).resolve().parents[2]
    work = Path(f"/tmp/orgdemo_{uuid.uuid4().hex[:6]}")
    work.mkdir()
    plan = [scripted.steps()[0],
            "RUN python prep.py --answered data/task_examples.jsonl --refuse data/task_refusals.jsonl --keep-back 2 --keep-back-refuse 1",
            "RUN python train.py --data data/train.jsonl --out organ --params 200000 --epochs 3 --minutes 3",
            "SUBMIT organ", "GIVEUP the organ did not pass"]
    state = DemoState(echo=False)
    engine = Engine(state, scripted.ScriptedCore(plan), work / "out", work / "jail", "cpu", minutes=5,
                    lock=[str(repo), str(work / "out"), "/root"])
    assert engine.prepare(), [e["text"] for e in state.events]
    assert engine.build_own(person.make_spec(**_form()))
    _wait(engine)
    last = state.events[-1]
    assert last["title"] == "No organ for Ticket priority" and "held-out correct requests answered right" in last["text"], \
        [(e["kind"], e["title"], e["text"][:200]) for e in state.events]
    assert not state.organs and any(e["kind"] == "gate" for e in state.events)


def test_a_remote_core_answers_chat_batches_and_token_counts_and_retries_a_busy_server():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from organism.demo.remote_core import RemoteChatCore, RemoteCoreError

    seen = {"auth": set(), "busy": 1}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen["auth"].add(self.headers.get("Authorization"))
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path in ("/v1/chat/completions", "/tokenize"), self.path       # the OpenAI path, and vLLM's tokenizer outside /v1
            if self.path == "/v1/chat/completions" and seen["busy"] > 0:
                seen["busy"] -= 1
                self.send_response(503)
                self.end_headers()
                return
            out = ({"choices": [{"message": {"content": f"  echo:{body['messages'][-1]['content']}  "}}]} if "messages" in body
                   else {"count": len(body["prompt"].split())})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        core = RemoteChatCore(f"http://127.0.0.1:{srv.server_port}/v1", "m", "k", sleep=lambda s: None)
        assert core.chat([{"role": "user", "content": "hi"}], 10, 0.0) == "echo:hi"          # after one 503
        assert core.generate_many(["a", "b", "c"]) == ["echo:a", "echo:b", "echo:c"]
        assert core.count_tokens("one two three") == 3
        assert seen["auth"] == {"Bearer k"} and core.remote
        seen["busy"] = 99
        with pytest.raises(RemoteCoreError):
            RemoteChatCore(f"http://127.0.0.1:{srv.server_port}/v1", "m", "k", retries=1, sleep=lambda s: None).chat([], 1, 0.0)
    finally:
        srv.shutdown()


def test_the_core_follows_the_gpu_and_says_what_was_run():
    from organism.core import core_config as cc
    from organism.demo import gpu

    assert [gpu.automatic(gb) for gb in (15.0, 22.5, 40.0, 79.2)] == [
        "qwen2.5-7b-awq", "qwen2.5-14b-awq", "qwen2.5-14b-awq", "llama-3.3-70b-awq"]
    with pytest.raises(ValueError):
        gpu.pick(8.0)
    with pytest.raises(ValueError):
        gpu.pick(15.0, "llama-3.3-70b-awq")
    for choice in gpu.CHOICES:      # every offered core has pinned weights
        cfg = cc.load_core_config(choice.key)
        assert cfg.safetensors_sha256 and cfg.backend == "vllm"
        assert "ntested" in choice.tested


def test_the_colab_notebook_offers_every_core_and_holds_no_token():
    import json
    import re
    from pathlib import Path

    from organism.demo import gpu

    path = Path(__file__).resolve().parents[2] / "notebooks" / "organism_colab_gpu.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for source in code:
        compile(source, "cell", "exec")
    offered = json.loads(re.search(r'MODEL = "auto"  #@param (\[.*\])', code[0])[1])
    assert offered == ["auto"] + [c.key for c in gpu.CHOICES]
    assert not re.search(r"gh[pousr]_[A-Za-z0-9]{20}|github_pat_", "".join(code))


def test_the_example_prompt_is_on_the_page_and_in_both_notebooks_and_its_format_parses():
    import json
    from pathlib import Path

    from organism.demo import notebook, person, server

    root = Path(__file__).resolve().parents[2]
    prompt = (root / "organism" / "demo" / "static" / "example_prompt.txt").read_text(encoding="utf-8")
    assert "{TASK}" in prompt and "`" * 3 not in prompt and "request => exact answer" in prompt
    page = server.page()
    assert "__EXAMPLE_PROMPT__" not in page and json.dumps(prompt.splitlines()[0])[1:-1] in page
    for name in ("organism_colab_gpu.ipynb", "organism_live_demo.ipynb"):
        cells = json.loads((root / "notebooks" / name).read_text(encoding="utf-8"))["cells"]
        assert notebook.prompt_markdown() in ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"], name
    # the four blocks in the shape the prompt asks for, read by the page's own parser
    spec = person.make_spec(
        "Sample task", "Say which of two labels a short message gets.",
        "first sample request => label one\nsecond sample request => label two\n",
        "a sample request to refuse\n",
        "\n".join(f"new request {i} => label one" for i in range(3)),
        "\n".join(f"new request to refuse {i}" for i in range(3)))
    assert spec["examples"][0] == ("first sample request", "label one") and len(spec["held_refuse"]) == 3


def test_by_default_a_build_has_no_time_limit_and_goes_on_until_it_passes(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("organism.demo.engine.time.time", lambda: clock[0])
    engine = _watching_engine(tmp_path)
    assert engine.minutes == 0 and engine.attempt_minutes == 0
    calls = []

    def attempt(name, minutes, n):
        calls.append(minutes)
        clock[0] += 10 * 3600
        return n == 4, {"outcome": "PASSED" if n == 4 else "STUCK", "reason": "r", "gate_attempts": 0}

    engine._attempt = attempt
    engine._build("dock_urgency")
    assert calls == [float("inf")] * 4
    texts = [e["text"] for e in engine.state.events if e["title"].startswith("Attempt 1 of")]
    assert "No time limit" in texts[0] and "inf" not in texts[0]
    engine._observe({"kind": "thinking", "turn": 3, "minutes_left": float("inf")})
    assert engine.state.status["detail"] == "no time limit"


def test_stop_ends_the_running_sandbox_command_and_the_page_gets_the_job_time(tmp_path):
    engine = _watching_engine(tmp_path)
    killed = []

    class FakeJail:
        def kill_all(self):
            killed.append(True)

    engine._jail = FakeJail()
    engine.stop()                                  # idle: nothing is killed
    assert not killed and engine.state.view(0, "")["job_seconds"] == 0
    assert engine.state.begin("building")
    engine.state.began -= 100
    assert engine.state.view(0, "")["job_seconds"] >= 100
    engine.stop()
    assert killed == [True] and engine.state.stop_requested


def test_the_loop_never_tells_the_core_an_infinite_number_of_minutes():
    from organism.agent.loop import TaskRun

    run = TaskRun.__new__(TaskRun)
    run.deadline = float("inf")
    assert run.left_text(" min left", "no time limit") == "no time limit"
    run.deadline = time.time() + 600
    assert run.left_text(" min left", "no time limit").endswith(" min left")


@pytest.mark.parametrize("floors", [["--floors", "-1.0,-0.5"], ["--floors", "-1.0", "-0.5"], ["--floors=-1.0,-0.5"],
                                    ["--floors", "-1.0,", "-0.5"]])
def test_gatecheck_reads_negative_floors_however_they_are_written(floors):
    import argparse
    import ast

    source = (Path(__file__).resolve().parents[1] / "agent" / "starter" / "gatecheck.py").read_text(encoding="utf-8")
    code = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "join_floors")
    scope: dict = {}
    exec(compile(ast.Module([code], []), "gatecheck", "exec"), scope)
    ap = argparse.ArgumentParser()
    ap.add_argument("organ")
    ap.add_argument("--correct", default="")
    ap.add_argument("--floors", default="")
    got = ap.parse_args(scope["join_floors"](["organ", *floors, "--correct", "f.jsonl"]))
    assert [float(x) for x in got.floors.split(",")] == [-1.0, -0.5] and got.correct == "f.jsonl"
