"""The live demo: its state, routing and tasks everywhere; the whole loop (sandbox, scripted core, real training and gate,
organs answering through routing) on Linux as root."""
import os
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from organism.agent import gate, intake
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


def _wait_keeping(engine, seconds=900):
    """Waits for a build, saying "use it" if the finished organ differs from the proposal."""
    end = time.time() + seconds
    while engine.state.busy and time.time() < end:
        if engine.step and engine.step["kind"] == "differs" and not engine.step["said"]:
            engine.keep(engine.step["id"], True)
        time.sleep(0.5)
    assert not engine.state.busy, "the job did not finish"


@needs_jail
def test_the_loop_end_to_end_with_a_scripted_core(tmp_path_factory):
    from organism.demo.engine import Engine

    repo = Path(__file__).resolve().parents[2]
    work = Path(f"/tmp/orgdemo_{uuid.uuid4().hex[:6]}")
    work.mkdir()
    state = DemoState(echo=False)
    engine = Engine(state, scripted.ScriptedCore(), work / "out", work / "jail", "cpu",
                    lock=[str(repo), str(work / "out"), "/root"])
    assert engine.prepare(), [e["text"] for e in state.events]
    assert engine.build("dock_urgency")
    _wait(engine)
    assert engine.missing(engine.step["id"], "cannot")
    _wait(engine)
    assert engine.decide(state.plan["id"], True)         # nothing is built before the yes
    assert not engine.ask("hello")                       # busy: one job at a time
    _wait_keeping(engine)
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

        def decide(self, plan_id, yes):
            if plan_id != "p1":
                raise ValueError("That proposal is no longer open.")
            self.said = yes
            return self.free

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
    assert client.post("/api/approve", json={"id": "p1", "yes": False}, headers=h).json() == {"ok": True} and engine.said is False
    assert client.post("/api/approve", json={"id": "p1", "yes": "yes"}, headers=h).status_code == 400
    assert client.post("/api/approve", json={"id": "old", "yes": True}, headers=h).status_code == 400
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


def _pending(minutes):
    return {"id": "p", "name": "dock_urgency", "seed": "s", "user": None, "handed": ([], [], []), "plan": {"minutes": minutes}}


def test_the_proposed_time_is_no_limit_and_only_a_stuck_run_is_started_again(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("organism.demo.engine.time.time", lambda: clock[0])

    def run(outcomes):
        engine = _watching_engine(tmp_path)
        calls = []

        def attempt(name, plan, n, first=None):
            calls.append(first is not None)
            clock[0] += 10 * 3600                                   # far past any estimate
            outcome = outcomes[n - 1]
            return outcome == "PASSED", {"outcome": outcome, "reason": "r", "gate_attempts": 0}

        engine._attempt = attempt
        engine._build(_pending(90))
        return calls, [e["title"] for e in engine.state.events]

    calls, titles = run(["STUCK", "STUCK", "STUCK", "PASSED"])
    assert calls == [True, False, False, False] and not any(t.startswith("No organ for") for t in titles)
    calls, titles = run(["GIVEUP"])                                  # the core's own decision is not overridden
    assert len(calls) == 1 and "No organ for Dock urgency" in titles


# ---------------------------------------------------------------- a task is given: self, organ, plan, yes or no
class _Core(scripted.ScriptedCore):
    """The scripted core with what it says is missing, its organ verdict and its own answers set by the test."""

    def __init__(self, missing="the priority rules", organ_says="none", direct="urgent"):
        super().__init__()
        self.missing, self.organ_says, self.direct, self.seen, self.prompts = missing, organ_says, direct, [], []

    def chat(self, messages, max_new_tokens, temperature):
        asked = messages[0]["content"]
        self.seen.append(asked)
        if intake.MISSING_ASK in asked:
            return f"Rule: ...\nMISSING: {self.missing}"
        if intake.ORGAN_ASK in asked:
            return f"**ORGAN:** {self.organ_says}"
        return super().chat(messages, max_new_tokens, temperature)

    def _one(self, prompt):
        if prompt.startswith("You do this task for a user yourself"):
            self.prompts.append(prompt)
            return self.direct
        return super()._one(prompt)


def _given(tmp_path, core, task="dock_urgency", organ=None):
    engine = _watching_engine(tmp_path)
    engine.core = core
    if organ:
        engine.store.add(organ)
    assert engine.build(task)
    _done(engine)
    return engine


def _done(engine):
    _wait(engine, 120)
    assert not [e for e in engine.state.events if e["kind"] == "error"], engine.state.events[-1]


def _marked(engine, wrong):
    """Answers "it does not matter" if asked what is missing, then marks the core's tries."""
    if engine.step["kind"] == "missing":
        assert engine.missing(engine.step["id"], "not_needed")
        _done(engine)
    assert engine.mark(engine.step["id"], wrong)
    _done(engine)


def test_the_core_reads_only_the_description_and_the_person_says_what_is_missing(tmp_path):
    core = _Core()
    engine = _given(tmp_path, core)
    asked, = core.seen
    assert intake.MISSING_ASK in asked and "request:" not in asked and "answer:" not in asked
    event = engine.state.events[-1]
    assert (event["kind"], event["text"], event["open"]) == ("missing", "the priority rules", True)
    assert engine.state.step["kind"] == "missing" and not core.prompts and engine.pending is None
    step = engine.state.step["id"]
    for bad in (("another", "not_needed", ""), (step, "answer", "  "), (step, "perhaps", "")):
        with pytest.raises(ValueError):
            engine.missing(*bad)
    with pytest.raises(ValueError):
        engine.mark(step, [])
    assert engine.missing(step, "answer", "urgent only when a truck waits")
    _done(engine)
    tries = engine.state.events[-1]
    assert tries["kind"] == "tries" and len(tries["rows"]) == 5 and not event["open"]
    assert len(core.prompts) == 5 and all("urgent only when a truck waits" in p for p in core.prompts)
    assert not any("Some requests and the answers" in p for p in core.prompts)          # still no example
    assert all(r["expected"] for r in tries["rows"])                                    # the stand-in knows these


def test_nothing_marked_wrong_means_the_core_does_the_task_itself(tmp_path):
    core = _Core(missing="nothing.")
    engine = _given(tmp_path, core)
    assert engine.step["kind"] == "tries"
    with pytest.raises(ValueError):
        engine.mark(engine.step["id"], [7])
    _marked(engine, [])
    assert "dock_urgency" in engine.direct and engine.pending is None and engine.step is None and engine.state.step is None
    assert not engine.store.organs and engine.state.direct[0]["n"] == 5
    assert not any(intake.PLAN_ASK in s for s in core.seen)
    assert engine.ask(engine.samples["dock_urgency"][0])
    _done(engine)
    last = engine.state.events[-1]
    assert (last["kind"], last["title"], last["by_core"]) == ("answer", "urgent", True)


@pytest.mark.parametrize("how", ["wrong_answer", "cannot_say"])
def test_only_a_failure_brings_in_examples_and_a_proposal_which_a_no_drops(tmp_path, how):
    core = _Core()
    engine = _given(tmp_path, core)
    if how == "cannot_say":
        assert engine.missing(engine.step["id"], "cannot")
        _done(engine)
        assert not core.prompts
    else:
        _marked(engine, [0])
    plan = engine.state.plan
    assert (plan["size"], plan["rows"], plan["minutes"]) == (intake.built_size(1_000_000), 1500, 30) and plan["needs"]
    event = engine.state.events[-1]
    assert event["kind"] == "plan" and event["open"] and "GPU" in event["facts"] and not engine.direct
    built = []
    engine._attempt = lambda *a, **k: built.append(a)
    with pytest.raises(ValueError):
        engine.decide("another", True)
    assert engine.decide(plan["id"], False)
    assert not built and engine.pending is None and engine.state.plan is None and not engine.state.busy
    assert not event["open"] and "Nothing is built" in event["answer"]


def test_a_yes_builds_with_the_plan_and_the_examples_of_the_proposal(tmp_path):
    engine = _given(tmp_path, _Core())
    _marked(engine, [1])
    handed, tried = engine.pending["handed"], [r["input"] for r in engine.state.events if r["kind"] == "tries" for r in r["rows"]]
    built = []

    def attempt(name, plan, n, first=None):
        built.append((name, plan, first))
        return True, {"outcome": "PASSED"}

    engine._attempt = attempt
    assert engine.decide(engine.state.plan["id"], True)
    _wait(engine, 120)
    (name, plan, first), = built
    assert name == "dock_urgency" and plan["minutes"] == 30
    assert first[2] == handed and engine.state.plan is None
    held = {q for q, _a in first[1].held_out("s:attempt1", 30, 30)[0]}
    assert not held & {q for q, _a in handed[0]} and not held & set(tried)


def test_a_task_of_the_persons_own_is_asked_for_examples_only_when_needed(tmp_path):
    from organism.demo import person

    core = _Core(missing="nothing", direct="high")
    engine = _watching_engine(tmp_path)
    engine.core = core
    task = person.make_task("Ticket priority", "Support emails come in. Say high, medium or low.", "a down\nb slow\nc typo")
    assert engine.build_own(task)
    _done(engine)
    assert [r["input"] for r in engine.step["rows"]] == ["a down", "b slow", "c typo"]
    assert all(not r["expected"] for r in engine.step["rows"])
    _marked(engine, [2])
    assert engine.step["kind"] == "examples" and engine.pending is None
    form = {k: v for k, v in _form().items() if k not in ("title", "description")}
    with pytest.raises(ValueError):
        engine.examples(engine.step["id"], {**form, "held_correct": "a down => high\n" + form["held_correct"]})
    assert engine.examples(engine.step["id"], form)
    _done(engine)
    assert engine.state.plan["task"] == "own_1" and engine.own["own_1"]["held_correct"] and engine.step is None


def test_the_person_can_build_anyway_after_the_core_passed_their_check(tmp_path):
    core = _Core()
    engine = _given(tmp_path, core)
    _marked(engine, [])
    check = [e for e in engine.state.events if e["kind"] == "check"][-1]
    assert check["open"] and check["title"].startswith("The core does this task itself")
    with pytest.raises(ValueError):
        engine.anyway("another")
    assert engine.anyway(check["offer_id"])
    _done(engine)
    assert engine.state.plan and engine.pending["name"] == "dock_urgency" and not engine.offered
    assert not check["open"] and check["answer"] and sum(intake.PLAN_ASK in s for s in core.seen) == 1
    with pytest.raises(ValueError):
        engine.anyway(check["offer_id"])


def test_an_organ_built_anyway_takes_over_from_the_core_only_once_it_passes(tmp_path, monkeypatch):
    engine = _given(tmp_path, _Core())
    _marked(engine, [])
    assert engine.anyway(engine.offered["id"])
    _done(engine)

    made = engine.pending["plan"]["size"]

    class Run:
        def __init__(self, *a, **k):
            self.last_train, self.outcome = [("f", engine.pending["plan"]["rows"])], "GIVEUP"

        def prepare(self, **k):
            pass

        def run(self):
            return SimpleNamespace(outcome=self.outcome, reason="r", attempts=[{"params": intake.built_size(made)}], turns=[], asks=[])

    import organism.demo.engine as engine_mod

    jail = SimpleNamespace(kill_all=lambda: None, clear_shared_memory=lambda: None)
    monkeypatch.setattr(engine_mod, "TaskRun", Run)
    monkeypatch.setattr(engine_mod.jail_mod, "Jail", lambda root: jail)
    monkeypatch.setattr(engine, "_register", lambda *a: None)
    engine.out.mkdir(parents=True, exist_ok=True)
    pending = engine.pending
    first = (pending["seed"], pending["user"], pending["handed"])
    assert not engine._attempt("dock_urgency", pending["plan"], 1, first)[0]
    assert "dock_urgency" in engine.direct                  # a failed build leaves the core serving it
    original = Run.__init__

    def passed(self, *a, **k):
        original(self)
        self.outcome = "PASSED"

    monkeypatch.setattr(Run, "__init__", passed)
    assert engine._attempt("dock_urgency", pending["plan"], 2, first)[0]
    assert "dock_urgency" not in engine.direct


def test_the_proposal_shows_the_size_that_will_be_made_and_the_core_is_told(tmp_path):
    from organism.organs.sizing import config_for_params, count_params

    class Tiny(_Core):
        def chat(self, messages, max_new_tokens, temperature):
            asked = messages[0]["content"]
            if intake.PLAN_ASK in asked:
                self.seen.append(asked)
                return "SIZE: 1000\nROWS: 2000\nSOURCE: s\nMINUTES: 5\nNEEDS: nothing"
            return super().chat(messages, max_new_tokens, temperature)

    core = Tiny()
    engine = _given(tmp_path, core)
    _marked(engine, [0])
    made = count_params(config_for_params(1000))
    assert made > 1000
    assert (engine.state.plan["size"], engine.state.plan["asked_size"]) == (made, 1000)
    assert engine.pending["plan"]["size"] == 1000                        # the core's own number is kept, not replaced
    asked = next(x for x in core.seen if intake.PLAN_ASK in x)
    assert f"no organ smaller than {intake.built_size(1):,} parameters" in asked
    assert f"1,000 parameters (the builder makes {made:,} for that)" in intake.plan_text(engine.pending["plan"])


@pytest.mark.parametrize("answer", [True, False, "stop", "same"])
def test_an_organ_that_differs_from_the_proposal_is_used_only_on_the_persons_word(tmp_path, monkeypatch, answer):
    engine = _given(tmp_path, _Core())
    _marked(engine, [])
    assert engine.anyway(engine.offered["id"])
    _done(engine)
    pending = engine.pending
    plan = pending["plan"]
    size = intake.built_size(plan["size"]) + (0 if answer == "same" else 1)
    rows = plan["rows"] - (0 if answer == "same" else 1100)

    class Run:
        def __init__(self, *a, **k):
            self.last_train = [("data/train.jsonl", rows)]

        def prepare(self, **k):
            pass

        def run(self):
            return SimpleNamespace(outcome="PASSED", reason="r", attempts=[{"params": size}], turns=[], asks=[])

    import organism.demo.engine as engine_mod

    registered = []
    monkeypatch.setattr(engine_mod, "TaskRun", Run)
    monkeypatch.setattr(engine_mod.jail_mod, "Jail", lambda root: SimpleNamespace(kill_all=lambda: None, clear_shared_memory=lambda: None))
    monkeypatch.setattr(engine, "_register", lambda *a: registered.append(a))
    engine.out.mkdir(parents=True, exist_ok=True)
    out = []
    first = (pending["seed"], pending["user"], pending["handed"])
    assert engine._spawn("building", lambda: out.append(engine._attempt("dock_urgency", plan, 1, first)))
    if answer != "same":
        for _ in range(600):
            if engine.state.step:
                break
            time.sleep(0.05)
        event = engine.state.events[-1]
        assert event["kind"] == "differs" and event["open"] and not registered and "dock_urgency" in engine.direct
        assert f"{size:,}" in event["text"] and f"{plan['rows']:,}" in event["text"] and f"{rows:,}" in event["text"]
        with pytest.raises(ValueError):
            engine.keep("another", True)
        if answer == "stop":
            engine.stop()
        else:
            engine.keep(engine.state.step["id"], answer)
    _wait(engine, 120)
    used = answer in (True, "same")
    assert bool(registered) is used and ("dock_urgency" in engine.direct) is not used and engine.state.step is None
    assert any(e["kind"] == "differs" for e in engine.state.events) is (answer != "same")
    if answer is False:
        assert out[0][0] is False and out[0][1]["outcome"] == "DECLINED"


def test_an_organ_that_can_do_the_task_is_used_and_nothing_is_proposed(tmp_path, monkeypatch):
    truth = {}
    import organism.demo.engine as engine_mod

    real = engine_mod.SimulatedUser

    class Remembering(real):
        def examples(self, n):
            rows = super().examples(n)
            truth.update(rows)
            return rows

    monkeypatch.setattr(engine_mod, "SimulatedUser", Remembering)
    monkeypatch.setattr(gate, "answer", lambda model, q, device: (truth.get(q, "?"), -0.1))
    core = _Core(organ_says="dock_urgency")
    organ = _tiny_organ("dock_urgency", "x", "a dock card")
    engine = _given(tmp_path, core, organ=organ)
    _marked(engine, [0])
    check = [e for e in engine.state.events if e["kind"] == "check"][-1]
    assert check["title"].startswith("A registered organ does this: Dock urgency") and "exact answer on 30/30" in check["text"]
    asked = next(s for s in core.seen if intake.ORGAN_ASK in s)
    assert "a dock card" in asked and "exact answer to 30" in asked                      # the evidence reaches the core
    assert engine.pending is None and (organ.answered, organ.refused) == (0, 0)          # a check is not served traffic
    assert not any(intake.PLAN_ASK in s for s in core.seen)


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
    start = {"title": "Ticket priority", "description": _form()["description"], "requests": "a\nb\nc"}
    assert client.post("/api/own", json=start, headers=h).json() == {"ok": True} and engine.specs[0]["title"] == "Ticket priority"
    assert "At least 3" in client.post("/api/own", json={**start, "requests": "a"}, headers=h).json()["error"]
    assert client.post("/api/provide", json={"kind": "examples", "text": "q => a"}, headers=h).json() == {"ok": True}
    assert client.post("/api/provide", json={"kind": "refusals", "text": "q"}, headers=h).status_code == 400
    assert client.post("/api/own", json=start, headers={"x-code": "wrong"}).status_code == 401
    engine.missing = lambda step, choice, text: True
    engine.mark = lambda step, wrong: False
    from organism.demo import person

    engine.examples = lambda step, form: (_ for _ in ()).throw(person.SpecError("box 1"))
    assert client.post("/api/missing", json={"id": "s", "choice": "not_needed"}, headers=h).json() == {"ok": True}
    assert "Busy" in client.post("/api/mark", json={"id": "s", "wrong": []}, headers=h).json()["error"]
    assert client.post("/api/examples", json={"id": "s"}, headers=h).json()["error"] == "box 1"


def test_a_plan_is_read_from_the_cores_lines_and_an_unclear_one_goes_back_to_it():
    plan = intake.read_plan("I think it is small.\nSIZE: 2.5M\n**ROWS:** 3,000\nSOURCE: yours\nMINUTES: 3 hours\nNEEDS: nothing")
    assert (plan["size"], plan["rows"], plan["minutes"], plan["needs"]) == (2_500_000, 3000, 180, "nothing")
    assert intake.read_plan("SIZE: 40,000,000\nROWS: 20k\nSOURCE: s\nMINUTES: 1 h 30 min\nNEEDS: n")["minutes"] == 90
    for bad, words in (("SIZE: 1-5 million", "range"), ("SIZE: large", "no number"), ("SIZE: 0", "positive")):
        with pytest.raises(ValueError, match=words):
            intake.read_plan(bad + "\nROWS: 10\nSOURCE: s\nMINUTES: 5\nNEEDS: n")

    class Vague:
        def __init__(self):
            self.calls = []

        def chat(self, messages, max_new_tokens, temperature):
            self.calls.append(messages)
            return "SIZE: 1M\nROWS: 100\nSOURCE: yours\nMINUTES: about an hour\nNEEDS: nothing"

    core = Vague()
    with pytest.raises(intake.Unreadable, match="MINUTES"):
        intake.propose_plan(core, "a task", [("q", "a")], 0, 0, "facts")
    assert len(core.calls) == intake.READ_TRIES and "could not be read" in core.calls[-1][-1]["content"]


def test_the_session_time_left_is_a_fact_where_it_is_known(tmp_path):
    (tmp_path / "uptime").write_text("7200.0 1.0")
    (tmp_path / "kaggle").mkdir()
    up, kag, none = str(tmp_path / "uptime"), str(tmp_path / "kaggle"), str(tmp_path / "none")
    text, left = intake.session_facts(up, kag, none, env={})
    assert left == 600 and "10.0 h are left" in text
    assert intake.session_facts(up, none, none, env={})[1] is None
    # Colab has a /kaggle folder too: its own variable decides
    text, left = intake.session_facts(up, kag, none, env={"COLAB_RELEASE_TAG": "x"})
    assert left is None and "Colab session" in text and "Kaggle" not in text
    assert intake.session_facts(up, none, none, env={"KAGGLE_KERNEL_RUN_TYPE": "Batch", "COLAB_RELEASE_TAG": "x"})[1] == 600
    assert "1,000" in intake.measured_facts()


def test_one_command_may_run_for_all_the_time_the_task_has(tmp_path):
    from organism.agent.actions import Action
    from organism.agent.jail import Result
    from organism.agent.loop import TaskRun

    seen = []

    class FakeJail:
        def run(self, argv, timeout_s, **kw):
            seen.append(timeout_s)
            return Result(None, "", timeout_s, 0, 0)

    run = TaskRun(None, FakeJail(), None, "t", "d", "s", tmp_path, time.time() + 3 * 3600, "", "cpu")
    out, _ok = run.act_one(Action("RUN", "python train.py"))
    assert 3 * 3600 - 60 < seen[0] <= 3 * 3600 and out.startswith("stopped: the task's time ended")


def test_waiting_for_the_person_ends_when_they_answer_stop_or_time_runs_out():  # no time limit of its own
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
    engine = Engine(state, scripted.ScriptedCore(plan), work / "out", work / "jail", "cpu",
                    lock=[str(repo), str(work / "out"), "/root"])
    assert engine.prepare(), [e["text"] for e in state.events]
    assert engine.build_own(person.make_task("Ticket priority", _form()["description"], "x one\ny two\nz three"))
    _wait(engine)
    assert engine.missing(engine.step["id"], "cannot")
    _wait(engine)
    assert engine.examples(engine.step["id"], {k: v for k, v in _form().items() if k not in ("title", "description")})
    _wait(engine)
    assert engine.decide(state.plan["id"], True)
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


def test_the_public_notebooks_stay_on_the_basic_demo():
    """Posts link these two files on main, so main's later code must not reach them: one clones a fixed tag, the other carries the
    tagged code inside itself. Rebuilding it from main would put the newer flow in front of visitors."""
    import base64
    import json
    import zlib
    from pathlib import Path

    books = Path(__file__).resolve().parents[2] / "notebooks"
    colab = json.loads((books / "organism_colab_gpu.ipynb").read_text(encoding="utf-8"))["cells"]
    source = "".join("".join(c["source"]) for c in colab if c["cell_type"] == "code")
    assert 'REF = "demo-basic-2"' in source and '"--branch", REF, URL, ROOT' in source
    live = json.loads((books / "organism_live_demo.ipynb").read_text(encoding="utf-8"))["cells"]
    blob = "".join(live[1]["source"]).split('BUNDLE = "')[1].split('"')[0]
    files = json.loads(zlib.decompress(base64.b64decode(blob)))
    assert "organism/demo/engine.py" in files and "organism/agent/intake.py" not in files


def test_the_whats_missing_notebook_runs_main_and_says_it_is_untried():
    import ast
    import json

    nb = json.loads((Path(__file__).resolve().parents[2] / "notebooks" / "organism_whats_missing.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    code = "\n".join(c for c, cell in zip(cells, nb["cells"]) if cell["cell_type"] == "code")
    for c, cell in zip(cells, nb["cells"]):
        if cell["cell_type"] == "code":
            ast.parse(c)
    assert "demo-basic" not in code and "organism.demo.launch" in code and "HF_TOKEN" not in code
    assert "have not been run with a real core" in cells[0]


def test_the_example_prompt_is_on_the_page_and_its_format_parses():
    import json
    from pathlib import Path

    from organism.demo import person, server

    root = Path(__file__).resolve().parents[2]
    prompt = (root / "organism" / "demo" / "static" / "example_prompt.txt").read_text(encoding="utf-8")
    assert "{TASK}" in prompt and "`" * 3 not in prompt and "request => exact answer" in prompt
    page = server.page()
    assert "__EXAMPLE_PROMPT__" not in page and json.dumps(prompt.splitlines()[0])[1:-1] in page
    # the four blocks in the shape the prompt asks for, read by the page's own parser
    spec = person.make_spec(
        "Sample task", "Say which of two labels a short message gets.",
        "first sample request => label one\nsecond sample request => label two\n",
        "a sample request to refuse\n",
        "\n".join(f"new request {i} => label one" for i in range(3)),
        "\n".join(f"new request to refuse {i}" for i in range(3)))
    assert spec["examples"][0] == ("first sample request", "label one") and len(spec["held_refuse"]) == 3


def test_the_page_says_there_is_no_time_limit(tmp_path):
    engine = _watching_engine(tmp_path)
    engine._observe({"kind": "thinking", "turn": 3, "minutes_left": float("inf")})
    assert engine.state.status["detail"] == "no time limit"


def test_fewer_rows_than_asked_for_are_accepted_and_the_person_is_asked_once(tmp_path):
    from organism.demo import person

    asked = []

    def more(kind, n):
        asked.append(n)
        return [(f"q{i}", "a") for i in range(n - 2)]

    user = person.PersonUser({"examples": [], "refusals": [], "held_correct": [], "held_refuse": []}, more)
    user.asking = True
    assert len(user.examples(100)) == 98 and asked == [100]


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
