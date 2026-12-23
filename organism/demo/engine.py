"""The chat's worker: one job at a time (build an organ, or answer a request), every step reported to `DemoState`.

Building an organ is the evidence run's own loop (`organism.agent.loop.TaskRun`), unchanged: the core writes and runs its
scripts in the sandbox, asks the user for more, trains, submits to the gate. This module only watches it, shows it, and
registers the organ the gate passed. The held-out and must-refuse requests are drawn inside this process and never enter the
sandbox. The gate here is the demo's, not the pre-registered evidence.
"""
from __future__ import annotations

import json
import math
import random
import re
import threading
import time
import traceback
import uuid
from pathlib import Path

from organism.agent import gate, jail as jail_mod, session
from organism.agent.loop import GIVEN_EXAMPLES, GIVEN_INPUTS, GIVEN_REFUSALS, TaskRun
from organism.agent.user import SimulatedUser
from organism.demo import organs, person, tasks
from organism.demo.state import DemoState, Stopped

EPOCH_LINE = re.compile(r"^epoch (\d+)/(\d+) train_loss ([\d.]+) val_loss ([\d.]+) best ([\d.]+)")
MINUTES_PER_BUILD = 0.0        # a limit on one organ over all its attempts; 0: none, the person presses Stop
ATTEMPT_MINUTES = 0.0          # a limit on one attempt; 0: none. A failed attempt is followed by another with a fresh seed
WORKED_EXAMPLES = 8            # request/answer pairs in an organ's card and in the routing question
MIN_ATTEMPT_MINUTES = 4.0      # under a total limit, no new attempt starts with less than this left


class Engine:
    def __init__(self, state: DemoState, core, out: Path, jail_root: Path, device: str, minutes: float = MINUTES_PER_BUILD,
                 attempt_minutes: float = ATTEMPT_MINUTES, lock=(), secret_files=(), secret_strings=(), check_core=lambda: None, given: tuple = None):
        self.state, self.core, self.out, self.jail_root, self.device = state, core, Path(out), Path(jail_root), device
        self.minutes, self.attempt_minutes = minutes, attempt_minutes
        self.given = given or (GIVEN_EXAMPLES, GIVEN_REFUSALS, GIVEN_INPUTS)    # the volumes the evidence run measured
        self.lock, self.secret_files, self.secret_strings, self.check_core = lock, secret_files, secret_strings, check_core
        self.store = organs.OrganStore(device)
        self._action_id = ""
        self.samples: dict = {}        # organ name -> sample requests the chat offers as clickable examples
        self.own: dict = {}            # name -> what a person typed for a task of their own (title, description, examples, ...)
        self._provided: list = []      # what the person typed when the core asked them for more
        self._jail = None              # the running attempt's sandbox, so Stop can end its command at once

    # ------------------------------------------------------------ before the first job
    def prepare(self) -> bool:
        """The sandbox is attacked and the tools are tried inside it. The chat does not open on a failure."""
        st = self.state
        st.set_status("checking the sandbox", "the scripts the core writes run in it")
        probe = session.check_sandbox(jail_mod.Jail(self.jail_root), self.lock, self.secret_files, self.secret_strings)
        st.emit("system", f"Sandbox check: {'passed' if probe['passed'] else 'FAILED'}",
                f"{probe.get('n', 0)} escape attempts made (files, network, processes, other users). "
                + ("None got out." if probe["passed"] else f"Reached: {probe.get('reached') or probe.get('error')}"))
        if not probe["passed"]:
            return False
        jail = jail_mod.Jail(self.jail_root)
        jail.setup()
        st.set_status("checking the tools inside the sandbox", "train an organ for a few seconds, ask the core from a script")
        smoke = session.smoke(jail, self.core, self.device)
        st.emit("system", f"Tool check: {'passed' if smoke['passed'] else 'FAILED'}", f"{smoke['seconds']} s. "
                + ("" if smoke["passed"] else smoke["output"][-800:]))
        return smoke["passed"]

    # ------------------------------------------------------------ jobs
    def build(self, name: str) -> bool:
        tasks.task(name)
        return self._spawn(f"building the {name} organ", lambda: self._build(name))

    def build_own(self, spec: dict) -> bool:
        """A task the person typed (`person.make_spec`): untested, may fail. The same loop and gate as the listed tasks."""
        name = f"own_{len(self.own) + 1}"
        self.own[name] = spec
        return self._spawn(f"building your own task: {spec['title']}", lambda: self._build(name))

    def provide(self, kind: str, text: str) -> None:
        """What the person typed when the core asked for more: answered examples or requests to refuse. Empty means no more."""
        with self.state.lock:
            need = self.state.need
        if not need or need["kind"] != kind:
            raise ValueError("The core is not asking for that now.")
        rows = person.parse_answered(text, "Your answers") if kind == "examples" else person.parse_requests(text, "Your requests")
        self._provided.append(rows)

    def title(self, name: str) -> str:
        return self.own[name]["title"] if name in self.own else tasks.TITLES[name]

    def ask(self, text: str) -> bool:
        return self._spawn("answering", lambda: self._answer(text))

    def stop(self) -> None:
        with self.state.lock:
            if not self.state.busy:
                return
            self.state.stop_requested = True
            jail = self._jail
        if jail is not None:       # a silent command would otherwise run on until its own limit
            try:
                jail.kill_all()
            except Exception:  # noqa: BLE001 -- the stop request still ends the job at the next step
                traceback.print_exc()

    def _spawn(self, what: str, job) -> bool:
        if not self.state.begin(what):
            return False

        def work() -> None:
            try:
                job()
            except Stopped:
                self.state.emit("system", "Stopped", "You stopped it. Whatever was running in the sandbox was killed.")
            except Exception as exc:  # noqa: BLE001 -- shown in the chat, which stays up
                self.state.emit("error", "Something failed", repr(exc), detail=traceback.format_exc()[-3000:])
                traceback.print_exc()
            finally:
                self._jail = None
                self.state.end()
                self.state.set_status("ready")

        threading.Thread(target=work, daemon=True).start()
        return True

    # ------------------------------------------------------------ building an organ
    def _build(self, name: str) -> None:
        """Attempts, each with a fresh seed (fresh examples, held-out and refusal draws), until one passes the gate or the
        user stops it (or a time limit, if one was set, is used up). Every attempt is shown and counted."""
        st = self.state
        title = self.title(name)
        end, n, record = time.time() + (self.minutes or math.inf) * 60, 0, []
        while True:
            left = (end - time.time()) / 60
            if n and left < MIN_ATTEMPT_MINUTES:
                break
            n += 1
            minutes = min(self.attempt_minutes or math.inf, left)
            st.emit("system", f"Attempt {n} of the {title} organ",
                    "A fresh seed: new examples and new held-out requests. "
                    + (f"{minutes:.0f} minutes for this attempt" if math.isfinite(minutes) else "No time limit: it goes on until "
                       "it passes the gate or the core gives up, and you can press Stop at any time")
                    + (f", {left:.0f} minutes left in total." if math.isfinite(left) else "."), attempt=n)
            passed, summary = self._attempt(name, minutes, n)
            record.append(summary)
            if passed:
                return
            st.emit("system", f"Attempt {n} ended: {summary['outcome']}", f"{summary['reason']}. {summary['gate_attempts']} gate "
                    f"attempt(s). Nothing was registered.", outcome=summary["outcome"])
        scores = [a for r in record for a in r.get("attempts", [])]
        best = max(scores, key=lambda a: (a["correct_right"] + a["refused"]), default=None)
        st.emit("system", f"No organ for {title}", f"{len(record)} attempt(s) in {self.minutes:.0f} minutes, none passed "
                "the gate. Nothing was registered. "
                + (f"The best gate score: {gate.line(best)} " if best else "The core never submitted an organ to the gate. ")
                + "You can press the task again.", outcome="FAILED")

    def _attempt(self, name: str, minutes: float, n: int) -> tuple:
        st = self.state
        own = self.own.get(name)
        description = own["description"] if own else tasks.description(name)
        seed = f"demo-{uuid.uuid4().hex[:8]}"
        user = person.PersonUser(own, self._ask_person) if own else SimulatedUser(tasks.task(name), seed)
        jail = self._jail = jail_mod.Jail(self.jail_root)
        run = TaskRun(self.core, jail, user, name, description, seed, self.out / "runs",
                      time.time() + minutes * 60, session.machine_facts(self.core), self.device,
                      log=lambda line: print(line, flush=True), observe=self._observe, given=self.given)
        st.set_status("setting up the task folder", name)
        run.prepare()
        if own:
            user.asking = True       # from now on, asking for more asks the person
            attached = (f"{run.given_examples} answered examples and {run.given_refusals} requests to refuse, typed by you, are "
                        f"attached. The core may ask you for more here. {len(own['held_correct'])} answered and "
                        f"{len(own['held_refuse'])} must-refuse requests you typed are held back for the gate; the core never sees them.")
        else:
            attached = (f"{run.given_examples} answered examples, {run.given_refusals} requests to refuse and "
                        f"{len(run.inputs_given)} requests without answers are attached (a stand-in user that draws from the "
                        f"task's generator); the core may ask for more.")
        st.emit("user", self.title(name), description, rows=[{"input": q, "output": a} for q, a in run.first[:tasks.SHOWN_ROWS]],
                attached=attached)
        started = time.time()
        final = run.run()
        jail.kill_all()
        jail.clear_shared_memory()
        self.check_core()
        summary = {"task": name, "seed": seed, "attempt": n, "outcome": final.outcome, "reason": final.reason,
                   "turns": len(final.turns), "seconds": round(time.time() - started, 1), "asks": final.asks,
                   "gate_attempts": len(final.attempts),
                   "attempts": [{k: v for k, v in a.items() if k != "serve"} for a in final.attempts]}
        (self.out / f"build_{name}_{seed}.json").write_text(json.dumps(summary, default=str), encoding="utf-8")
        if final.outcome != "PASSED":
            return False, summary
        self._register(run, name, description, started, n)
        return True, summary

    def _register(self, run: TaskRun, name: str, description: str, started: float, build_attempt: int) -> None:
        st = self.state
        attempt = run.s.attempts[-1]
        kept = run.out / "kept" / name / f"attempt{attempt['attempt']}"
        model, serve = gate.load_organ((kept / "organ.pt").read_bytes(), (kept / "serve.json").read_text(encoding="utf-8"))
        st.set_status("the core is writing the organ's card")
        examples = organs.diverse(run.first, WORKED_EXAMPLES)
        card = organs.make_card(self.core, description, examples)
        self.store.add(organs.Organ(name=name, card=card, examples=examples, attempt=build_attempt, model=model, serve=serve, params=attempt["params"], gate=attempt,
                                    seconds=time.time() - started, sha256=attempt["sha256"]))
        if name in self.own:
            self.samples[name] = [q for q, _a in self.own[name]["examples"][:3]]      # the person's own requests
        else:
            self.samples[name] = [q for q, _a in (tasks.task(name).sample(random.Random(f"sample:{name}:{i}")) for i in range(4))]
        self._publish_organs()
        st.emit("organ", f"Organ registered: {self.title(name)}", card, name=name, params=attempt["params"],
                seconds=round(time.time() - started), gate=gate.line(attempt), build_attempt=build_attempt)

    def _publish_organs(self) -> None:
        with self.state.lock:
            self.state.organs = [{"name": o.name, "title": self.title(o.name), "own": o.name in self.own, "card": o.card, "params": o.params,
                                  "seconds": round(o.seconds), "attempt": o.attempt, "answered": o.answered, "refused": o.refused,
                                  "samples": self.samples.get(o.name, []),
                                  "gate": {k: o.gate[k] for k in ("first_right", "first_n", "correct_right", "correct_n",
                                                                    "refused", "refuse_n")}}
                                 for o in self.store.organs.values()]

    def _ask_person(self, kind: str, n: int) -> list:
        """The core asked for more than the person typed: the page shows a box, and the job waits for the answer."""
        st = self.state
        what = "answered examples (request => answer)" if kind == "examples" else "requests that must be refused"
        with st.lock:
            st.need = {"kind": kind, "n": n, "text": f"The core is asking you for {n} more {what}. Type them below, or say there are none."}
            self._provided.clear()
        st.emit("system", f"The core asks you for {n} more {kind}", st.need["text"])
        st.set_status("waiting for you", f"the core asked for {n} more {kind}; up to {person.MORE_WAIT_SECONDS // 60} minutes")
        try:
            got = person.wait_for(lambda: self._provided.pop(0) if self._provided else None, st.check_stop)
        finally:
            with st.lock:
                st.need = None
        return got or []

    # ------------------------------------------------------------ watching the loop
    def _observe(self, e: dict) -> None:
        st, kind = self.state, e["kind"]
        st.check_stop()
        if kind == "thinking":
            st.set_status(f"the core is writing step {e['turn']}", f"{e['minutes_left']:.0f} min left for this task" if math.isfinite(e["minutes_left"]) else "no time limit")
        elif kind == "reply":
            st.emit("core", f"Step {e['turn']}", e["text"], seconds=round(e["seconds"], 1))
        elif kind == "action_start":
            self._action_id = st.emit("ask" if e["name"] == "ASK" else "action", f"{e['name']} {e['arg']}", "", running=True)
            st.set_status(f"running: {e['name']} {e['arg'][:70]}")
        elif kind == "action":
            st.update(self._action_id, title=f"{e['name']} {e['arg']}", text=e["result"], running=False, ok=e["ok"])
        elif kind == "output":
            m = EPOCH_LINE.match(e["line"].strip())
            st.output_line(e["line"])
            if m:
                epoch, total = int(m[1]), int(m[2])
                st.train_point(epoch, total, float(m[3]), float(m[4]), float(m[5]))
                st.set_status(f"training the organ: epoch {epoch}/{total}", f"validation loss {m[4]} (best {m[5]})")
        elif kind == "script_asks":
            st.set_status("a script is asking the core", f"{e['done']}/{e['total']} prompts answered")
        elif kind == "gate":
            st.emit("gate", f"Gate attempt {e['attempt']}: {'PASSED' if e['passed'] else 'not passed'}", e["line"],
                    passed=e["passed"], scores={k: e[k] for k in ("first_right", "first_n", "correct_right", "correct_n",
                                                                  "refused", "refuse_n")})

    # ------------------------------------------------------------ answering
    def _answer(self, text: str) -> None:
        st = self.state
        st.emit("user", "You", text)
        if not self.store.organs:
            st.emit("system", "No organ yet", "Nothing has been built in this session. Pick a task to teach the core first.")
            return
        st.set_status("routing", "the core reads each organ's card and says YES or NO")
        out = self.store.serve(self.core, text)
        self._publish_organs()
        winner = out["winner"]
        if winner:
            answer = self.store.organs[winner["organ"]]
            raw = winner["raw"]
            st.emit("answer", raw, "", organ=winner["organ"], organ_title=self.title(winner["organ"]),
                    confidence=round(winner["confidence"], 3), params=answer.params, routes=out["routes"], tried=out["tried"])
        elif out["tried"]:
            st.emit("refusal", "Refused", "The core sent it to " + ", ".join(t["organ"] for t in out["tried"])
                    + ", and the organ refused it (it answered REFUSE or fell below its confidence floor).",
                    routes=out["routes"], tried=out["tried"])
        else:
            st.emit("refusal", "Refused", "No organ's card takes this request. The core does not answer in an organ's place.",
                    routes=out["routes"], tried=[])
