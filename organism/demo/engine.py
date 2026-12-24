"""The chat's worker: one job at a time (look at a task, build an organ, or answer a request), every step reported to
`DemoState`.

A task the user gives goes through `organism.agent.intake` first: does the core do it itself, does a registered organ do
it, and if neither, what does the core propose to build. Nothing is built before the user says yes to that plan. The time
in it is the core's estimate: a build has no time limit, and the person can press Stop.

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

from organism.agent import gate, intake, jail as jail_mod, session
from organism.agent.loop import GIVEN_EXAMPLES, GIVEN_INPUTS, GIVEN_REFUSALS, TaskRun
from organism.agent.user import SimulatedUser
from organism.demo import organs, person, tasks
from organism.demo.state import DemoState, Stopped

EPOCH_LINE = re.compile(r"^epoch (\d+)/(\d+) train_loss ([\d.]+) val_loss ([\d.]+) best ([\d.]+)")
WORKED_EXAMPLES = 8            # request/answer pairs in an organ's card and in the routing question
TRIES = 5                      # requests the core answers for the person to check; one wrong answer means examples are needed


class Engine:
    def __init__(self, state: DemoState, core, out: Path, jail_root: Path, device: str, lock=(), secret_files=(),
                 secret_strings=(), check_core=lambda: None, given: tuple = None):
        self.state, self.core, self.out, self.jail_root, self.device = state, core, Path(out), Path(jail_root), device
        self.step: dict = None         # what the flow is waiting for from the person: the missing piece, marks or examples
        self.added: dict = {}          # name -> what the person added when the core said something was missing
        self.direct: dict = {}         # tasks the core does itself: name -> {description, examples, ...}
        self.pending: dict = None      # the proposed build waiting for the user's yes or no
        self.offered: dict = None      # a task found already served, which the user may still ask to have built
        self._waited = 0.0             # seconds spent waiting for the person: not counted in the time a build took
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
        """The user gives a listed task. Nothing is built yet: the core looks at it and, at most, proposes a build."""
        tasks.task(name)
        return self._spawn(f"looking at the {name} task", lambda: self._consider(name))

    def build_own(self, spec: dict) -> bool:
        """A task the person typed (`person.make_task`): untested, may fail. The same steps as the listed tasks."""
        name = f"own_{len(self.own) + 1}"
        self.own[name] = spec
        return self._spawn(f"looking at your own task: {spec['title']}", lambda: self._consider(name))

    # ------------------------------------------------------------ the person's answers to the three questions
    def _waiting_for(self, kind: str, step_id: str) -> dict:
        step = self.step
        if not step or step["id"] != step_id or step["kind"] != kind:
            raise ValueError("That question is no longer open.")
        return step

    def missing(self, step_id: str, choice: str, text: str = "") -> bool:
        """About what the core says is missing: "answer" (in words), "not_needed", or "cannot" say it in words."""
        step = self._waiting_for("missing", step_id)
        task, text = step["task"], str(text).strip()[:500]
        if choice not in ("answer", "not_needed", "cannot") or (choice == "answer" and not text):
            raise ValueError("Answer in a sentence, say it does not matter, or say you cannot put it into words.")
        if choice == "answer":
            self.added[task["name"]] = text
        job = ((lambda: self._need_examples(task, "You could not put the missing piece into words."))
               if choice == "cannot" else (lambda: self._try(task)))
        said = {"answer": f"You said: {text}", "not_needed": "You said it does not matter.",
                "cannot": "You said you can only show it."}[choice]
        return self._answered(said, f"working on the {self.title(task['name'])} task", job)

    def mark(self, step_id: str, wrong: list) -> bool:
        """Which of the core's answers to the tried requests are wrong. None wrong: the core does the task itself."""
        step = self._waiting_for("tries", step_id)
        task, rows = step["task"], step["rows"]
        if not all(isinstance(i, int) and 0 <= i < len(rows) for i in wrong):
            raise ValueError("Mark answers from the list.")
        wrong = sorted(set(wrong))
        job = ((lambda: self._need_examples(task, f"You marked {len(wrong)} of {len(rows)} answers wrong."))
               if wrong else (lambda: self._serve_directly(task, rows)))
        said = f"You marked {len(wrong)} of {len(rows)} wrong." if wrong else "You marked none wrong."
        return self._answered(said, f"working on the {self.title(task['name'])} task", job)

    def examples(self, step_id: str, form: dict) -> bool:
        """The four boxes of a task of the person's own, given only once the core needs them."""
        task = self._waiting_for("examples", step_id)["task"]
        name, own = task["name"], self.own[task["name"]]
        spec = person.make_spec(own["title"], own["description"], *(form.get(k, "") for k in
                                ("examples", "refusals", "held_correct", "held_refuse")))
        seen = set(task["tried"])
        if seen & ({q for q, _a in spec["held_correct"]} | set(spec["held_refuse"])):
            raise person.SpecError("A held-out request is one the core has already tried. Held-out requests must be new to it.")
        def job() -> None:
            self.own[name] = {**own, **spec}
            self._with_examples(task)

        return self._answered("You gave the examples.", f"looking at your examples for {own['title']}", job)

    def _answered(self, said: str, what: str, job) -> bool:
        """Starts the next job and closes the question first, inside it: the job may open the next question."""
        def closing_first() -> None:
            self._close_step(said)
            job()

        return self._spawn(what, closing_first)

    def _wait_for(self, kind: str, task: dict, event: str, **extra) -> None:
        step_id = uuid.uuid4().hex[:8]
        with self.state.lock:
            self.step = {"id": step_id, "kind": kind, "task": task, "event": event, **extra}
            self.state.step = {"id": step_id, "kind": kind, "task": task["name"]}
        self.state.update(event, step_id=step_id, open=True, answer="")

    def _close_step(self, answer: str) -> None:
        with self.state.lock:
            step, self.step, self.state.step = self.step, None, None
        if step:
            self.state.update(step["event"], open=False, answer=answer)

    def decide(self, plan_id: str, yes: bool) -> bool:
        """The user's answer to the proposed build. False when the engine is busy with something else."""
        pending = self.pending
        if not pending or pending["id"] != plan_id:
            raise ValueError("That proposal is no longer open.")
        if yes:
            name = pending["name"]
            if not self._spawn(f"building the {self.title(name)} organ", lambda: self._build(pending)):
                return False
        self._close_plan("You said yes." if yes else "You said no. Nothing is built.")
        return True

    def anyway(self, offer_id: str) -> bool:
        """The core (or a registered organ) already does the task, and the person wants an organ all the same. False when busy."""
        offer = self.offered
        if not offer or offer["id"] != offer_id:
            raise ValueError("That choice is no longer open.")
        task = {k: v for k, v in offer.items() if k not in ("id", "event")}
        job = ((lambda: self._propose(task)) if task.get("handed") else
               (lambda: self._need_examples(task, "You chose to build anyway.", look_for_organs=False)))
        def closing_first() -> None:
            self._close_offer("You chose to build anyway.")
            job()

        return self._spawn(f"planning the {self.title(task['name'])} organ", closing_first)

    def _offer(self, task: dict, event: str) -> None:
        offer_id = uuid.uuid4().hex[:8]
        with self.state.lock:
            self.offered = {**task, "id": offer_id, "event": event}
        self.state.update(event, offer_id=offer_id, open=True, answer="")

    def _close_offer(self, answer: str) -> None:
        with self.state.lock:
            offer, self.offered = self.offered, None
        if offer:
            self.state.update(offer["event"], open=False, answer=answer)

    def _close_plan(self, answer: str) -> None:
        with self.state.lock:
            pending, self.pending, self.state.plan = self.pending, None, None
        if pending:
            self.state.update(pending["event"], open=False, answer=answer)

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

    # ------------------------------------------------------------ before anything is built
    def description_of(self, name: str) -> str:
        """The task as the person gave it, with what they added when the core asked."""
        base = self.own[name]["description"] if name in self.own else tasks.description(name)
        return base + (f"\nThe user added: {self.added[name]}" if name in self.added else "")

    def _user(self, name: str, seed: str):
        own = self.own.get(name)
        return person.PersonUser(own, self._ask_person) if own else SimulatedUser(tasks.task(name), seed)

    def _hand_over(self, user) -> tuple:
        n_examples, n_refusals, n_inputs = self.given
        return user.examples(n_examples), user.refusals(n_refusals), user.inputs(n_inputs)

    def _consider(self, name: str) -> None:
        """The person's flow starts with the description alone: the core says what it does not say."""
        st = self.state
        self._close_plan("Dropped: you gave another task.")
        self._close_offer("")
        self._close_step("Dropped: you gave another task.")
        self.added.pop(name, None)
        task = {"name": name, "seed": f"demo-{uuid.uuid4().hex[:8]}", "user": None, "handed": None, "tried": []}
        st.emit("user", self.title(name), self.description_of(name), attached="No examples are attached: the core reads only this.")
        st.set_status("the core reads the task for what it does not say")
        found = intake.missing_check(self.core, self.description_of(name))
        st.check_stop()
        if found["missing"]:
            event = st.emit("missing", "The core says something is missing", found["missing"], reply=found["reply"])
            self._wait_for("missing", task, event)
            return
        st.emit("check", "The core says nothing is missing", "You check its answers next.", reply=found["reply"])
        self._try(task)

    def _try(self, task: dict) -> None:
        """The core answers a few real requests from the description; the person says which are wrong."""
        st, name = self.state, task["name"]
        st.set_status("the core answers a few requests")
        if name in self.own:
            requests, truth = self.own[name]["requests"][:TRIES], {}
        else:
            task["user"] = task["user"] or self._user(name, task["seed"])
            requests = task["user"].inputs(TRIES)        # a stand-in for the person: it also knows the right answers
            truth = task["user"].truth
        got = intake.answer_directly(self.core, self.description_of(name), [], requests)
        st.check_stop()
        task["tried"] = list(requests)
        rows = [{"input": q, "output": a, "expected": truth.get(q, "")} for q, a in zip(requests, got)]
        event = st.emit("tries", "Mark the answers that are wrong", "", rows=rows)
        self._wait_for("tries", task, event, rows=rows)

    def _serve_directly(self, task: dict, rows: list) -> None:
        name = task["name"]
        self.direct[name] = {"title": self.title(name), "description": self.description_of(name),
                             "examples": [(r["input"], r["output"]) for r in rows], "n": len(rows)}
        self.samples[name] = [r["input"] for r in rows[:3]]
        self._publish_organs()
        event = self.state.emit("check", "The core does this task itself: nothing is built",
                                "Ask it below. You checked its answers; no organ was trained and no gate tested this.")
        self._offer(task, event)

    def _need_examples(self, task: dict, why: str, look_for_organs: bool = True) -> None:
        """Only now are examples asked for. A listed task's stand-in hands them over; a person types them."""
        task["look_for_organs"] = look_for_organs
        name = task["name"]
        if name in self.own and "examples" not in self.own[name]:
            event = self.state.emit("examples", "Now the examples", f"{why} Fill in the four boxes on the left; "
                                    "the core then proposes an organ, and nothing is built without your yes.")
            self._wait_for("examples", task, event)
            return
        self.state.emit("system", "Examples are needed", why)
        self._with_examples(task)

    def _with_examples(self, task: dict) -> None:
        """Examples in hand: a registered organ that already does the task, else the core's proposal."""
        st, name = self.state, task["name"]
        if task["user"] is None or name in self.own:
            task["user"] = self._user(name, task["seed"])
        task["handed"] = first, refusals, inputs = self._hand_over(task["user"])
        who = "typed by you" if name in self.own else "from a stand-in user that draws from the task's generator"
        st.emit("system", "The examples", f"{len(first)} answered, {len(refusals)} to refuse, {len(inputs)} without answers, {who}.")
        if task.get("look_for_organs", True) and self.store.organs:
            st.set_status("the core checks the registered organs")
            found = intake.organ_check(self.core, self.description_of(name), first, self.store.organs,
                                       lambda core, q: self.store.route(core, q), self.device)
            st.check_stop()
            lines = "; ".join(f"{self.title(n)}: YES to {f['takes']}/{f['asked']} requests, exact answer on {f['right']}/{f['n']}"
                              for n, f in found["facts"].items())
            winner = found["organ"]
            event = st.emit("check", f"A registered organ does this: {self.title(winner)}. Nothing is built" if winner
                            else "No registered organ does this", f"{lines}.", reply=found["reply"])
            if winner:
                st.emit("system", "Ask it below", f"The {self.title(winner)} organ passed the gate on its own task; it was not "
                        "tested by the gate again for this one.")
                self._offer(task, event)
                return
        self._propose(task)

    def _propose(self, task: dict) -> None:
        """The core's proposal of a build, which waits for the person's yes or no."""
        st = self.state
        name, seed, user, handed = (task[k] for k in ("name", "seed", "user", "handed"))
        title, description = self.title(name), self.description_of(name)
        first, refusals, inputs = handed
        st.set_status("the core is working out what a build would take")
        session_text, minutes_left = intake.session_facts()
        facts = f"{session.machine_facts(self.core)}\n{session_text}\n{intake.builder_facts()}"
        plan = intake.propose_plan(self.core, description, first, len(refusals), len(inputs), facts)
        st.check_stop()
        warning = ""
        if minutes_left is not None and plan["minutes"] > minutes_left:
            warning = (f"It asks for {plan['minutes']:.0f} minutes and this session has about {minutes_left:.0f} left: the session "
                       "would end first.")
        plan_id = uuid.uuid4().hex[:8]
        # the person is shown the size that will really be made, and the core's own number beside it when they differ
        shown = {k: plan[k] for k in ("size", "rows", "source", "minutes", "needs")}
        shown.update(size=intake.built_size(plan["size"]), asked_size=plan["size"])
        event = st.emit("plan", f"The core proposes an organ for {title}. Build it?", "", plan_id=plan_id, plan=shown,
                        facts=facts, warning=warning, reply=plan["reply"], open=True, answer="")
        with st.lock:
            self.pending = {"id": plan_id, "name": name, "seed": seed, "user": user, "handed": handed, "plan": plan, "event": event}
            st.plan = {"id": plan_id, "task": name, **shown}

    # ------------------------------------------------------------ building an organ
    def _build(self, pending: dict) -> None:
        """Builds what the user said yes to. There is no time limit: the time in the plan is the core's estimate, and the core
        may submit to the gate as often as it likes. Only a run that stopped as stuck (the same reply over and over, not a
        decision of the core's) is started again with a fresh seed; a GIVEUP is the core's answer and ends the build."""
        st = self.state
        name, plan = pending["name"], pending["plan"]
        title = self.title(name)
        n, record = 0, []
        first = (pending["seed"], pending["user"], pending["handed"])
        while True:
            n += 1
            st.emit("system", f"Attempt {n} of the {title} organ",
                    ("No time limit; you can press Stop at any time. " if n == 1 else
                     "A fresh seed: new examples and new held-out requests. ")
                    + f"The core's own estimate was {plan['minutes']:.0f} minutes.", attempt=n)
            passed, summary = self._attempt(name, plan, n, first)
            record.append(summary)
            first = None
            if passed:
                return
            st.emit("system", f"Attempt {n} ended: {summary['outcome']}", f"{summary['reason']}. {summary['gate_attempts']} gate "
                    f"attempt(s). Nothing was registered.", outcome=summary["outcome"])
            if summary["outcome"] != "STUCK":
                break
        scores = [a for r in record for a in r.get("attempts", [])]
        best = max(scores, key=lambda a: (a["correct_right"] + a["refused"]), default=None)
        st.emit("system", f"No organ for {title}", f"{len(record)} attempt(s), "
                "none passed the gate. Nothing was registered. "
                + (f"The best gate score: {gate.line(best)} " if best else "The core never submitted an organ to the gate. ")
                + "You can give the task again to get a new proposal.", outcome="FAILED")

    def _attempt(self, name: str, plan: dict, n: int, first: tuple = None) -> tuple:
        """`first` is (seed, user, handed) from the plan step; a further attempt draws its own with a new seed."""
        st = self.state
        if first:
            seed, user, handed = first
        else:
            seed = f"demo-{uuid.uuid4().hex[:8]}"
            user = self._user(name, seed)
            handed = self._hand_over(user)
        description = self.description_of(name)
        jail = self._jail = jail_mod.Jail(self.jail_root)
        run = TaskRun(self.core, jail, user, name, description, seed, self.out / "runs",
                      math.inf, session.machine_facts(self.core), self.device,
                      log=lambda line: print(line, flush=True), observe=self._observe, given=self.given,
                      plan=intake.plan_text(plan))
        st.set_status("setting up the task folder", name)
        run.prepare(handed=handed)
        if name in self.own:
            user.asking = True       # from now on, asking for more asks the person
        started, waited = time.time(), self._waited
        final = run.run()
        jail.kill_all()
        jail.clear_shared_memory()
        self.check_core()
        used = {"minutes": round((time.time() - started - (self._waited - waited)) / 60, 1),
                "rows": sum(n_rows for _f, n_rows in run.last_train),
                "size": final.attempts[-1]["params"] if final.attempts else None}
        summary = {"task": name, "seed": seed, "attempt": n, "outcome": final.outcome, "reason": final.reason,
                   "turns": len(final.turns), "seconds": round(time.time() - started, 1), "asks": final.asks,
                   "plan": {k: v for k, v in plan.items() if k != "reply"}, "used": used,
                   "gate_attempts": len(final.attempts),
                   "attempts": [{k: v for k, v in a.items() if k != "serve"} for a in final.attempts]}
        (self.out / f"build_{name}_{seed}.json").write_text(json.dumps(summary, default=str), encoding="utf-8")
        if final.outcome != "PASSED":
            return False, summary
        if not self._as_approved(name, plan, used):
            summary.update(outcome="DECLINED", reason="it passed the gate, but you did not accept that it differs from the proposal")
            (self.out / f"build_{name}_{seed}.json").write_text(json.dumps(summary, default=str), encoding="utf-8")
            return False, summary
        self.direct.pop(name, None)     # built on the person's word: from here the organ serves this task, not the core
        self._register(run, name, description, started, n)
        st.emit("system", "Proposed and used", f"Size {intake.built_size(plan['size']):,} proposed, {used['size']:,} built; rows {plan['rows']:,} "
                f"proposed, {used['rows']:,} in the last training; {plan['minutes']:.0f} minutes estimated, {used['minutes']} taken "
                "by this attempt.")
        return True, summary

    def _as_approved(self, name: str, plan: dict, used: dict) -> bool:
        """True when the finished organ is what the person said yes to, or they accept it as it is. The core chooses size and
        rows again while it builds and nothing holds it to its proposal, so a difference goes back to the person before the
        organ is used. No time limit: Stop ends the wait and nothing is registered."""
        st = self.state
        size = intake.built_size(plan["size"])
        lines = []
        if used["size"] != size:
            lines.append(f"Size: you approved {size:,} parameters; the organ has {used['size']:,}.")
        if used["rows"] != plan["rows"]:
            read = f"its last training run read {used['rows']:,}" if used["rows"] else "no train.py run reported how many it read"
            lines.append(f"Training rows: you approved {plan['rows']:,}; {read}.")
        if not lines:
            return True
        event = st.emit("differs", "It passed the gate, but it is not what you approved. Use it?", "\n".join(lines))
        said: list = []
        self._wait_for("differs", {"name": name}, event, said=said)
        st.set_status("waiting for you", "the finished organ differs from the proposal")
        asked = time.time()
        try:
            return person.wait_for(lambda: said[0] if said else None, st.check_stop)
        finally:
            self._waited += time.time() - asked
            self._close_step("You said use it." if said and said[0] else
                             "You said no. Nothing is registered." if said else "Stopped. Nothing is registered.")

    def keep(self, step_id: str, yes: bool) -> None:
        """The person's word on a finished organ that differs from what they approved. The waiting build carries it out."""
        self._waiting_for("differs", step_id)["said"].append(bool(yes))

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
            self.state.direct = [{"name": n, "title": d["title"], "n": d["n"],
                                  "samples": self.samples.get(n, [])} for n, d in self.direct.items()]
            self.state.organs = [{"name": o.name, "title": self.title(o.name), "own": o.name in self.own, "card": o.card, "params": o.params,
                                  "seconds": round(o.seconds), "attempt": o.attempt, "answered": o.answered, "refused": o.refused,
                                  "samples": self.samples.get(o.name, []),
                                  "gate": {k: o.gate[k] for k in ("first_right", "first_n", "correct_right", "correct_n",
                                                                    "refused", "refuse_n")}}
                                 for o in self.store.organs.values()]

    def _ask_person(self, kind: str, n: int) -> list:
        """The core asked for more than the person typed: the page shows a box, and the job waits for the answer or Stop,
        however long that takes. Fewer rows than asked for are accepted."""
        st = self.state
        what = "answered examples (request => answer)" if kind == "examples" else "requests that must be refused"
        with st.lock:
            st.need = {"kind": kind, "n": n, "text": f"The core is asking you for {n} more {what}. Type them below, or say there are none."}
            self._provided.clear()
        st.emit("system", f"The core asks you for {n} more {kind}", st.need["text"])
        st.set_status("waiting for you", f"the core asked for {n} more {kind}")
        asked = time.time()
        try:
            got = person.wait_for(lambda: self._provided.pop(0) if self._provided else None, st.check_stop)
        finally:
            with st.lock:
                st.need = None
            waited = time.time() - asked
            self._waited += waited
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
    def _answer_directly(self, text: str, out: dict) -> bool:
        """A request no organ answered, of a task the core does itself. True when the core has replied to it."""
        if not self.direct:
            return False
        names = list(self.direct)
        prompts = [organs.DIRECT_ROUTE_PROMPT.format(description=d["description"], examples=intake.worked(d["examples"]),
                                                     request=text) for d in self.direct.values()]
        replies = self.core.generate_many(prompts, temperature=0.0, max_new_tokens=4)
        out["routes"] = out["routes"] + [{"organ": f"core: {n}", "said": r.strip(), "takes": organs.takes(r)}
                                         for n, r in zip(names, replies)]
        name = next((n for n, r in zip(names, replies) if organs.takes(r)), None)
        if name is None:
            return False
        d = self.direct[name]
        raw = intake.answer_directly(self.core, d["description"], d["examples"], [text])[0]
        if raw == gate.DEFAULT_REFUSAL:
            self.state.emit("refusal", "Refused", f"The core does the {d['title']} task itself and refused this request.",
                            routes=out["routes"], tried=out["tried"])
        else:
            self.state.emit("answer", raw, "", by_core=True, organ="", organ_title=d["title"], routes=out["routes"],
                            tried=out["tried"])
        return True

    def _answer(self, text: str) -> None:
        st = self.state
        st.emit("user", "You", text)
        if not self.store.organs and not self.direct:
            st.emit("system", "No organ yet", "Nothing has been built in this session. Pick a task to teach the core first.")
            return
        st.set_status("routing", "the core reads each organ's card and says YES or NO")
        out = self.store.serve(self.core, text) if self.store.organs else {"routes": [], "tried": [], "winner": None}
        if not out["winner"] and self._answer_directly(text, out):
            return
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
