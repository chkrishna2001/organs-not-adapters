"""The pipeline behind the chat: the Ep116 run (scripts/lifecycle_ep116_run.py `StagedRun`) with a real person as its user.

What this adds to that run, and nothing else: the task's data comes from the person (no task generator, no simulated
answers); the two places that asked a generator for answers ask the person; progress is shown; the person can stop. Every
decision of the run stays the core's, and prompts and the guide are untouched.

Values fixed here (a demo, not a measured run): the session's length (task and training time), the gate and certification
split of the person's held-out files (ui/chat/user.py), one task at a time.
"""
from __future__ import annotations

import json
import queue
import re
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from organism.core import frozen_core as frozen_core_module  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import core_decided as cdc  # noqa: E402
from organism.loop import label_review as lr  # noqa: E402
from organism.organs import trainer as trainer_module  # noqa: E402
import lifecycle_ep85_7b_run as base  # noqa: E402
import lifecycle_ep99_journey_run as ep99  # noqa: E402
import lifecycle_ep106_run as k106  # noqa: E402
import lifecycle_ep115_run as k115  # noqa: E402
import lifecycle_ep116_run as k116  # noqa: E402
from ui.chat.state import ChatState, UserStop  # noqa: E402
from ui.chat.user import BadInput, Held, WebUser, parse_lines, parse_pairs, MAX_REQUEST_BYTES  # noqa: E402

SESSION_S = 12 * 3600       # a Kaggle notebook session ends after this: the one real time limit, shown to the core
SESSION_SPARE_S = 30 * 60   # set-up before this module was loaded, and saving at the end
STARTED = time.time()


def session_left() -> int:
    return max(600, int(STARTED + SESSION_S - SESSION_SPARE_S - time.time()))
CHUNK = 96                  # replies asked of the core at once, so that a long labelling pass shows counts
RUN_ID = 900


def train_cap() -> int:
    """One full training may take what the session still has (the scripted stand-in replaces this)."""
    return session_left()


def configure() -> None:
    k116.TASK_TIME_S = session_left()         # per task and per full training: whatever the session still has
    k116.configure()


class WebProgress:
    """The pipeline's progress object (as lifecycle_ep85_7b_run.Progress), shown on the page."""

    def __init__(self, state: ChatState):
        self.chat = state
        self.deadline = None
        self.cell_t0 = 0.0
        self._waited = 0.0

    def _shift(self) -> None:
        """Waiting for the person does not use up the task's time."""
        with self.chat.lock:
            extra = self.chat.waited - self._waited
            self._waited = self.chat.waited
        if extra and self.deadline is not None:
            self.deadline = min(self.deadline + extra, STARTED + SESSION_S - SESSION_SPARE_S)
            self.cell_t0 += extra

    def start_cell(self, name: str, index: int, n: int) -> None:
        self._waited = self.chat.waited
        self.cell_t0 = time.time()
        self.deadline = self.cell_t0 + base.CELL_CAP_S

    def end_cell(self, summary: dict) -> None:
        self.deadline = None

    def check_deadline(self) -> None:
        self.chat.check_stop()
        self._shift()
        if self.deadline is not None and time.time() > self.deadline:
            raise base.CellTimeout("the task's time is used up")

    def update(self, phase: str, force: bool = False, **detail) -> None:
        if not phase.startswith("event:"):
            text = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in detail.items() if v is not None)
            self.chat.set_status(phase, text[:200])
        self.check_deadline()


def _short(v, n=1200) -> str:
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s if len(s) <= n else s[:n] + " …"


def _share(x) -> str:
    return "?" if x is None else f"{round(100 * x)}%"


def describe(event: str, f: dict):
    """(role, title, text, detail) for a pipeline event, or None for one the page does not show."""
    if event == "case_stage":
        names = {"cases": "Core drafted the case list", "case_ask": "Core chose its next ask",
                 "sort_inputs": "Core sorted your inputs into cases", "place_examples": "Core placed your examples in cases"}
        text = (f.get("raw_output") or "").strip()
        return "core", names.get(f.get("kind"), f"Core: {f.get('kind')}"), _short(text, 600), f.get("reasoning")
    if event == "core_decision":
        kind = str(f.get("kind", "decision")).replace("_", " ")
        choice = f.get("choice")
        if isinstance(choice, (list, tuple)):     # the pipeline's (action, argument) pairs, without the brackets
            choice = " · ".join(str(x) for x in choice if x is not None)
        text = _short(f.get("raw_output") or "", 300) if choice is None else _short(choice, 600)
        return "core", f"Core decided: {kind}", text, f.get("reasoning")
    if event == "train_result":
        return ("system", "Training finished",
                f"{f.get('organ_params', 0):,} parameters, {f.get('steps')} steps, {f.get('epochs')} epochs, "
                f"{round(f.get('wall_clock_seconds') or 0)} s, pool of {f.get('pool_size')} examples; "
                f"stopped because: {f.get('stop_reason')}", None)
    if event == "gate_result":
        ok = f.get("passed")
        return ("system", "Registration gate: " + ("passed" if ok else "not passed"),
                f"your worked examples {_share(f.get('seed_accuracy'))} (needs 90%), held back from training "
                f"{_share(f.get('val_accuracy'))} (needs 80%), your held-out answers {_share(f.get('user_val_accuracy'))} "
                "(needs 80%)", None)
    if event == "recipe_trial":
        return ("system", f"Trial organ {f.get('number')}",
                f"{f.get('right')} of {f.get('n_scored')} right after a short training; recipe {_short(f.get('recipe'), 300)}",
                None)
    if event == "inputs_written":
        return ("system", "Core wrote inputs",
                f"case {f.get('case')}: asked for {f.get('asked')}, {f.get('kept_so_far')} kept so far in this ask", None)
    if event == "declined":
        return "core", "The core refused the task", str(f.get("reason")), None
    if event == "no_decision":
        return ("error", "The core's reply could not be read",
                f"at: {f.get('kind')}. It wrote: {_short(f.get('raw_output') or '', 300)}", None)
    if event == "card_not_published":
        return "system", "No capability card was published", "", None
    if event == "check_adopted":
        return ("core", "Core adopted an answer check",
                f"{f.get('kind_adopted')}, confidence floor {f.get('floor')}", None)
    if event == "check_adopted_none":
        return "core", "Core adopted no setting", "Nothing is served for this task.", None
    return None


class WebLogger(base.SessionLogger):
    def __init__(self, name: str, sessions_dir: Path, state: ChatState):
        super().__init__(name, sessions_dir=sessions_dir)
        self.chat = state

    def log(self, event: str, **fields) -> None:
        super().log(event, **{k: v for k, v in fields.items()})
        got = describe(event, fields)
        if got:
            role, title, text, detail = got
            self.chat.emit(role, title, text, detail=_short(detail, 4000) if detail else None)


def install_hooks(core, state: ChatState, progress: WebProgress) -> None:
    """Counts and shows every core call, chunks long batches so they report counts, and reads training progress."""
    def amp(d: dict) -> None:
        progress.update("core is writing and labelling examples", **d)

    def train(d: dict) -> None:
        progress.check_deadline()
        state.train_point(d)
        state.set_status("training organ", f"step {d['step']} of at most {d['total_steps']}, validation loss {d['val_loss']:.3f}")

    frozen_core_module.AMPLIFY_PROGRESS_HOOK = amp
    trainer_module.PROGRESS_HOOK = train
    many, one = core.generate_many, core.generate
    core.call_count = 0

    def generate_many(prompts_, temperature=0.0, max_new_tokens=256):
        out: list = []
        for i in range(0, len(prompts_), CHUNK):
            progress.check_deadline()
            state.set_status("core is thinking", f"reply {i + 1} to {min(i + CHUNK, len(prompts_))} of {len(prompts_)}"
                             if len(prompts_) > 1 else f"call {core.call_count + 1}")
            chunk = prompts_[i:i + CHUNK]
            core.call_count += len(chunk)
            state.core_calls = core.call_count
            out += many(chunk, temperature=temperature, max_new_tokens=max_new_tokens)
        return out

    core.generate_many = generate_many
    # vLLM's generate goes through self.generate_many (already counted above); other backends are counted here
    if not getattr(core, "generate_goes_through_many", False):
        def generate(prompt, temperature=0.0, max_new_tokens=256):
            progress.check_deadline()
            core.call_count += 1
            state.core_calls = core.call_count
            state.set_status("core is thinking", f"call {core.call_count}")
            return one(prompt, temperature=temperature, max_new_tokens=max_new_tokens)

        core.generate = generate


class DemoRun(k116.StagedRun):
    web_user: WebUser = None

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        run, tool_cls = self, self.check_tool_cls

        class UserTool(tool_cls):
            def bind_data(self, val_pairs, ask_user_fn, spare_inputs, *a, **k):
                def ask(queries: list) -> list:
                    return run.web_user.answers(queries, why="The core wants more requests to test the answer check with.")

                super().bind_data(val_pairs, ask if ask_user_fn else None, spare_inputs, *a, **k)

        self.check_tool_cls = UserTool
        self.user_factory = lambda skill, d, r: r.web_user
        self.reviews: dict = {}

    def stage_record(self, skill: str) -> dict:
        rec = super().stage_record(skill)
        rec["user"], rec["simulated"] = "a person", False
        return rec

    def acquire_extras(self, skill: str, d: dict, stage: dict, supply) -> dict:
        extras = super().acquire_extras(skill, d, stage, supply)
        review = extras["review"]
        review.ask_user_fn = lambda qs: self.web_user.answers(qs, why="The core asks you to check what it would answer.")
        self.reviews[skill] = review
        return extras


class Session:
    """One registry of organs and one worker: tasks and questions are handled one at a time."""

    def __init__(self, state: ChatState, out: Path, device: str, core=None, run_kwargs: dict | None = None,
                 check_weights=None, mode: str = "real"):
        self.state, self.out, self.device, self.core = state, Path(out), device, core
        self.run_kwargs, self.check_weights, self.mode = dict(run_kwargs or {}), check_weights, mode
        self.jobs: queue.Queue = queue.Queue()
        self.busy = False
        self.reset_wanted = False
        self.progress = WebProgress(state)
        self.current: str | None = None
        self.results: dict = {}
        self._side: dict = {}
        self.run: DemoRun | None = None

    def ready(self, core) -> None:
        configure()
        self.core = core
        install_hooks(core, self.state, self.progress)
        self._new_run()

    def _new_run(self) -> None:
        out = self.out / self.state.epoch
        (out / "sessions").mkdir(parents=True, exist_ok=True)
        self.j: dict = {}
        self.run = DemoRun(RUN_ID, self.core, {}, [], out, self.progress,
                           lambda name: WebLogger(name, out / "sessions", self.state), self.device, self.j,
                           save=lambda: (out / "results.json").write_text(json.dumps(self.j, default=str)),
                           now=self.state.now, **self.run_kwargs)
        self.results, self.current, self._side = {}, None, {}

    # ------------------------------------------------------------ requests from the page (web thread)
    def submit_task(self, spec: dict) -> None:
        """Validates the person's task and queues it. Raises BadInput with the reason."""
        if self.run is None:
            raise BadInput("The core is still loading. Wait for the status line to say it is ready.")
        if self.busy:
            raise BadInput("A task is being built. Wait for it to finish, or press Stop.")
        name = re.sub(r"[^a-z0-9_]+", "_", str(spec.get("name", "")).strip().lower()).strip("_")[:40]
        if not name:
            raise BadInput("Give the task a short name, for example date_format.")
        if name in self.results:
            raise BadInput(f"A task named {name} was already tried in this session. Use another name, or Reset.")
        examples = [(str(q).strip(), str(a).strip()) for q, a in spec.get("examples", []) if str(q).strip() and str(a).strip()]
        examples = list(dict(examples + parse_pairs(spec.get("examples_text", ""))).items())      # as many as the person gives
        if not examples:
            raise BadInput("Give at least one example: a request and the exact answer you want.")
        held = Held(parse_pairs(spec.get("heldout_text", "")), parse_lines(spec.get("refusals_text", "")), tag=name)
        leaked = [q for q, _a in examples if q in held.queries]
        if leaked:
            raise BadInput(f"The example {leaked[0]!r} is also in your held-out files. Held-out rows must be different.")
        if any(len((q + a).encode()) > MAX_REQUEST_BYTES + 60 for q, a in examples + held.user_val + held.serve + held.cert):
            raise BadInput(f"A request plus its answer is too long for a small model (about {MAX_REQUEST_BYTES} bytes).")
        inputs = parse_lines(spec.get("inputs_text", ""))
        known = dict(spec.get("known_answers") or {})
        self.busy = True
        self.jobs.put(("task", {"name": name, "description": str(spec.get("description", "")).strip(), "examples": examples,
                                "inputs": inputs, "held": held, "known": known}))

    def submit_query(self, text: str) -> None:
        if self.run is None:
            raise BadInput("The core is still loading.")
        if self.busy:
            raise BadInput("The core is busy building. Questions can be asked when it is done.")
        self.busy = True
        self.jobs.put(("query", text.strip()))

    def stop(self) -> None:
        if self.busy:
            self.state.stop_requested = True
            self.state.set_status("stopping", "the current step is finishing")

    def reset(self) -> None:
        self.reset_wanted = True
        if self.busy:
            self.stop()
        else:
            self.jobs.put(("noop", None))

    # ------------------------------------------------------------ the worker (main thread: vLLM needs it)
    def work(self) -> None:
        while True:
            self.step(self.jobs.get())

    def step(self, job: tuple) -> None:
        kind, arg = job
        try:
            if kind == "task":
                left = session_left()                # this task's time: what the session still has
                ep99.SKILL_BUDGET_S = ep99.LEARN_CAP_S = ep99.CERTIFY_CAP_S = left
                k106.cl.MAX_TRAIN_WALL_CLOCK_S = train_cap()
                self._learn(arg)
            elif kind == "query":
                self._answer(arg)
        except UserStop:
            self.state.emit("system", "Stopped", "You stopped it. No organ was kept for this task.")
            if self.current and self.run is not None:
                self.run.registry.remove(self.current)
                self.results[self.current] = {"certified": False, "reason": "stopped by you"}
        except Exception as exc:  # noqa: BLE001 -- shown plainly; the server stays up
            self.state.emit("error", "Something failed", repr(exc), detail=traceback.format_exc()[-3000:])
        finally:
            self.progress.deadline = None
            self.current = None
            self.state.stop_requested = False
            if self.core is not None:
                self.core.amplify_input_supply = None
            if self.reset_wanted:
                self.reset_wanted = False
                self.state.reset()
                if self.run is not None:
                    self._new_run()
                self.state.emit("system", "Reset", "All organs and messages of this session were cleared.")
            self.busy = False
            self.state.set_status("ready" if self.run is not None else "loading")

    def _learn(self, t: dict) -> None:
        name, held, run = t["name"], t["held"], self.run
        self.current = name
        user = WebUser(self.state, t["examples"], t["inputs"], held, known_answers=t["known"])
        run.web_user = user
        run.order.append(name)
        run.task_text = t["description"] or k116.NO_DESCRIPTION
        run.data[name] = {
            "seeds": [], "inputs": [], "truth": {},        # filled by the case stage from what the person gives
            "user_val": [Example(q, a) for q, a in held.user_val], "gate_eval": [], "audit": [], "audit_refuse": [],
            "serve": [Example(q, a) for q, a in held.serve], "cert": [Example(q, a) for q, a in held.cert],
            "serve_refuse": [("held", q) for q in held.serve_refuse], "cert_refuse": [("held", q) for q in held.cert_refuse],
        }
        self.state.emit("system", f"Task “{name}” started",
                        "Held-out examples (the core never sees them): " +
                        ", ".join(f"{v} {k}" for k, v in held.counts().items()) +
                        (f". {user.dropped_held} line(s) of your inputs file were also held out and were removed."
                         if user.dropped_held else "."))
        apply_stage = run.apply_stage

        def apply_without_held(skill, d, res):
            apply_stage(skill, d, res)
            d["inputs"] = [q for q in d["inputs"] if q not in held.queries]   # inputs the core wrote could coincide

        run.apply_stage = apply_without_held
        try:
            run.learn(name, 1, 3)
        finally:
            run.apply_stage = apply_stage
        stage = run.j["stages"][name]
        acq = stage.get("acq") or {}
        if acq.get("status") != "done":
            self.state.emit("error", "Building stopped early",
                            str(acq.get("reason") or acq.get("error") or acq.get("status")), detail=acq.get("traceback"))
        self.state.set_status("certifying on your held-out examples")
        run.certify(name, 2, 3)
        cert = stage["certification"]
        rounds = stage.get("rounds") or []
        result = {"certified": bool(cert["certified"]), "reason": cert.get("reason") or acq.get("reason"),
                  "score": cert.get("new"), "trainings": len(rounds),
                  "gate_user_accuracy": rounds[-1]["user_val_accuracy"] if rounds else None,
                  "why_not_built": acq.get("reason")}
        self.results[name] = result
        score = cert.get("new")
        counts = (f"certification: {score[0]} of {score[1]} answered correctly (needs 80%), {score[2]} of {score[3]} "
                  "refused (needs 90%)" if score else "certification was not reached")
        if result["certified"]:
            card = run.registry.get(name).to_dict()
            self.state.emit("organ", f"Organ “{name}” is registered", f"{counts}. Ask it something below.",
                            card={k: card.get(k) for k in ("name", "description", "example_queries", "io_format")})
        else:
            why = acq.get("reason") or cert.get("reason") or "no organ was built"
            self.state.emit("organ", f"No organ for “{name}”",
                            f"{why}. {counts}. Nothing was registered, so requests of this task will be refused.")
        if self.check_weights is not None:
            self.state.set_status("checking that the core's weights did not change")
            self.check_weights()
            self.state.emit("system", "Core weights unchanged", "")

    def _answer(self, text: str) -> None:
        run = self.run
        self.state.emit("user", "You asked", text)
        if not run.kept:
            self.state.emit("organ", "Refused", "No organ is registered yet, so nothing can answer this.")
            return
        self.state.set_status("routing your request")
        rec = run.ask(text, run.registry, {})
        conf = "" if rec["confidence"] is None else f", organ confidence {rec['confidence']:.2f}"
        if rec["answered"]:
            self.state.emit("organ", f"Answer from “{rec['routed_organ']}”", rec["answer"], code=True,
                            detail=f"routed by the core to {rec['routed_organ']}{conf}; it passed the card's check")
        elif rec["routed_organ"] is None:
            self.state.emit("organ", "Refused", "The core matched this request to none of the registered organs.")
        else:
            self.state.emit("organ", "Refused",
                            f"The core routed it to “{rec['routed_organ']}”, but the answer did not pass that organ's "
                            f"confidence floor or check, so it is not given.",
                            detail=f"blocked answer: {rec['answer']!r}{conf}")

    # ------------------------------------------------------------ the side panel (read by the web thread)
    def side(self) -> dict:
        try:
            self._side = self._read_side()
        except Exception:  # noqa: BLE001 -- read while the worker writes: keep the last good picture
            pass
        return self._side

    def _read_side(self) -> dict:
        run, name = self.run, self.current
        out: dict = {"ready": run is not None, "busy": self.busy, "mode": self.mode, "task": name, "cases": [],
                     "counts": {}, "left": {}, "organs": []}
        if run is None:
            return out
        for skill, r in list(self.results.items()):
            card = run.registry.get(skill)
            out["organs"].append({"name": skill, **r, "description": card.description if card else None})
        name = name or (run.order[-1] if run.order else None)
        stage = run.stages.get(name, (None,))[0]
        if stage is None:
            return out
        c, res = stage.cases, stage.result
        out["task"] = name
        out["cases"] = [{"n": x.number, "category": x.category, "text": x.text, "state": x.state,
                         "examples": len(x.examples)} for x in c.cells]
        rec = run.j["stages"].get(name) or {}
        labelled = sum(len(call.get("labeled", [])) for call in self.core.amplify_input_supply.calls) \
            if getattr(self.core, "amplify_input_supply", None) else None
        out["counts"] = {"examples from you": len(c.examples()), "real inputs from you": len(c.real_inputs),
                         "inputs written by the core": len(res.written), "answers kept back": len(res.holdout),
                         "refusals from you": len(res.refusal_inputs) + len(c.refusal_examples()),
                         "inputs labelled": labelled,
                         "unused lines in your file": run.web_user.file_left() if run.web_user else None}
        out["left"] = {"asks before labelling": max(0, stage.max_asks - stage.asks) if not stage.returning else None,
                       "asks for coming back": stage.later_left}
        review = run.reviews.get(name)
        if review is not None:
            out["left"]["full trainings"] = max(0, cdc.MAX_ROUNDS - len(rec.get("rounds") or []))
        if self.progress.deadline is not None and self.current:
            waiting = time.time() - self.state.waiting_since if self.state.waiting_since else 0
            unshifted = self.state.waited - self.progress._waited
            out["left"]["machine minutes"] = max(0, int((self.progress.deadline + unshifted + waiting - time.time()) // 60))
        return out


__all__ = ["Session", "DemoRun", "WebProgress", "configure", "describe", "install_hooks", "BadInput"]
