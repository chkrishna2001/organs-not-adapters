"""Phase 5 demo backend: FastAPI + websocket over the unmodified orchestrator loop.

Design principle (ORGANISM-SPEC.md section 9, Phase 5): visible internals. Every
query runs the production `handle_query()` in a worker thread; the server only
OBSERVES it:
  - retrieval similarities + floor   (wraps this process's Registry.retrieve)
  - per-card YES/NO routing verdicts (wraps this process's FrozenCore._card_matches)
  - core verify() verdicts           (wraps this process's FrozenCore.verify)
  - every orchestrator log event     (a SessionLogger subclass that also broadcasts)
  - live training loss               (organism.organs.trainer.PROGRESS_HOOK)
The CLI's stdin prompts (organism.loop.elicitation) are replaced, in this process
only, by UI round-trips; the `organism chat` CLI is untouched.

Persistence beat: POST /api/restart exits this process with RESTART_EXIT_CODE and
ui/supervisor.py starts a fresh one, which reloads the core and the on-disk
registry. Each process start appends the core's load-time weight hash to
runs/demo/boot_log.json so the UI can show it identical across restarts.

    python ui/supervisor.py          # local; then open http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)  # card checkpoint paths are repo-relative
import sys  # noqa: E402

sys.path.insert(0, str(REPO))

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

from organism.core.frozen_core import Example  # noqa: E402
from organism.loop import elicitation  # noqa: E402
from organism.loop.orchestrator import DEFAULT_ROUTE_SIM_FLOOR, handle_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs import trainer  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402

DEMO_DIR = Path(os.environ.get("ORGANISM_DEMO_DIR", "runs/demo"))
CARDS_DIR = DEMO_DIR / "cards"
ORGANS_DIR = DEMO_DIR / "organs"
SESSIONS_DIR = DEMO_DIR / "sessions"
BOOT_LOG = DEMO_DIR / "boot_log.json"
TOKEN = os.environ.get("ORGANISM_UI_TOKEN") or None  # None -> no auth (local use)
# CORE-DECISION: organ sizing: every new organ starts at the fixed 2M config (inventory D2)
ORGAN_CONFIG = "organism/configs/organ_2m.yaml"
TRAIN_CONFIG = "organism/configs/training.yaml"
RESTART_EXIT_CODE = 3
STATIC = Path(__file__).parent / "static"


# ---------------------------------------------------------------- event bus
class Bus:
    """Thread-safe broadcast to every connected websocket; keeps this process's
    history so a page reload replays the session so far."""

    def __init__(self) -> None:
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.queues: set[asyncio.Queue] = set()
        self.history: list[dict] = []
        self.lock = threading.Lock()

    def emit(self, ev: dict, keep: bool = True) -> None:
        ev = {"ts": time.time(), **ev}
        if keep:
            with self.lock:
                self.history.append(ev)
                del self.history[:-3000]
        if self.loop is not None:
            for q in list(self.queues):
                self.loop.call_soon_threadsafe(q.put_nowait, ev)


bus = Bus()


class Activity:
    """What the loop is doing right now, for the per-second heartbeat. Derived only from
    events the server already observes (no change to the loop)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset(None)

    def reset(self, query) -> None:
        now = time.time()
        self.query, self.started, self.phase, self.phase_started = query, now, "routing", now
        self.core_calls = self.phase_calls = 0
        self.last_output = ""

    def set_phase(self, phase: str) -> None:
        with self.lock:
            if phase != self.phase:
                self.phase, self.phase_started, self.phase_calls = phase, time.time(), 0

    def core_call(self, output: str) -> None:
        with self.lock:
            self.core_calls += 1
            self.phase_calls += 1
            self.last_output = output

    def snapshot(self) -> dict:
        now = time.time()
        with self.lock:
            return {"type": "heartbeat", "phase": self.phase, "elapsed_s": round(now - self.started),
                    "phase_elapsed_s": round(now - self.phase_started), "core_calls": self.core_calls,
                    "phase_core_calls": self.phase_calls, "last_core_output": self.last_output[-240:]}


activity = Activity()
# Loop event -> the phase the loop is in AFTER that event.
_PHASE_AFTER = {"route": "answering", "gap_detected": "waiting for your examples",
                "seeds_collected": "amplifying: core is generating training pairs",
                "amplify_outcome": "training organ", "val_split": "training organ",
                "train_result": "registration gate", "gate_result": "registration gate",
                "diagnosis": "remediating: core-chosen fix (more data / new rule / bigger organ)",
                "reamplify_merge": "training organ", "registered": "writing capability card",
                "reanswering_after_acquisition": "re-running your original query"}


class Asker:
    """Blocking question/answer round-trip between the worker thread and the UI."""

    def __init__(self) -> None:
        self.pending: dict[str, dict] = {}
        self.lock = threading.Lock()

    def ask(self, kind: str, **payload: Any) -> Any:
        qid = uuid.uuid4().hex[:8]
        slot = {"event": threading.Event(), "value": None, "kind": kind, "payload": payload}
        with self.lock:
            self.pending[qid] = slot
        activity.set_phase("waiting for you")
        bus.emit({"type": "ask", "id": qid, "kind": kind, **payload})
        slot["event"].wait()
        with self.lock:
            self.pending.pop(qid, None)
        bus.emit({"type": "answered", "id": qid, "kind": kind, "value": slot["value"]})
        activity.set_phase({"seeds": "amplifying: core is generating training pairs",
                            "confirm": "preparing training", "skill_name": "training organ",
                            "rule_correction": "amplifying: core is generating training pairs"}.get(kind, "working"))
        return slot["value"]

    def reply(self, qid: str, value: Any) -> bool:
        with self.lock:
            slot = self.pending.get(qid)
        if slot is None:
            return False
        slot["value"] = value
        slot["event"].set()
        return True


asker = Asker()


# ------------------------------------------------- elicitation -> UI bridge
def _ui_collect_seed_examples(min_k: int = 3) -> list[Example]:
    while True:
        rows = asker.ask("seeds", min_k=min_k,
                         message="I don't know how to do this yet. Give me a few examples "
                                 f"(query -> answer) and I'll learn it. (At least {min_k}.)")
        examples = [Example(query=r["query"], answer=r["answer"]) for r in (rows or [])
                    if str(r.get("query", "")).strip() and str(r.get("answer", "")).strip()]
        if len(examples) >= min_k:
            return examples
        bus.emit({"type": "info", "text": f"Need at least {min_k} examples -- got {len(examples)}."})


def _ui_confirm_amplified_rule(result, n_show: int = 5) -> bool:
    sample = random.sample(result.examples, min(n_show, len(result.examples)))
    return bool(asker.ask(
        "confirm", rule=result.rule, samples=[{"query": e.query, "answer": e.answer} for e in sample],
        n_requested=result.n_requested, n_generated=result.n_generated, n_survived=result.n_survived,
        survival_rate=result.survival_rate, mode=getattr(result, "mode", None)))


def _ui_collect_rule_correction() -> str:
    return str(asker.ask("rule_correction", message="Please describe the correct rule in plain language:"))


def _ui_collect_skill_name() -> str:
    return str(asker.ask("skill_name", message="What should I call this new skill? (short name, e.g. 'date_format')"))


def _ui_notify_compositional_diagnosis(rule: str) -> None:
    bus.emit({"type": "info", "text": "The core thinks this might be two or more different rules combined "
                                      f"(best guess: {rule!r}). Automatic splitting isn't supported."})


elicitation.collect_seed_examples = _ui_collect_seed_examples
elicitation.confirm_amplified_rule = _ui_confirm_amplified_rule
elicitation.collect_rule_correction = _ui_collect_rule_correction
elicitation.collect_skill_name = _ui_collect_skill_name
elicitation.notify_compositional_diagnosis = _ui_notify_compositional_diagnosis


class BusLogger(SessionLogger):
    """Same JSONL session log as `organism chat`, also broadcast live."""

    def log(self, event: str, **fields: Any) -> None:
        super().log(event, **fields)
        if event in _PHASE_AFTER:
            activity.set_phase(_PHASE_AFTER[event])
        bus.emit({"type": "loop", "event": event, "fields": json.loads(json.dumps(fields, default=str))})
        if event == "registered":
            bus.emit({"type": "cards", "cards": cards_payload()})


def _on_train_progress(d: dict) -> None:
    activity.set_phase("training organ")
    bus.emit({"type": "train_progress", **d})


trainer.PROGRESS_HOOK = _on_train_progress


# ---------------------------------------------------------------- app state
class State:
    core = None
    registry: Optional[Registry] = None
    organ_cache: dict = {}
    logger: Optional[BusLogger] = None
    load_error: Optional[str] = None
    busy = False
    boot: dict = {}


S = State()


def cards_payload() -> list[dict]:
    if S.registry is None:
        return []
    out = []
    for c in S.registry.list():
        d = c.to_dict()
        d.pop("confidence_calibration", None)
        out.append(d)
    return out


def read_boot_log() -> list[dict]:
    try:
        return json.loads(BOOT_LOG.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []


def _load_core() -> None:
    try:
        from organism.core.frozen_core import FrozenCore

        t0 = time.time()
        bus.emit({"type": "status", "text": "loading frozen core..."})
        core = FrozenCore()
        registry = Registry(cards_dir=CARDS_DIR)

        orig_generate = core.generate

        def generate(prompt, temperature=0.0, max_new_tokens=256):
            out = orig_generate(prompt, temperature=temperature, max_new_tokens=max_new_tokens)
            activity.core_call(out)
            return out

        core.generate = generate
        orig_card_matches = core._card_matches
        orig_verify = core.verify
        orig_retrieve = registry.retrieve

        def card_matches(query: str, card: dict) -> bool:
            v = orig_card_matches(query, card)
            bus.emit({"type": "card_verdict", "card": card["name"], "verdict": "YES" if v else "NO"})
            return v

        def verify(query: str, organ_answer: str, card: dict) -> bool:
            v = orig_verify(query, organ_answer, card)
            bus.emit({"type": "verify", "card": card["name"], "answer": organ_answer, "verdict": "YES" if v else "NO"})
            return v

        def retrieve(query: str, top_k=None):
            ranked = orig_retrieve(query, top_k=top_k)
            bus.emit({"type": "retrieval", "floor": DEFAULT_ROUTE_SIM_FLOOR,
                      "ranked": [{"card": c.name, "similarity": round(float(s), 4)} for c, s in ranked]})
            return ranked

        core._card_matches = card_matches
        core.verify = verify
        registry.retrieve = retrieve

        boot = {"pid": os.getpid(), "started_at": time.time(), "core": core.model_name, "device": core.device,
                "weight_hash": core.weight_hash, "load_seconds": round(time.time() - t0, 1),
                "cards_at_boot": [c.name for c in registry.list()]}
        log = read_boot_log() + [boot]
        BOOT_LOG.write_text(json.dumps(log, indent=1), encoding="utf-8")

        S.core, S.registry, S.boot = core, registry, boot
        S.logger = BusLogger(f"demo_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}", sessions_dir=SESSIONS_DIR)
        S.logger.log("boot", **boot)
        bus.emit({"type": "ready", "boot": boot, "boot_log": log, "cards": cards_payload()})
    except Exception as exc:  # noqa: BLE001
        S.load_error = repr(exc)
        bus.emit({"type": "error", "text": f"core load failed: {exc!r}"})


def _heartbeat() -> None:
    while S.busy:
        bus.emit(activity.snapshot(), keep=False)
        time.sleep(1.0)


def _run_query(text: str) -> None:
    t0 = time.time()
    activity.reset(text)
    threading.Thread(target=_heartbeat, daemon=True).start()
    try:
        bus.emit({"type": "query", "text": text})
        result = handle_query(text, S.core, S.registry, S.organ_cache, organ_config_path=ORGAN_CONFIG,
                              train_config_path=TRAIN_CONFIG, checkpoints_root=ORGANS_DIR,
                              device=S.core.device, logger=S.logger)
        acq = result.acquisition
        bus.emit({"type": "answer", "query": text, "answer": result.answer, "organ": result.organ,
                  "acquired_new_skill": result.acquired_new_skill,
                  "reason": None if result.answer is not None else (acq.reason if acq else "routing failed"),
                  "seconds": round(time.time() - t0, 1)})
        S.logger.log("demo_answer", query=text, answer=result.answer, organ=result.organ,
                     acquired_new_skill=result.acquired_new_skill, seconds=round(time.time() - t0, 1))
    except Exception as exc:  # noqa: BLE001
        bus.emit({"type": "error", "text": f"{exc!r}"})
        if S.logger:
            S.logger.log("demo_error", query=text, error=repr(exc))
    finally:
        S.busy = False
        bus.emit({"type": "idle"})


# ---------------------------------------------------------------- web app
app = FastAPI(title="ORGANISM demo")


def _authorized(token: Optional[str]) -> bool:
    return TOKEN is None or token == TOKEN


@app.on_event("startup")
async def _startup() -> None:
    for d in (CARDS_DIR, ORGANS_DIR, SESSIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    bus.loop = asyncio.get_running_loop()
    threading.Thread(target=_load_core, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
async def index(t: Optional[str] = None):
    if not _authorized(t):
        return HTMLResponse("forbidden: missing or wrong ?t= token", status_code=403)
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    return {"ok": True, "pid": os.getpid(), "ready": S.core is not None}


@app.get("/api/state")
async def state(t: Optional[str] = None):
    if not _authorized(t):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    return {"ready": S.core is not None, "load_error": S.load_error, "busy": S.busy, "boot": S.boot,
            "boot_log": read_boot_log(), "cards": cards_payload()}


def _exit_soon(code: int) -> None:
    def _go():
        time.sleep(0.5)
        os._exit(code)

    threading.Thread(target=_go, daemon=True).start()


@app.post("/api/restart")
async def restart(t: Optional[str] = None):
    if not _authorized(t):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    if S.logger:
        S.logger.log("demo_restart_requested", pid=os.getpid())
    bus.emit({"type": "status", "text": "process exiting for restart..."})
    _exit_soon(RESTART_EXIT_CODE)
    return {"restarting": True, "old_pid": os.getpid()}


@app.post("/api/shutdown")
async def shutdown(t: Optional[str] = None):
    if not _authorized(t):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    if S.logger:
        S.logger.log("demo_shutdown_requested", pid=os.getpid())
    _exit_soon(0)
    return {"shutting_down": True}


@app.post("/api/verify_weights")
async def verify_weights(t: Optional[str] = None):
    if not _authorized(t):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    if S.core is None:
        return JSONResponse({"error": "core not loaded"}, status_code=409)
    current = await asyncio.to_thread(S.core._compute_state_dict_hash)
    res = {"load_time_hash": S.core.weight_hash, "current_hash": current,
           "identical": current == S.core.weight_hash,
           "all_boots_identical": len({b["weight_hash"] for b in read_boot_log()} | {current}) == 1}
    S.logger.log("weights_verified", **res)
    bus.emit({"type": "weights", **res})
    return res


@app.websocket("/ws")
async def ws(websocket: WebSocket, t: Optional[str] = None):
    if not _authorized(t):
        await websocket.close(code=4403)
        return
    await websocket.accept()
    q: asyncio.Queue = asyncio.Queue()
    with bus.lock:
        replay = list(bus.history)
    bus.queues.add(q)

    async def pump():
        for ev in replay:
            await websocket.send_json({**ev, "replay": True})
        await websocket.send_json({"type": "snapshot", "busy": S.busy, "ready": S.core is not None})
        while True:
            await websocket.send_json(await q.get())

    sender = asyncio.create_task(pump())
    try:
        while True:
            msg = await websocket.receive_json()
            if msg.get("type") == "query":
                text = str(msg.get("text", "")).strip()
                if not text:
                    continue
                if S.core is None:
                    await websocket.send_json({"type": "error", "text": "core still loading"})
                elif S.busy:
                    await websocket.send_json({"type": "error", "text": "busy with the previous query"})
                else:
                    S.busy = True
                    threading.Thread(target=_run_query, args=(text,), daemon=True).start()
            elif msg.get("type") == "reply":
                if not asker.reply(str(msg.get("id")), msg.get("value")):
                    await websocket.send_json({"type": "error", "text": "that question is no longer open"})
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        bus.queues.discard(q)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("ORGANISM_UI_HOST", "127.0.0.1"),
                port=int(os.environ.get("ORGANISM_UI_PORT", "8000")), log_level="warning")
