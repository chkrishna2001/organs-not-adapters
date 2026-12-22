"""Everything the page shows, held on the server so a reload loses nothing, and the blocking ask to the person.

The pipeline runs in one worker thread and only writes here; the web thread only reads and delivers replies. Nothing in
this module chooses anything for the core: it carries messages and counts seconds.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Optional


class UserStop(BaseException):
    """The person pressed Stop. A BaseException so that the pipeline's `except Exception` blocks do not swallow it and
    carry on with a task the person ended."""


class ChatState:
    def __init__(self, echo: bool = True):
        self.lock = threading.RLock()
        self.echo = echo                    # print every event and status to the notebook / terminal
        self.epoch = uuid.uuid4().hex[:8]   # changes on reset, so an open page starts over
        self.events: list[dict] = []
        self.seq = 0
        self.ask: Optional[dict] = None
        self._reply: Any = None
        self._answered = threading.Event()
        self.stop_requested = False
        self.waited = 0.0                   # seconds spent waiting for the person, in all
        self.waiting_since: Optional[float] = None
        self.status = {"phase": "starting", "detail": "", "since": time.time()}
        self.train: list[dict] = []
        self.train_run = 0
        self._train_t0 = 0.0
        self.core_calls = 0
        self._last_echo = ("", 0.0)

    # ------------------------------------------------------------ messages
    def emit(self, role: str, title: str, text: str = "", **extra: Any) -> None:
        with self.lock:
            self.seq += 1
            self.events.append({"seq": self.seq, "t": time.time(), "role": role, "title": title, "text": text, **extra})
        if self.echo:
            print(f"[{time.strftime('%H:%M:%S')}] {role}: {title}" + (f" | {text[:300]}" if text else ""), flush=True)

    def set_status(self, phase: str, detail: str = "") -> None:
        with self.lock:
            if phase != self.status["phase"]:
                self.status = {"phase": phase, "detail": detail, "since": time.time()}
            else:
                self.status["detail"] = detail
        now = time.time()
        if self.echo and (phase != self._last_echo[0] or now - self._last_echo[1] >= 30):
            self._last_echo = (phase, now)
            print(f"[{time.strftime('%H:%M:%S')}] status: {phase} {detail}", flush=True)

    def train_point(self, d: dict) -> None:
        now = time.time()
        with self.lock:
            if not self.train or d["step"] <= self.train[-1]["step"] or self.train[-1]["total"] != d["total_steps"]:
                self.train_run += 1
                self.train, self._train_t0 = [], now
            eta = None
            if len(self.train) >= 1:
                first = self.train[0]
                rate = (d["step"] - first["step"]) / max(now - first["t"], 1e-6)
                eta = (d["total_steps"] - d["step"]) / rate if rate > 0 else None
            self.train.append({"step": d["step"], "total": d["total_steps"], "epoch": d["epoch"], "t": now,
                               "train_loss": d.get("train_loss"), "val_loss": d["val_loss"],
                               "best": d["best_val_loss"], "eta": eta})
            if len(self.train) > 400:       # keep the shape, not every point
                self.train = self.train[:1] + self.train[1:-1:2] + self.train[-1:]

    # ------------------------------------------------------------ asking the person
    def ask_user(self, kind: str, **payload: Any) -> Any:
        """Shows a card and blocks the worker until the page replies. Time spent here is added to `waited`."""
        self.check_stop()
        ask = {"id": uuid.uuid4().hex[:8], "kind": kind, **payload}
        with self.lock:
            self.ask, self._reply = ask, None
            self._answered.clear()
            self.waiting_since = time.time()
        self.set_status("waiting for you")
        if self.echo:
            print(f"[{time.strftime('%H:%M:%S')}] waiting for the person: {kind}", flush=True)
        try:
            while not self._answered.wait(0.5):
                self.check_stop()
            return self._reply
        finally:
            with self.lock:
                self.waited += time.time() - self.waiting_since
                self.waiting_since, self.ask = None, None
            self.set_status("working")

    def reply(self, ask_id: str, value: Any) -> bool:
        with self.lock:
            if self.ask is None or self.ask["id"] != ask_id or self._answered.is_set():
                return False
            self._reply = value
            self._answered.set()
            return True

    def now(self) -> float:
        """The pipeline's clock: it stands still while the person is being waited for, so a task's time budget measures
        the machine and not how fast someone types."""
        with self.lock:
            waiting = time.time() - self.waiting_since if self.waiting_since else 0.0
            return time.time() - self.waited - waiting

    def check_stop(self) -> None:
        if self.stop_requested:
            raise UserStop()

    def reset(self) -> None:
        """Forgets the conversation. A new epoch makes an open page start over. Called by the worker, between jobs."""
        with self.lock:
            self.epoch = uuid.uuid4().hex[:8]
            self.events, self.seq = [], 0
            self.ask, self._reply = None, None
            self.stop_requested = False
            self.waited, self.waiting_since = 0.0, None
            self.train, self.train_run = [], 0
            self.core_calls = 0

    # ------------------------------------------------------------ what the page reads
    def view(self, since: int, epoch: str) -> dict:
        with self.lock:
            if epoch != self.epoch:
                since = 0
            last = self.train[-1] if self.train else None
            return {"epoch": self.epoch, "events": [e for e in self.events if e["seq"] > since], "ask": self.ask,
                    "status": {**self.status, "elapsed": time.time() - self.status["since"]},
                    "train": {"run": self.train_run, "last": last,
                              "points": [[p["step"], p["val_loss"], p["train_loss"]] for p in self.train]},
                    "core_calls": self.core_calls, "stopping": self.stop_requested}
