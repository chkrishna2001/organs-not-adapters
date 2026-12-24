"""What the page shows, held on the server so a reload or a second device loses nothing. One worker thread writes here;
web threads only read. Nothing in this module chooses anything for the core."""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Any

TAIL_LINES = 40            # lines of a running script's output kept for the live view
MAX_TRAIN_POINTS = 400


class Stopped(BaseException):
    """The person pressed Stop. A BaseException so that `except Exception` blocks in the loop do not swallow it."""


class DemoState:
    def __init__(self, echo: bool = True):
        self.lock = threading.RLock()
        self.echo = echo                     # also print to the notebook cell / terminal
        self.epoch = uuid.uuid4().hex[:8]
        self.ver = 0
        self.events: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.status = {"phase": "starting", "detail": "", "since": time.time()}
        self.tail: deque = deque(maxlen=TAIL_LINES)
        self.train: list[dict] = []
        self.train_run = 0
        self.busy = ""                       # what the worker is doing, "" when idle
        self.began = 0.0                     # when that job started
        self.stop_requested = False
        self.organs: list[dict] = []         # what the side panel lists
        self.need: dict = None               # what the core is asking the person for right now (a task of their own), or None
        self.plan: dict = None               # the proposed build waiting for the user's yes or no, or None
        self.step: dict = None               # what the flow is waiting for before a build (missing piece, marks, examples)
        self.direct: list[dict] = []         # tasks the core does itself, for the side panel
        self._last_echo = ("", 0.0)

    # ------------------------------------------------------------ the chat
    def emit(self, kind: str, title: str, text: str = "", **extra: Any) -> str:
        """Adds a chat item and returns its id (use `update` to change it later, e.g. when a script finishes)."""
        event_id = uuid.uuid4().hex[:8]
        with self.lock:
            self.ver += 1
            item = {"id": event_id, "ver": self.ver, "t": time.time(), "kind": kind, "title": title, "text": text, **extra}
            self.events.append(item)
            self.by_id[event_id] = item
        if self.echo:
            print(f"[{time.strftime('%H:%M:%S')}] {kind}: {title}" + (f" | {text[:300]}" if text else ""), flush=True)
        return event_id

    def update(self, event_id: str, **fields: Any) -> None:
        with self.lock:
            item = self.by_id[event_id]
            self.ver += 1
            item.update(fields, ver=self.ver)
        if self.echo and "title" in fields:
            print(f"[{time.strftime('%H:%M:%S')}] {item['kind']}: {fields['title']}", flush=True)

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

    def output_line(self, line: str) -> None:
        with self.lock:
            self.tail.append(line)

    def train_point(self, epoch: int, total: int, train_loss: float, val_loss: float, best: float) -> None:
        with self.lock:
            if not self.train or epoch <= self.train[-1]["epoch"] or self.train[-1]["total"] != total:
                self.train_run += 1
                self.train = []
            self.train.append({"epoch": epoch, "total": total, "train_loss": train_loss, "val_loss": val_loss, "best": best,
                               "t": time.time()})
            if len(self.train) > MAX_TRAIN_POINTS:
                self.train = self.train[:1] + self.train[1:-1:2] + self.train[-1:]

    # ------------------------------------------------------------ control
    def check_stop(self) -> None:
        if self.stop_requested:
            raise Stopped()

    def begin(self, what: str) -> bool:
        """Claims the worker for one job; False when it is already busy."""
        with self.lock:
            if self.busy:
                return False
            self.busy, self.stop_requested = what, False
            self.began = time.time()
            return True

    def end(self) -> None:
        with self.lock:
            self.busy, self.stop_requested = "", False
            self.tail.clear()

    # ------------------------------------------------------------ what the page reads
    def view(self, since: int, epoch: str) -> dict:
        with self.lock:
            if epoch != self.epoch:
                since = 0
            return {"epoch": self.epoch, "ver": self.ver, "events": [e for e in self.events if e["ver"] > since],
                    "status": {**self.status, "elapsed": time.time() - self.status["since"]}, "busy": self.busy, "job_seconds": time.time() - self.began if self.busy else 0,
                    "tail": list(self.tail), "organs": self.organs, "stopping": self.stop_requested, "need": self.need,
                    "plan": self.plan, "direct": self.direct, "step": self.step,
                    "train": {"run": self.train_run, "points": self.train}}
