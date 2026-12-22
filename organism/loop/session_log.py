"""Structured JSONL session logging (ORGANISM-SPEC.md section 7): every
orchestrator event gets appended as one JSON object per line, so the eval
harness can replay a session programmatically.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

DEFAULT_SESSIONS_DIR = Path("runs/sessions")


class SessionLogger:
    def __init__(self, session_id: str, sessions_dir: Path | str = DEFAULT_SESSIONS_DIR):
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.sessions_dir / f"{session_id}.jsonl"

    def log(self, event: str, **fields: Any) -> None:
        record = {"timestamp": time.time(), "event": event, **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def maybe_log(logger: Optional[SessionLogger], event: str, **fields: Any) -> None:
    if logger is not None:
        logger.log(event, **fields)
