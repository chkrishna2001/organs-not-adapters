"""Episode 107 analysis (pre-registered in ep107_guide_prereg_DRAFT.md): Ep106's rules on run 270 and Ep107's tasks,
and what the core read of the training guide.

    python scripts/lifecycle_ep107_analyze.py <results.json> <sessions dir> > analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep106_analyze as an106  # noqa: E402
from organism.eval import ep107_tasks as t107  # noqa: E402

LEARN_ID = 270


def guide_record(stage: dict) -> dict:
    """Per kind of decision: how often the guide was offered, the sections read, NONE and unreadable replies."""
    out: dict = {}
    for c in stage.get("guide_consults") or []:
        k = out.setdefault(c["kind"], {"offered": 0, "read": 0, "none": 0, "unreadable": 0, "sections": {}})
        k["offered"] += 1
        sections = c.get("sections")
        k["unreadable" if sections is None else "read" if sections else "none"] += 1
        for n in sections or []:
            k["sections"][str(n)] = k["sections"].get(str(n), 0) + 1
    return out


def summarize(results: dict, sessions: Path | None = None) -> dict:
    """Ep106's analysis pointed at this episode's run id and tasks."""
    before = an106.LEARN_ID, an106.t106
    an106.LEARN_ID, an106.t106 = LEARN_ID, t107
    try:
        out = an106.summarize(results, sessions)
    finally:
        an106.LEARN_ID, an106.t106 = before
    out["verdicts"]["EP107"] = out["verdicts"].pop("EP106")
    j = next((x for x in results.get("ids") or [] if x.get("id") == LEARN_ID), {})
    out["guide"] = {s: guide_record(st) for s, st in (j.get("stages") or {}).items()}
    return out


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(summarize(res, sessions), indent=1, default=str))


if __name__ == "__main__":
    main()
