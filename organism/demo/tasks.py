"""The tasks the chat offers. They were chosen AFTER a screening of the learnable tasks below (docs/analysis/live-demo/): each
candidate was built several times with fresh seeds by the same loop the chat uses, and the ones that passed the gate most
often are offered, with their record shown on the page. The task generators stand in for the user: they give the core its
examples and, inside the server process only, the held-out and must-refuse requests the gate scores it on."""
from __future__ import annotations

from organism.eval import agent_dev_tasks as dev
from organism.eval import agent_evidence_tasks as evidence
from organism.eval.task_spec import Task

TITLES = {"dock_urgency": "Dock urgency", "parcel_band": "Parcel band", "stock_note": "Stock note", "rota_swap": "Rota swap",
          "meeting_slot": "Meeting slot", "facility_queue": "Facility queue", "return_desk": "Return desk",
          "visitor_pass": "Visitor pass", "cold_chain": "Cold chain"}
CANDIDATES = tuple(TITLES)                       # every task the user could teach that can be learned (screening used all)
CHOSEN = ("dock_urgency", "facility_queue", "parcel_band")      # the three that passed most often in the screening
SCREENING: dict = {   # fresh builds in the screening of 2026-12-22 (docs/analysis/live-demo/screening), the core being the 4-bit 7B on one T4
    "dock_urgency": "passed 5 of 5 fresh builds (3 before and 2 after a fix to how the core's replies are read)",
    "facility_queue": "passed 4 of 7 fresh builds (4 before and 3 after a fix to how the core's replies are read)",
    "parcel_band": "passed 1 of 9 fresh builds, 0 of 4 after the fix; it often fits the first examples but not new requests, so expect it to fail",
}
SHOWN_ROWS = 5          # example rows the chat shows as typed by the user


def task(name: str) -> Task:
    if name not in CANDIDATES:
        raise ValueError(f"unknown demo task {name!r}; choose one of {', '.join(CANDIDATES)}")
    return (evidence.TASKS if name in evidence.TASKS else dev.TASKS)[name]


def description(name: str) -> str:
    return (evidence.DESCRIPTIONS if name in evidence.TASKS else dev.DESCRIPTIONS)[task(name).name]


def listing(names=None) -> list:
    return [{"name": n, "title": TITLES[n], "description": description(n), "screening": SCREENING.get(n, "")}
            for n in names or CHOSEN]
