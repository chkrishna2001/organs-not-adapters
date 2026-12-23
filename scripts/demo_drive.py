"""Drives a running demo server over its own web API, as a person would: waits for the core, teaches each task, then asks the
organs their sample requests and some requests nothing was built for. Used to prove the demo end to end without a browser.
It stands in for a user who says yes to every proposed build; the proposal is recorded.

    python scripts/demo_drive.py --base http://127.0.0.1:8000 --code <access code> --out runs/demo_drive
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

NOT_BUILT = ["What is the capital of France?", "book a meeting room for tomorrow at 3pm", "how many days are in March?"]


class Client:
    def __init__(self, base: str, code: str):
        self.base, self.code, self.ver, self.epoch, self.events = base.rstrip("/"), code, 0, "", {}

    def call(self, path: str, body: dict = None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"x-code": self.code, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
                return json.load(r)
        except urllib.error.HTTPError as exc:
            return {"error": json.load(exc).get("error", str(exc)), "status": exc.code}

    def view(self) -> dict:
        v = self.call(f"/api/view?since={self.ver}&epoch={self.epoch}")
        if v.get("epoch") != self.epoch:
            self.epoch, self.ver, self.events = v["epoch"], 0, {}
            return self.view()
        for e in v["events"]:
            self.events[e["id"]] = e
        self.ver = v["ver"]
        return v


def wait(client: Client, done, minutes: float, label: str, say) -> dict:
    end, last = time.time() + minutes * 60, ""
    while time.time() < end:
        v = client.view()
        line = f"{v['status']['phase']} {v['status']['detail']}"
        if line != last:
            say(f"  [{label}] {line}")
            last = line
        if done(v):
            return v
        time.sleep(2)
    raise TimeoutError(f"{label}: not done after {minutes} minutes")


def read_own(path: str) -> dict:
    """A task file with blocks under `=== heading ===` lines, in the order of the page's boxes (see demo-release/custom_task_*.txt)."""
    blocks, key = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("=== ") and line.endswith(" ==="):
            key = len(blocks)
            blocks[key] = []
        elif key is not None:
            blocks[key].append(line)
    texts = ["\n".join(b).strip() for b in blocks.values()]
    if len(texts) not in (6, 7):
        raise SystemExit(f"{path}: expected 6 or 7 blocks, found {len(texts)}")
    return dict(zip(("title", "description", "examples", "refusals", "held_correct", "held_refuse", "more"), texts))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", default="runs/demo_drive")
    ap.add_argument("--tasks", default="dock_urgency,parcel_band,stock_note")
    ap.add_argument("--ready-minutes", type=float, default=40)
    ap.add_argument("--build-minutes", type=float, default=80, help="the longest wait beyond the time of the approved plan")
    ap.add_argument("--own", default="", help="a task file typed into the page's own-task form (the person's task); built after --tasks")
    ap.add_argument("--no-queries", action="store_true", help="only build (the screening)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def say(text: str) -> None:
        print(f"[drive {int(time.time() - t0) // 60:02d}:{int(time.time() - t0) % 60:02d}] {text}", flush=True)

    c = Client(args.base, args.code)
    for _ in range(90):                     # the server may still be starting
        try:
            urllib.request.urlopen(args.base.rstrip("/") + "/api/health", timeout=5)  # noqa: S310
            break
        except OSError:
            time.sleep(2)
    wait(c, lambda v: v["ready"] or v["status"]["phase"] == "failed", args.ready_minutes, "start", say)
    if not c.view()["ready"]:
        say("the demo did not start")
        return 2
    say("ready")
    builds = []
    names = [n for n in args.tasks.split(",") if n]
    if args.own:
        names.append("own")
    for name in names:
        before = len(c.events)
        say(f"teaching {name}")
        own_before = len(c.view()["organs"]) if name == "own" else 0
        spec = read_own(args.own) if name == "own" else {}
        more = spec.pop("more", "")                 # what the person types if the core asks for more examples (once)
        r = c.call("/api/own", spec) if name == "own" else c.call("/api/build", {"task": name})
        if "error" in r:
            say(f"  refused: {r['error']}")
            return 3
        def answer_core(v, name=name):
            nonlocal more          # the person has typed everything they have: say so when the core asks for more
            if name == "own" and v.get("need"):
                kind, text = v["need"]["kind"], ""
                if kind == "examples" and more:
                    text, more = more, ""
                say(f"  the core asked for more ({kind}); answering with {len([l for l in text.splitlines() if l.strip()])} lines")
                c.call("/api/provide", {"kind": kind, "text": text})
            return not v["busy"] and len(c.events) > before
        v = wait(c, answer_core, args.build_minutes, name, say)
        plan = v.get("plan")
        if plan:
            say(f"  proposed: {plan['size']:,} parameters, {plan['rows']:,} rows, {plan['minutes']:.0f} minutes; saying yes")
            before = len(c.events)
            r = c.call("/api/approve", {"id": plan["id"], "yes": True})
            if "error" in r:
                say(f"  refused: {r['error']}")
                return 3
            v = wait(c, answer_core, plan["minutes"] + args.build_minutes, name, say)
        passed = (any(o["name"].startswith("own_") for o in v["organs"]) and len(v["organs"]) > own_before if name == "own"
                  else any(o["name"] == name and o["attempt"] for o in v["organs"])) and list(c.events.values())[-1]["kind"] == "organ"
        builds.append({"task": name, "passed": passed, "plan": plan, "checks": [e["title"] for e in c.events.values()
                                                                               if e["kind"] == "check"]})
        say(f"{name}: {'organ registered' if passed else 'NO organ'}; gate attempts "
            f"{[e['title'] for e in c.events.values() if e['kind'] == 'gate'][-3:]}")
        (out / "drive.json").write_text(json.dumps({"builds": builds, "seconds": round(time.time() - t0)}), encoding="utf-8")
    if args.no_queries:
        (out / "events.json").write_text(json.dumps(list(c.events.values())), encoding="utf-8")
        return 0
    v = c.view()
    asked = [(s, o["name"]) for o in v["organs"] for s in o["samples"]] + [(q, "") for q in NOT_BUILT]
    results = []
    for text, expected in asked:
        c.call("/api/query", {"text": text})
        v = wait(c, lambda v: not v["busy"], 5, "query", say)
        last = list(c.events.values())[-1]
        row = {"request": text, "expected_organ": expected, "kind": last["kind"],
               "answer": last["title"] if last["kind"] == "answer" else "", "organ": last.get("organ", ""),
               "confidence": last.get("confidence"), "routes": last.get("routes")}
        results.append(row)
        say(f"asked {text!r} -> {row['kind']} {row['answer']!r} {row['organ']} {row['confidence']}")
    (out / "events.json").write_text(json.dumps(list(c.events.values())), encoding="utf-8")
    (out / "drive.json").write_text(json.dumps({"builds": builds, "queries": results, "seconds": round(time.time() - t0)}),
                                    encoding="utf-8")
    say(f"done in {int(time.time() - t0)} s; organs built: {builds}")
    return 0 if all(b["passed"] for b in builds) else 1


if __name__ == "__main__":
    sys.exit(main())
