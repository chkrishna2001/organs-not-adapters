"""Ep104 offline gate c: a CPU end-to-end run of the whole shakedown and measured drivers with REAL trained organs (real trainer, gate,
checkpoints, DoubtOrgan) and the REAL router embedder and production routing and answer path, on two made-up tasks, with a
scripted core in the place of the 7B (it also plays the router's YES/NO). Nothing here says anything about the 7B.

Checked at the end: every check stage reached an adoption; at least one organ was certified; and for every adopted
setting the tool's served-path figures equal what the production served path then does on the same requests, request by
request and in total.

    python scripts/ep103_cpu_e2e.py --out <scratch dir> [--summary <json path>]
"""
from __future__ import annotations

import argparse
import functools
import json
import random
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

import lifecycle_ep100_journey_run as m100  # noqa: E402
import lifecycle_ep104_journey_run as m  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.eval.task_spec import Task  # noqa: E402
from organism.loop import decide as dc  # noqa: E402
from organism.loop import data_tool as dtl  # noqa: E402
from organism.loop import path_tool as pt  # noqa: E402
from organism.loop.orchestrator import route_query  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.registry.registry import Registry  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress  # noqa: E402
from organism.tests.test_ep99_driver import fake_probe  # noqa: E402
from organism.tests.test_ep100_system import Reviewer  # noqa: E402

LETTERS = "abcdefgh"


def _word(rng, n=3):
    return "".join(rng.choice(LETTERS) for _ in range(n))


TRUTH = {
    "swap": (r"Swap pair ([a-h]{3}) ([a-h]{3})", lambda a, b: f"{b}+{a}"),
    "stamp": (r"Stamp item (\d\d)(\d\d)(\d)", lambda a, b, c: f"S-{c}{a}{b}"),
}


def truth(q: str) -> str:
    for pattern, answer in TRUTH.values():
        found = re.fullmatch(pattern, q)
        if found:
            return answer(*found.groups())
    return "?"


def _task(name: str, sample_query, malformed) -> Task:
    def sample(rng):
        q = sample_query(rng)
        return q, truth(q)

    def refuse(rng, group):
        if group == "scope":
            return f"Why is the {_word(rng, 5)} river {_word(rng, 4)}?"
        if group == "malformed":
            return malformed(rng)
        return f"Burn the {name} order {_word(rng, 5)}"

    return Task(name, "possible", sample, refuse)


TASKS = {
    "swap": _task("swap", lambda r: f"Swap pair {_word(r)} {_word(r)}", lambda r: f"Swap pair {_word(r, 5)}"),
    "stamp": _task("stamp", lambda r: f"Stamp item {r.randint(10000, 99999)}", lambda r: f"Stamp item {_word(r, 4)}"),
}
HEADS = {"swap": "Swap pair", "stamp": "Stamp item"}
CHECK = ('```python\ndef check(query, answer):\n    m = re.fullmatch(r"Swap pair ([a-h]{3}) ([a-h]{3})", query)\n'
         '    if m:\n        return answer == m.group(2) + "+" + m.group(1)\n'
         '    m = re.fullmatch(r"Stamp item (\\d\\d)(\\d\\d)(\\d)", query)\n'
         '    return bool(m) and answer == "S-" + m.group(3) + m.group(1) + m.group(2)\n```')


class ScriptedCore(Reviewer):
    """Plays the 7B and its router. The router says YES to a request that starts with the card's skill words, and also to
    the scripted should-refuse request "Sing a ... song" on the swap card, so that it lets something through."""

    PLAN = ("use more of the requests you labelled", "ask the user for the correct answers", "write more should-refuse",
            "set aside part of the test data", "continue to choosing")

    def __init__(self):
        super().__init__(actions=["check_first"], derive=truth, sizes=("SIZE 1000000",))
        self.written = 0
        self.step: dict = {}
        self.looks = 0

    def _data_reply(self, base: str) -> str:
        name = re.search(r'organ "(\w+)"', base).group(1)
        k = self.step.get(name, 0)
        lines = [x for x in base.split("\nOptions:\n")[1].splitlines() if re.match(r"[A-Z]: ", x)]
        for want in self.PLAN[k:]:
            for x in lines:
                if want in x:
                    self.step[name] = self.PLAN.index(want) + 1
                    return x[0]
        return next(x[0] for x in lines if "continue to choosing" in x)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        base = prompt.split("\nYour reasoning about this decision:\n")[0]
        if "This is the test data stage" in base:
            if "Before choosing, write your reasoning" in prompt:
                return "thinking"
            return self._data_reply(base)
        if "You chose to:" in base:
            if "Before choosing, write your reasoning" in prompt:
                return "thinking"
            high = int(re.search(r"between (\d+) and (\d+)", prompt).group(2))
            what = base.split("You chose to:")[1].split("\n")[0]
            want = 60 if "use more" in what else 30 if "ask the user" in what else 40 if "write more" in what else 20
            return str(min(want, high))
        if "You had set aside test requests" in base:
            if "Before choosing, write your reasoning" in prompt:
                return "thinking"
            self.looks += 1
            lines = [x for x in base.split("\nOptions:\n")[1].splitlines() if re.match(r"[A-Z]: ", x)]
            return next(x[0] for x in lines if ("go back" in x) == (self.looks == 1))
        if "in order of floor (the first has no floor" in base:
            return "thinking" if "Before choosing, write your reasoning" in prompt else "2"
        if prompt.startswith("You are a strict capability-matching function"):
            card, query = prompt.rsplit("Capability card:\n", 1)[1].split("\nQuery: ")
            hit = any(f"- name: {n}\n" in card and head in query for n, head in HEADS.items())
            return "YES" if hit or ("- name: swap\n" in card and "Sing" in query) else "NO"
        if prompt.startswith("You are writing the capability card"):
            name = re.search(r'name is "(\w+)"', prompt).group(1)
            rng = random.Random(name)
            examples = [TASKS[name].sample(rng)[0] for _ in range(3)]
            return json.dumps({"description": f"Handles requests of the form '{HEADS[name]} ...'",
                               "example_queries": examples, "io_format": "request in, code out"})
        if "To train the organ to refuse them" in prompt:  # before the next branch: its wording matches that one too
            self.written += 1
            return "\n".join(f"Request: Sing about {_word(random.Random(i + self.written * 97), 5)}"
                             for i in range(20))
        if "requests that should be refused. Output one request per line" in prompt:
            return ("Swap pair onlyone\nSwap pair abc\nStamp item zz\nStamp item 12\nSing a song\n"
                    "Sing a longer song\nHow far is the moon?\nBurn the swap order\nBurn the stamp order\nName a river")
        if "Writing code is optional" in prompt:
            return ("```python\nfrom typing import List\n\ndef choose(settings: List[dict]):\n"
                    "    return settings[0]\n```")
        if "further requests that should be refused" in prompt and "Write 10 further" in prompt:
            self.written += 1
            return "\n".join(f"Sing me song {self.written}-{i} {_word(random.Random(i + self.written), 4)}" for i in range(10))
        if "This is the floor table of organ" in base:
            if "Before choosing, write your reasoning" in prompt:
                return "thinking"
            return "1"
        if "adopt none, in which case" in base:
            if "Output (one letter)" not in prompt or "Before choosing, write your reasoning" in prompt:
                return "thinking"
            lines = [x for x in base.splitlines() if re.match(r"[A-Z]: ", x)]
            order = ["floor table of organ 1, check 3", "write a Python check"]
            return next(x[0] for wanted in order for x in lines if wanted in x)
        if prompt.startswith("Write a Python function check"):
            return CHECK
        if "further requests that should be refused" in prompt:
            return "Sing me a tune\nDraw a map"
        if "Decide how many should-refuse requests" in prompt:
            return "60"
        if "labelling inputs that the user supplied" in prompt:
            return "2000"
        if dc.REASON_REQUEST not in prompt:
            if prompt.startswith(prompts.AMPLIFY_CHECK_SYSTEM_PROMPT[:50]):
                return truth(re.findall(r"Swap pair [a-h]{3} [a-h]{3}|Stamp item \d{5}", prompt)[-1])
            for name, value in (("batch size", "32"), ("learning rate", "0.002"), ("weight decay", "0.01"),
                                ("number of planned epochs", "60")):
                if f"Choose the {name} for" in prompt:
                    return value
        return super().generate(prompt, temperature, max_new_tokens)

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        if all(p.startswith(tuple(HEADS.values())) for p in prompts_):
            return ["?"] * len(prompts_)  # zero-shot: the scripted core cannot answer
        return [self.generate(p, temperature, max_new_tokens) for p in prompts_]

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        return sup.amplify(self, "r", "s", truth, None, "code", 1, n_target,
                           {e.query for e in seeds} | set(extra_seen_queries or ()))


TOOLS: list = []


class RecordingTool(dtl.DataPathTool):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        TOOLS.append(self)


class E2ERun(m.Run):
    check_tool_cls = RecordingTool


def compare_with_served(tool: pt.PathTool, spec: dict, registry, core, device: str) -> dict:
    """The production served path (route_query, then answer_with_organ) on the tool's own test requests, with the card
    as the run published it, against the tool's per-request prediction and counts."""
    predicted = tool.predicted(spec)  # every test request, set-aside ones included
    cache: dict = {}
    actual = {}
    for query in predicted:
        r = route_query(query, registry, core)
        actual[query] = bool(r.organ is not None and m.m102.answer_doubt(
            query, registry.get(r.organ), cache, core, device=device).verified)
    s = tool._served_pick(spec)
    with tool._viewing("all"):
        figures = tool._counts(s["organ"], s["check"], s["floor"])
        cs = tool.organs[s["organ"] - 1]["cs"]
        refuse = [x["query"] for x in cs["refuse"]]
        right = [row["query"] for kind, _position, row in tool._own_rows(cs) if kind != "refuse"]
    counts = {"refused": [figures["refused"], sum(not actual[q] for q in refuse)],
              "answered_correct_requests": [figures["correct_returned"] + figures["wrong_returned"],
                                            sum(actual[q] for q in right)]}
    return {"requests": len(predicted), "mismatches": sum(predicted[q] != actual[q] for q in predicted),
            "counts_tool_vs_served": counts, "router_share_refused": figures["refused_by_router"],
            "refuse_total": figures["refuse_total"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m.configure(no_new_after=1e9)
    m.SHAKEDOWN_HARD_END_S = m.SHAKEDOWN_NO_NEW_TASK_AFTER_S = m.MEASURED_HARD_END_S = 1e9
    m.MEASURED_NO_NEW_RUN_AFTER_S = 1e9
    core = ScriptedCore()

    class Progress(FakeProgress):
        last = 0.0

        def update(self, phase, force=False, **detail):
            if force or time.time() - self.last > 30:
                self.last = time.time()
                print(f"[e2e {time.time() - t0:6.0f}s] {phase} {detail}", flush=True)

    from organism.organs import trainer

    progress = Progress()
    trainer.PROGRESS_HOOK = lambda d: progress.update("training", epoch=d["epoch"], val_loss=round(d["val_loss"], 4))
    logger_for = lambda n: SessionLogger(n, sessions_dir=out / "sessions")  # noqa: E731
    # the shakedown: direct calls on a real organ with the real router, then the lifecycle of two made-up tasks
    shake = {"mode": "shakedown", "ids": [], "probe": {}, "weights_verified_after": True}
    m.run_shakedown(core, TASKS, list(TASKS), out / "shake", progress, logger_for, "cpu", shake["probe"],
                    run_cls=E2ERun, probe_fn=fake_probe)
    # the measured driver on the same made-up tasks
    results = {"mode": "measured", "ids": [], "tasks": {n: x.kind for n, x in TASKS.items()},
               "orders": {"240": list(TASKS)}, "weights_verified_after": True}
    m.session(core, TASKS, {240: list(TASKS)}, [240], out / "measured", progress, logger_for, "cpu", results,
              run_cls=E2ERun, probe_fn=fake_probe)
    probe = shake["probe"]
    summary = {"seconds": round(time.time() - t0), "shakedown_passed": probe["passed"],
               "shakedown_reasons": probe["reasons"],
               "shakedown_interfaces": [[r["interface"], r["ok"], r.get("seconds"), r.get("value") or r.get("error")]
                                        for r in probe["direct"]],
               "shakedown_details": {k: (len(v) if k == "mismatches" else v)
                                     for k, v in (probe["detail"].get("served_path_match_after_data") or {}).items()},
               "shakedown_criteria": m.an104.shakedown_summary(shake)["criteria"], "tasks": {}, "comparisons": {}}
    j = results["ids"][0]
    registry = Registry(cards_dir=out / "measured" / "cards" / "id240")
    for name, stage in j["stages"].items():
        summary["tasks"][name] = {"gate_rounds": [r["user_val_accuracy"] for r in stage["rounds"]],
                                  "certification": stage["certification"]["new"],
                                  "certified": stage["certification"]["certified"], "audit": stage.get("audit_status"),
                                  "data": m.an104.data_record(stage)}
        tool = next((t for t in reversed(TOOLS) if t.skill_name == name and name in j["kept"]), None)
        if tool is not None:  # certified: its card is still published
            card = registry.get(name)
            summary["comparisons"][name] = compare_with_served(tool, card.answer_check, registry, core, "cpu")
    summary["analysis_verdicts"] = m.an104.summarize(results)["verdicts"]
    runs_done = (j["status"] == "done" and len(j["stages"]) == len(TASKS)
                 and all(s.get("audit_status") == "done" and s.get("certify_status") == "done" for s in j["stages"].values()))
    summary["runs_done"] = runs_done
    data_used = [t["data"] for t in summary["tasks"].values() if t["data"]]
    direct_actions = set()
    for r in probe["direct"]:  # the shakedown's direct data stage lists the actions it took
        mt = re.search(r"actions \[(.*?)\]", str(r.get("value") or "")) if r["interface"] == "data_stage" else None
        direct_actions |= set(re.findall(r"'(\w+)'", mt.group(1))) if mt else set()
    summary["data_actions_seen"] = sorted({a["action"] for d in data_used for a in d["actions"]} | direct_actions)
    good = (probe["passed"] and runs_done and any(t["certified"] for t in summary["tasks"].values()) and summary["comparisons"]
            and all(c["mismatches"] == 0 and all(a == b for a, b in c["counts_tool_vs_served"].values())
                    for c in summary["comparisons"].values())
            and all(summary["shakedown_criteria"].values())
            and {"val", "user", "refuse", "aside"} <= set(summary["data_actions_seen"]))
    summary["gate_c"] = "PASS" if good else "FAIL"
    text = json.dumps(summary, indent=1)
    print(text, flush=True)
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(text + "\n", encoding="utf-8")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
