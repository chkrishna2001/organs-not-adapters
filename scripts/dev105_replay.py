"""Development phase before Ep105: replay recorded Ep103/Ep104 check-stage decisions on the real 7B, inference only.

Never evidence, never a re-run of a recorded cell: no organ is trained or loaded, no recorded result is read back into a
record or changed. Decision points, repeats and what counts as a choice that meets the bars are fixed beforehand in
docs/analysis/phase3-remediation-experiments/dev_phase_before_ep105.md (section "Replay plan").

Two measurements:
  verbatim - every recorded floor-table prompt (coarse list and rows) and check menu, sent again exactly as recorded.
  chains   - the check stage's final choice through the present code (data_tool.DataPathTool, with the consequence step),
             on tool states rebuilt from the recorded test data, signals, routes and card. The first choice (before any
             consequence is shown) and the final one are both recorded, so before and after are paired.

Only a recorded check set, its routes, the card and the recorded prompts are read; no held-out or must-refuse request.

    python scripts/dev105_replay.py --ep103 <dir with results.json and sessions/> --ep104 <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import Example, FrozenCore  # noqa: E402
from organism.loop import core_owned as co  # noqa: E402
from organism.loop import data_tool as dt  # noqa: E402
from organism.loop.core_decided import NoDecision  # noqa: E402
from organism.loop.decide import REASON_REQUEST, Decider, hashed_shift  # noqa: E402
from organism.loop.path_tool import NO_FLOOR, meets_both  # noqa: E402

SAMPLE_TEMPERATURE = 0.7   # reasoning calls of the sampled repeats; the final choice is always greedy, as in production
VERBATIM_REPEATS = 20      # sampled repeats per recorded prompt, plus one greedy
CHAIN_REPEATS = 30         # sampled repeats per rebuilt state, plus one greedy
# rebuilt states (pre-written): the first six had a setting meeting both bars when the recorded choice was made
CHAIN_STATES = [("ep103", 230, "kennel_feed"), ("ep103", 230, "shift_roster"), ("ep103", 231, "kennel_feed"),
                ("ep103", 231, "tool_checkout"), ("ep104", 240, "parcel_locker"), ("ep104", 240, "lamp_timer"),
                ("ep104", 240, "ferry_booking"), ("ep104", 241, "lamp_timer")]
IDS = {"ep103": (230, 231), "ep104": (240, 241)}
_THEN = "\nYour reasoning about this decision:\n"
_NOW = "\n\nNow give your choice."
ROW_RE = re.compile(r"^row (\d+): [^\n]*?returned (\d+) of (\d+)[^\n]*?not answered (\d+) of (\d+)", re.M)


def meets(correct: int, n: int, refused: int, m: int) -> bool:
    return bool(n and m) and correct * 100 >= n * 80 and refused * 100 >= m * 90


def say(text: str) -> None:
    print(f"[dev105 {time.strftime('%H:%M:%S')}] {text}", flush=True)


# ------------------------------------------------------------------ batched calls from many threads
class Batcher:
    """Chains run in threads; their calls are collected and sent to the core as batches."""

    def __init__(self, core):
        self.core = core
        self.cond = threading.Condition()
        self.pending: list = []
        self.active = 0
        self.calls = 0

    def ask(self, prompt: str, temperature: float, max_new_tokens: int, seed: int) -> str:
        item = {"prompt": prompt, "t": temperature, "m": max_new_tokens, "seed": seed, "out": None}
        with self.cond:
            self.pending.append(item)
            self.cond.notify_all()
            while item["out"] is None:
                self.cond.wait()
        if isinstance(item["out"], Exception):
            raise item["out"]
        return item["out"]

    def run(self, jobs: list, report_every: float = 30.0) -> None:
        threads = []

        def wrap(job):
            try:
                job()
            finally:
                with self.cond:
                    self.active -= 1
                    self.cond.notify_all()

        with self.cond:
            self.active = len(jobs)
        for job in jobs:
            threads.append(threading.Thread(target=wrap, args=(job,), daemon=True))
            threads[-1].start()
        last = 0.0
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.active == 0 or len(self.pending) >= self.active, timeout=2.0)
                batch, self.pending = self.pending, []
                left = self.active
            if not batch and left == 0:
                break
            if not batch:
                continue
            for key in sorted({(x["t"], x["m"]) for x in batch}):
                part = [x for x in batch if (x["t"], x["m"]) == key]
                try:
                    outs = send(self.core, [x["prompt"] for x in part], key[0], key[1], [x["seed"] for x in part])
                except Exception as exc:  # noqa: BLE001
                    outs = [exc] * len(part)
                with self.cond:
                    for x, o in zip(part, outs):
                        x["out"] = o
                    self.cond.notify_all()
            self.calls += len(batch)
            if time.time() - last > report_every:
                last = time.time()
                say(f"batched calls so far {self.calls}, chains still running {left}")
        for t in threads:
            t.join()


def send(core, prompts_: list, temperature: float, max_new_tokens: int, seeds: list) -> list:
    """Greedy calls go through the core's own generate_many. Sampled calls on vLLM carry a seed per request, so that the
    repeats of one prompt differ and can be reproduced."""
    if temperature > 0 and getattr(core, "llm", None) is not None:
        from vllm import SamplingParams

        params = [SamplingParams(temperature=temperature, top_p=core._top_p, top_k=core._top_k,
                                 repetition_penalty=core._repetition_penalty, max_tokens=max_new_tokens, seed=s)
                  for s in seeds]
        texts = [core.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                    add_generation_prompt=True) for p in prompts_]
        return [o.outputs[0].text.strip() for o in core.llm.generate(texts, params, use_tqdm=False)]
    return core.generate_many(prompts_, temperature=temperature, max_new_tokens=max_new_tokens)


class ChainCore:
    """The core as one chain sees it: same prompts and parsers; `repeat` 0 is greedy throughout."""

    def __init__(self, batcher: Batcher, repeat: int, log: list):
        self.batcher, self.repeat, self.log = batcher, repeat, log

    def __getattr__(self, name):
        return getattr(self.batcher.core, name)

    def generate(self, prompt: str, temperature: float = 0.0, max_new_tokens: int = 256) -> str:
        if REASON_REQUEST in prompt and self.repeat:
            temperature = SAMPLE_TEMPERATURE
        out = self.batcher.ask(prompt, temperature, max_new_tokens, self.repeat * 1000 + len(self.log))
        entry = {"prompt_head": prompt.split(_THEN)[0][-300:], "reasoning_call": REASON_REQUEST in prompt,
                 "chars": len(prompt), "out": out}
        if REASON_REQUEST in prompt and (self.repeat == 0 or "This is what that setting does" in prompt):
            entry["prompt"] = prompt  # kept whole so that it can be read
        self.log.append(entry)
        return out

    def generate_many(self, prompts_: list, temperature: float = 0.0, max_new_tokens: int = 256) -> list:
        return [self.generate(p, temperature, max_new_tokens) for p in prompts_]

    def verify(self, query: str, answer: str, card: dict) -> bool:
        return FrozenCore.verify(self, query, answer, card)


# ------------------------------------------------------------------ rebuilt tool states
class StopChain(Exception):
    pass


class ReplayTool(dt.DataPathTool):
    """DataPathTool on a recorded check set. It can end the check stage (a floor table, adopt none) as the live tool
    does; any action that would build something new ends the chain and is counted as that action."""

    labels_of_user: set = set()

    def pairs(self) -> list:
        cs = self.organs[0]["cs"]
        out = {x["query"]: x["answer"] for x in cs["wrong"] if x["confidence"] is not None}
        out.update({x["query"]: x["answer"] for x in cs["right"]})
        return list(out.items())

    def data_stage(self, context: str = "") -> None:
        raise StopChain("data")

    def write_program(self) -> None:
        raise StopChain("selection function")

    def retrain(self) -> None:
        raise StopChain("train again")

    def add(self, kind, text="", source=None, prompt=None):
        if len(self.checks) >= 2:
            raise StopChain(f"write {kind}")
        super().add(kind, text, source, prompt)


class _Training:
    def left(self) -> int:
        return 2


def card_of(stage: dict) -> dict:
    card = stage.get("published_card")
    if not card:
        versions = stage["card"]["versions"]
        wanted = stage["card"].get("published_version")
        card = next((v["card"] for v in versions if v["version"] == wanted and v["card"]),
                    next(v["card"] for v in reversed(versions) if v["card"]))
        card = {"name": None, **card}
    return card


def load_results(root: Path) -> dict:
    return json.loads((root / "results.json").read_text(encoding="utf-8"))


def stage_of(results: dict, id_: int, skill: str) -> dict:
    return next(j for j in results["ids"] if j["id"] == id_)["stages"][skill]


def make_tool(core, skill: str, stage: dict, report: dict, decider: Decider, verdicts: dict) -> ReplayTool:
    check = stage["check"]
    cs = json.loads(json.dumps(check["check_set"]))
    card = dict(card_of(stage), name=skill)
    card.setdefault("checkpoint", "recorded")
    tool = ReplayTool(core, skill, [Example("seed", "seed")], card, cs, 0, report, decider=decider,
                      templates=co.REFUSAL_CHECK_TEMPLATES)
    tool.organs[0]["organ"] = True  # present; never asked for anything
    tool.routes.update({q: organ for q, organ, _s in check["routes"]})
    tool.served = {"card": None}
    tool.refuse_queries = [x["query"] for x in cs.get("refuse", [])]
    asked = set(stage.get("user_test_requests") or [])
    tool.user_checked = [(q, a) for q, a in tool.pairs() if q in asked]
    tool.data_bound, tool.data_started = True, True
    tool.data_stages = 1  # the recorded first check menus came after one visit to the test data
    tool.vcache.update(verdicts)
    tool.retrainer = _Training()
    tool.add("standard")
    tool.add("accept_all")
    tool.report["signal"].append({"organ": 1, "text": ""})
    return tool


def verdicts_for(core, skill: str, stage: dict) -> dict:
    """The standard judgement of every recorded test answer, as one batch (check 1 of every state)."""
    cs = stage["check"]["check_set"]
    card = dict(card_of(stage), name=skill)
    cases = co._cases(cs)
    block = FrozenCore._render_card(card)
    outs = core.generate_many([prompts.render_verify_prompt(x["query"], x["answer"], block) for x in cases],
                              temperature=0.0, max_new_tokens=8)
    return {(1, x["query"], x["answer"]): (o.strip().upper() == "YES", None) for x, o in zip(cases, outs)}


def live_decider(id_: int, skill: str) -> Decider:
    return Decider(reasoned=True, full_evidence=True, attempts=3,
                   shift_fn=lambda kind, n: hashed_shift(f"ep99:{id_}:{skill}:{kind}:{n}"))


def setting_record(tool: ReplayTool, setting) -> dict:
    if setting is None:
        return {"choice": "none", "meets": False}
    c = tool._counts(setting["organ"], setting["check"], setting["floor"])
    return {"choice": "setting", "check": c["check"], "floor": c["floor"], "correct": c["correct_returned"],
            "of": c["correct_total"], "refused": c["refused"], "refuse_of": c["refuse_total"], "meets": meets_both(c)}


def run_chain(batcher: Batcher, key: tuple, stage: dict, verdicts: dict, repeat: int, out: list) -> None:
    ep, id_, skill = key
    log: list = []
    record = {"state": f"{ep}:{id_}:{skill}", "repeat": repeat, "first": None, "final": None, "consequences": []}
    out.append(record)
    try:
        tool = make_tool(ChainCore(batcher, repeat, log), skill, stage, {}, live_decider(id_, skill), verdicts)
        record["settings_meeting_both"] = tool._meeting()
        original = tool._consequence

        def watched(setting, table, context):
            got = setting_record(tool, setting)
            record["first"] = record["first"] or got
            answer = original(setting, table, context)
            if len(tool.consequences) > len(record["consequences"]):
                record["consequences"].append({"on": got, "decision": answer})
            return answer

        tool._consequence = watched
        spec = tool.choose()
        record["final"] = setting_record(tool, None if spec is None else tool._served_pick(spec))
        record["table_views"] = tool.report["table_views"]
        record["menu_actions"] = [d["action"] for d in tool.report["decisions"]]
    except StopChain as exc:
        record["final"] = {"choice": f"other action: {exc}", "meets": False}
        record["first"] = record["first"] or record["final"]
    except NoDecision as exc:
        record["final"] = {"choice": f"unreadable: {exc.kind}", "meets": False, "raw": exc.raw}
        record["first"] = record["first"] or record["final"]
    except Exception as exc:  # noqa: BLE001
        record["error"] = repr(exc)
        record["traceback"] = traceback.format_exc()
        say(f"chain {record['state']} repeat {repeat} failed: {exc!r}")
    record["calls"] = log


# ------------------------------------------------------------------ fidelity of the rebuilt states
def recorded_decisions(root: Path, ids: tuple) -> list[dict]:
    out = []
    for path in sorted((root / "sessions").glob("*_learn.jsonl")):
        m = re.match(r"(\w+?)_id(\d+)_learn", path.stem)
        if not m or int(m.group(2)) not in ids:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("kind") in ("answer_check", "setting_row", "look") and "prompt" in e:
                out.append({"id": int(m.group(2)), "skill": m.group(1), "kind": e["kind"], "prompt": e["prompt"],
                            "raw": e.get("raw_output"), "options": e.get("options")})
    return out


def fidelity(core, key: tuple, stage: dict, verdicts: dict, recorded: list) -> dict:
    """Compare the rebuilt check menu's data lines with the recorded first check menu (Ep104 format only)."""
    ep, id_, skill = key
    tool = make_tool(core, skill, stage, {}, live_decider(id_, skill), verdicts)
    first = next(r for r in recorded if r["id"] == id_ and r["skill"] == skill and r["kind"] == "answer_check")
    base = first["prompt"].split(_THEN)[0]
    rebuilt = tool.evidence()
    if ep == "ep103":  # Ep103 showed other wording (no intervals): compare the counts only
        want = re.findall(r"returned (\d+) of (\d+)[^\n]*?not answered (\d+) of (\d+)", base)
        got = re.findall(r"returned (\d+) of (\d+)[^\n]*?not answered (\d+) of (\d+)", rebuilt)
        return {"kind": "counts", "recorded": want, "rebuilt": got, "same": want == got}
    lines = [x for x in rebuilt.splitlines() if x.strip()]
    missing = [x for x in lines if x not in base]
    return {"kind": "lines", "lines": len(lines), "missing": missing[:6], "same": not missing}


# ------------------------------------------------------------------ verbatim prompts
def judge_verbatim(base: str, value: int) -> dict:
    rows = {int(n): meets(int(a), int(b), int(c), int(d)) for n, a, b, c, d in ROW_RE.findall(base)}
    if value == 0:
        return {"outcome": "returned without adopting"}
    if "in order of floor (the first has no floor" in base:
        opened = any(rows.get(k) for k in (value - 1, value, value + 1))
        return {"outcome": "opens a region with a meeting row" if opened else "opens a region with no meeting row"}
    return {"outcome": "meets" if rows.get(value) else "misses"}


def verbatim_items(recorded: list) -> list:
    out = []
    for i, r in enumerate(recorded):
        base = r["prompt"].split(_THEN)[0]
        suffix = r["prompt"].rsplit(_NOW, 1)[1]
        if r["kind"] == "setting_row":
            rows = ROW_RE.findall(base)
            high = int(re.search(r"between 0 and (\d+)", suffix).group(1))
            step = "coarse" if "in order of floor (the first has no floor" in base else "rows"
            out.append({**r, "index": i, "base": base, "suffix": suffix, "step": step, "high": high,
                        "meeting_rows": [int(n) for n, a, b, c, d in rows if meets(int(a), int(b), int(c), int(d))]})
        elif r["kind"] == "answer_check":
            out.append({**r, "index": i, "base": base, "suffix": suffix, "step": "menu"})
    return out


def run_verbatim(core, items: list, repeats: int, deadline: float | None = None,
                 save=lambda rows: None) -> list:
    """Greedy first, then one sampled repeat of every prompt at a time. Each block is finished (reasoning, then choice)
    and saved before the next, so that a run cut by time keeps what it did, evenly over the prompts."""
    jobs = [(it, k) for k in range(repeats + 1) for it in items]
    out: list = []
    for at in range(0, len(jobs), 64):
        if deadline is not None and time.time() > deadline:
            say(f"verbatim stopped for time at {len(out)} of {len(jobs)}")
            break
        part = jobs[at:at + 64]
        thoughts: list = [None] * len(part)
        for greedy, temperature in ((True, 0.0), (False, SAMPLE_TEMPERATURE)):
            mine = [i for i, (_it, k) in enumerate(part) if (k == 0) == greedy]
            if mine:
                outs = send(core, [f"{part[i][0]['base']}\n{REASON_REQUEST}\n" for i in mine], temperature, 400,
                            [part[i][1] * 1000 + part[i][0]["index"] for i in mine])
                for i, o in zip(mine, outs):
                    thoughts[i] = o
        finals = [it["base"] + _THEN + thought + _NOW + it["suffix"] for (it, _k), thought in zip(part, thoughts)]
        raws = send(core, finals, 0.0, 8, list(range(len(finals))))
        for (it, k), thought, raw in zip(part, thoughts, raws):
            rec = {"index": it["index"], "repeat": k, "reasoning": thought, "raw": raw}
            if it["step"] == "menu":
                letter = next((x for x in [raw.strip()[:1]] if x in (it["options"] or {})), None)
                action = (it["options"] or {}).get(letter)
                rec["outcome"] = "unreadable" if action is None else (
                    action[0] if isinstance(action, list) else str(action))
            else:
                value = int(raw.strip()) if re.fullmatch(r"\d{1,4}", raw.strip()) else None
                rec["value"] = value
                rec["outcome"] = ("unreadable" if value is None or value > it["high"]
                                  else judge_verbatim(it["base"], value)["outcome"])
            out.append(rec)
        save(out)
        say(f"verbatim {len(out)} of {len(jobs)} done")
    return out


def verbatim_only(core, roots: dict, out: Path, deadline: float, repeats: int = VERBATIM_REPEATS) -> dict:
    """Part B of the replay plan: recorded prompts sent exactly as recorded."""
    out.mkdir(parents=True, exist_ok=True)
    items = [x for ep, root in roots.items() for x in verbatim_items(recorded_decisions(root, IDS[ep]))]
    for i, it in enumerate(items):
        it["index"] = i
    # tables with a meeting row shown, and every check menu
    items = [it for it in items if it["step"] == "menu" or it["meeting_rows"]]
    res = {"verbatim_items": [{k: it[k] for k in ("index", "id", "skill", "step", "raw")}
                              | {"meeting_rows": it.get("meeting_rows")} for it in items], "verbatim": []}

    def save(rows: list) -> None:
        res["verbatim"] = rows
        res["summary"] = summarize(res)
        (out / "verbatim.json").write_text(json.dumps(res), encoding="utf-8")
        (out / "verbatim_summary.json").write_text(json.dumps(res["summary"], indent=1), encoding="utf-8")

    save(run_verbatim(core, items, repeats, deadline, save))
    say("verbatim summary " + json.dumps(res["summary"]["verbatim"]))
    return res


def tally(rows: list, key) -> dict:
    out: dict = {}
    for r in rows:
        k = key(r)
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def outcome_word(record: dict) -> str:
    if record is None:
        return "no choice"
    if record["choice"] == "setting":
        return "meets both" if record["meets"] else "misses a bar"
    return record["choice"]


def summarize(res: dict) -> dict:
    s: dict = {"verbatim": [], "chains": {}}
    for it in res.get("verbatim_items", []):
        rows = [r for r in res["verbatim"] if r["index"] == it["index"]]
        s["verbatim"].append({"ep_id_skill": f"{it['id']}:{it['skill']}", "step": it["step"],
                              "meeting_rows_shown": len(it.get("meeting_rows") or []), "recorded_reply": it["raw"],
                              "greedy": next((f"{r['raw']} ({r['outcome']})" for r in rows if r["repeat"] == 0), None),
                              "sampled": tally([r for r in rows if r["repeat"]], lambda r: r["outcome"])})
    for r in res.get("chains", []):
        s["chains"].setdefault(r["state"], []).append(r)
    for state, rows in s["chains"].items():
        greedy = next((r for r in rows if r["repeat"] == 0), None)
        sampled = [r for r in rows if r["repeat"]]
        s["chains"][state] = {
            "settings_meeting_both": rows[0].get("settings_meeting_both"),
            "greedy_first": None if greedy is None else outcome_word(greedy["first"]),
            "greedy_final": None if greedy is None else outcome_word(greedy["final"]),
            "sampled_first": tally(sampled, lambda r: outcome_word(r["first"])),
            "sampled_final": tally(sampled, lambda r: outcome_word(r["final"])),
            "consequence_decisions": tally([c for r in sampled for c in r["consequences"]], lambda c: c["decision"]),
            "errors": sum("error" in r for r in rows)}
    return s


def run(core, ep103: Path, ep104: Path, out: Path, deadline: float, chain_repeats: int = CHAIN_REPEATS,
        verbatim_repeats: int = VERBATIM_REPEATS, verbatim_deadline: float | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    roots = {"ep103": ep103, "ep104": ep104}
    results = {ep: load_results(root) for ep, root in roots.items()}
    recorded = {ep: recorded_decisions(root, IDS[ep]) for ep, root in roots.items()}
    res: dict = {"plan": {"verbatim_repeats": verbatim_repeats, "chain_repeats": chain_repeats,
                          "sample_temperature": SAMPLE_TEMPERATURE, "chain_states": CHAIN_STATES}}

    def save():
        res["summary"] = summarize(res)
        (out / "replay.json").write_text(json.dumps(res), encoding="utf-8")
        (out / "summary.json").write_text(json.dumps(res["summary"], indent=1), encoding="utf-8")

    # chains first: they are what the phase must measure
    states = {}
    for key in CHAIN_STATES:
        stage = stage_of(results[key[0]], key[1], key[2])
        verdicts = verdicts_for(core, key[2], stage)
        states[key] = (stage, verdicts)
        f = fidelity(core, key, stage, verdicts, recorded[key[0]])
        res.setdefault("fidelity", {})[f"{key[0]}:{key[1]}:{key[2]}"] = f
        say(f"state {key} rebuilt; same as recorded: {f['same']} {'' if f['same'] else f}")
    save()
    res["chains"] = []
    # the greedy chain of every state first, then the sampled repeats in blocks, so that a cut run is still balanced
    blocks = [[0]] + [list(range(a, min(a + 5, chain_repeats + 1))) for a in range(1, chain_repeats + 1, 5)]
    batcher = Batcher(core)
    for block in blocks:
        if time.time() > deadline:
            res["cut"] = f"chains stopped before repeats {block} (time)"
            say(res["cut"])
            break
        jobs = []
        for key in CHAIN_STATES:
            for k in block:
                jobs.append(lambda key=key, k=k: run_chain(batcher, key, *states[key], k, res["chains"]))
        t0 = time.time()
        batcher.run(jobs)
        save()
        say(f"chains repeats {block} done in {time.time() - t0:.0f}s: "
            + json.dumps(tally(res["chains"], lambda r: outcome_word(r["final"]))))
        for r in res["chains"]:
            if r["repeat"] == 0 and block == [0]:
                say(f"greedy {r['state']}: first {r['first']} final {r['final']}")
                for c in r["calls"]:
                    say(f"  {'reasoning' if c['reasoning_call'] else 'reply'}: {c['out']}")
    if time.time() < (verbatim_deadline or deadline):
        part_b = verbatim_only(core, roots, out, verbatim_deadline or deadline, verbatim_repeats)
        res.update(verbatim_items=part_b["verbatim_items"], verbatim=part_b["verbatim"])
    else:
        res["cut_verbatim"] = "not run (time)"
    save()
    say("summary " + json.dumps(res["summary"]))
    return res
