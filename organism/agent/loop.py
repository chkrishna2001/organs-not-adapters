"""The sandboxed core working on one task: the core writes and runs, code carries its actions out and reports facts.

The only limit on the work is time: the task's deadline where one is set, stated to the core (the chat sets none). One
command may run for all of it. No action counts, no ask counts, no size cap.

`core` needs: chat(messages, max_new_tokens, temperature) -> str; generate_many(prompts, temperature, max_new_tokens)
-> list[str]; count_tokens(text) -> int.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from organism.agent import actions, gate
from organism.agent.jail import Jail, JailError
from organism.agent.user import SimulatedUser

STARTER = Path(__file__).with_name("starter")
ORGANISM = Path(__file__).resolve().parents[1]
# what the (simulated) user hands over before the work starts: teaching is the user's job, so there is plenty of it. The
# volumes are a harness choice standing in for a real user; the core can ask for more.
GIVEN_EXAMPLES, GIVEN_REFUSALS, GIVEN_INPUTS = 300, 100, 500
SHOWN_EXAMPLES = 5
REPLY_TOKENS = 3000
CONTEXT_TOKENS = 16384
TEMPERATURE = 0.3
OUTPUT_HEAD, OUTPUT_TAIL = 1500, 2500
NOTES_SHOWN = 2000
NOTES_EARLIER = "NOTES_FROM_EARLIER_TASKS.md"
STUCK_SAME = 12     # this many identical replies with identical results in a row: recorded as STUCK


def tinylm_source() -> str:
    """The organ's model and tokenizer as one file, from the very code the gate builds organs with."""
    tok = (ORGANISM / "organs" / "tokenizer.py").read_text(encoding="utf-8")
    model = (ORGANISM / "organs" / "model.py").read_text(encoding="utf-8")
    sizing = (ORGANISM / "organs" / "sizing.py").read_text(encoding="utf-8")

    def strip(text: str) -> str:
        return "\n".join(ln for ln in text.splitlines()
                         if not ln.startswith(("from __future__", "from organism.")))

    return "from __future__ import annotations\n" + strip(tok) + "\n\n" + strip(model) + "\n\n" + strip(sizing) + "\n"


def starter_files() -> dict:
    out = {p.name: p.read_text(encoding="utf-8") for p in sorted(STARTER.iterdir()) if p.is_file()}
    out["tinylm.py"] = tinylm_source()
    out.update({f"original/{n}": t for n, t in list(out.items()) if n.endswith(".py")})
    out["GUIDE.md"] = (ORGANISM / "guide" / "core_guide.md").read_text(encoding="utf-8")
    return out


def import_lines(name: str) -> list:
    """Which starter scripts import from `name` (a .py file) and what they import, e.g. "train.py: from tinylm import TinyLM, ..."."""
    stem = name[:-3]
    out = []
    for other, text in starter_files().items():
        if "/" in other or not other.endswith(".py") or other == name:
            continue
        for m in re.finditer(rf"^from {re.escape(stem)} import (.+)$", text, re.M):
            out.append(f"{other} has `from {stem} import {m.group(1).strip()}`")
    return out


def clip(text: str, head: int = OUTPUT_HEAD, tail: int = OUTPUT_TAIL) -> str:
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n[... {len(text) - head - tail} characters not shown; READ a file to see more ...]\n{text[-tail:]}"


def instructions(description: str, examples: list, machine: str, refusals: list = (), inputs: list = (), plan: str = "") -> str:
    shown = "\n".join(json.dumps({"input": q, "output": a}) for q, a in examples[:SHOWN_EXAMPLES])
    refused = "\n".join(json.dumps({"input": q}) for q in refusals[:SHOWN_EXAMPLES])
    notes = (STARTER / "README.md").read_text(encoding="utf-8").strip()
    approved = f"\nTHE PLAN you proposed and the user approved (its time is your estimate, not a limit):\n{plan}\n" if plan else ""
    return f"""You are the core of a system that learns narrow tasks. You build a small model (an "organ"), trained from scratch, that then does one task without you. You work by writing files and running commands on a Linux machine, and by asking the user.

THE TASK, in the user's words:
{description}
{approved}
What the user has already given you:
- data/task_examples.jsonl: {len(examples)} requests with the user's answers. The first of them:
{shown}
- data/task_refusals.jsonl: {len(refusals)} requests that must be refused (unrelated to the task, incomplete, or asking for something else). The first of them:
{refused}
- data/task_inputs.jsonl: {len(inputs)} real requests without answers.

HOW IT ENDS. You SUBMIT an organ folder that passes the gate, or you GIVEUP and say why (some tasks cannot be learned).
The gate runs your organ on requests you have never seen and gives you only three scores: at least 90% of the examples in data/task_examples.jsonl answered exactly; at least 80% of 30 new requests answered exactly; at least 80% of 30 requests that must be refused are refused. The organ refuses by answering exactly REFUSE. Every attempt is recorded and uses new requests.

ACTIONS. An action is its word in capitals at the start of a line; you may write a line or two of thought first. A reply may hold several actions: they are done in the order written until one fails or one is SUBMIT, and you see the results together. Nothing else in a reply is carried out.
WRITE <file>            then one fenced code block with the whole file
REPLACE <file>          then two fenced code blocks: the exact old text, then the new text
RESTORE <file>          put back the untouched starter copy of a script from original/<file>
READ <file>             or: READ <file> <first line> <last line>
RUN <command>           a shell command in your folder
ASK EXAMPLES <n>        n requests with the user's answers, saved to a file
ASK INPUTS <n>          n real requests without answers, saved to a file
ASK ANSWERS <file>      the user's answers for the requests in your file (only for requests the user gave you)
ASK REFUSALS <n>        n requests the user says must be refused, saved to a file
ASK QUESTION <text>
SUBMIT <folder>         hands <folder>/organ.pt (and <folder>/serve.json if you wrote one) to the gate
GIVEUP <reason>
A person types every example and answer by hand. serve.json is optional: {{"refusal_text": "REFUSE", "floor": null}}; with a number as floor, an answer whose mean log probability is below it counts as refused.

YOUR FOLDER (README.md):
{notes}

NOTES.md: keep your plan and what you learned there. It is shown to you every turn, and older turns are dropped from your memory when it fills.

{machine}

Start by looking at what you have."""


MENU = """COMMANDS (shown every turn; a line starting with one of these words is an action, anything else is not done):
  RUN python prep.py --answered FILE... [--refuse FILE...] [--labelled FILE...] [--keep-back N] [--keep-back-refuse M] [--out data/train.jsonl]
        builds a training file: --refuse rows get the answer REFUSE; reports sources, duplicates, conflicts; sets examples aside in data/kept.jsonl
  RUN python train.py --data FILE [FILE...] [--refuse FILE...] --out FOLDER [--params N] [--epochs N] [--lr X] [--batch N] [--minutes N] [--keep best|last]
        defaults: --params 2000000 --epochs 60 --lr 0.001 --batch 64, no --minutes limit; organ.pt holds the epoch with the lowest validation loss (--keep last: the last)
  RUN python predict.py FOLDER FILE            answers the requests in FILE (scores them when FILE has "output")
  RUN python gatecheck.py FOLDER --correct data/kept.jsonl [--refuse data/kept_refuse.jsonl] [--floors -1.0,-0.5,-0.2]
        scores an organ on requests you hold, like the gate, and shows what each confidence floor would do
  RUN python label.py --examples FILE --inputs FILE [--k N] [--check FILE]     the core labels requests; scored on answers kept back
  RUN python facts.py                          measured facts from earlier work, with limits
  RUN <any shell command>                      ls, cat, head, wc, sed, python your_script.py ...
  WRITE <file> + one code block | REPLACE <file> + two code blocks | READ <file> [first last]
  RESTORE <file>      puts back the untouched starter copy from original/<file> (original/ holds train.py, predict.py, prep.py, gatecheck.py, label.py, facts.py, tinylm.py as given)
  ASK EXAMPLES <n> | ASK INPUTS <n> | ASK REFUSALS <n> | ASK ANSWERS <file> | ASK QUESTION <text>
  SUBMIT <folder> | GIVEUP <reason>"""


@dataclass
class TaskState:
    name: str
    turns: list = field(default_factory=list)        # [(reply, result)]
    outcome: str = ""
    reason: str = ""
    attempts: list = field(default_factory=list)     # one record per gate attempt
    asks: list = field(default_factory=list)
    started: float = 0.0
    seconds: float = 0.0
    core_calls_by_scripts: int = 0
    core_prompts_by_scripts: int = 0


def repeated_failure(failed: list) -> str:
    """A fact, not advice: the same last output line at the end of the last RUN commands that all failed."""
    n = 0
    for line in reversed(failed):
        if line != failed[-1]:
            break
        n += 1
    if n < 2:
        return ""
    return f"Your last {n} RUN commands all failed and all ended with this same output line: {failed[-1]!r}"


class TaskRun:
    def __init__(self, core, jail: Jail, user: SimulatedUser, name: str, description: str, seed: str, out: Path,
                 deadline: float, machine: str, device: str, log: Callable[[str], None] = print,
                 observe: Callable[[dict], None] = lambda event: None, given: tuple = (GIVEN_EXAMPLES, GIVEN_REFUSALS, GIVEN_INPUTS),
                 plan: str = ""):
        """`observe` gets one dict per step, for a live display: {"kind": "thinking" | "reply" | "action_start" | "action" |
        "output" | "script_asks" | "gate" | "outcome", ...}. It only watches; an exception it raises ends the task."""
        self.observe = observe
        self.plan = plan            # the approved plan, shown to the core; "" where no plan step ran
        self.given = given          # what the (simulated) user hands over before the work starts: answered examples, requests to refuse, requests without answers
        self.core, self.jail, self.user, self.seed, self.out = core, jail, user, seed, Path(out)
        self.description, self.deadline, self.machine, self.device, self.log = description, deadline, machine, device, log
        self.s = TaskState(name)
        self.counter = 0
        self.same_run = 0
        self.failed_runs: list = []      # the last output line of each RUN that failed since the last one that worked
        self.last_train: list = []
        self.last_scores: dict = {}      # script -> what its last finished run printed about scores
        self.last_reply: tuple = ()      # (characters, seconds the core took to write it)
        self.given_examples = self.given_refusals = 0
        self.first: list = []
        self.refusals_given: list = []
        self.inputs_given: list = []
        (self.out / "transcripts").mkdir(parents=True, exist_ok=True)
        self.transcript = self.out / "transcripts" / f"{name}.jsonl"

    def record(self, **row) -> None:
        with self.transcript.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": round(time.time() - self.s.started, 1), **row}, default=str) + "\n")

    def left_minutes(self) -> float:
        return max(0.0, (self.deadline - time.time()) / 60)

    # ------------------------------------------------------------ setting up
    def left_text(self, after: str, unlimited: str) -> str:
        left = self.left_minutes()
        return unlimited if left == float("inf") else f"{left:.0f}{after}"

    def prepare(self, earlier_notes: str = "", handed: tuple = None) -> None:
        """`handed` = (examples, refusals, inputs) already taken from the user (the plan step), instead of taking them now."""
        self.s.started = time.time()
        self.jail.setup()
        for name, text in starter_files().items():
            self.jail.write(name, text)
        if handed:
            self.first, self.refusals_given, self.inputs_given = (list(x) for x in handed)
        else:
            n_examples, n_refusals, n_inputs = self.given
            self.first = self.user.examples(n_examples)
            self.refusals_given = self.user.refusals(n_refusals)
            self.inputs_given = self.user.inputs(n_inputs)
        self.given_examples, self.given_refusals = len(self.first), len(self.refusals_given)
        for path, rows in (("data/task_examples.jsonl", [{"input": q, "output": a} for q, a in self.first]),
                           ("data/task_refusals.jsonl", [{"input": q} for q in self.refusals_given]),
                           ("data/task_inputs.jsonl", [{"input": q} for q in self.inputs_given])):
            self.jail.write(path, "".join(json.dumps(r) + "\n" for r in rows))
        self.jail.write("NOTES.md", "")
        if earlier_notes.strip():
            self.jail.write(NOTES_EARLIER, earlier_notes)

    # ------------------------------------------------------------ the loop
    def facts(self) -> str:
        """What the harness can see of the data and of repetition, as facts."""
        asked = sum(x.get("got", 0) for x in self.s.asks if x.get("kind") in ("EXAMPLES", "ANSWERS"))
        asked_r = sum(x.get("got", 0) for x in self.s.asks if x.get("kind") == "REFUSALS")
        lines = [f"\nFACTS: the user's answered examples: {self.given_examples} given at the start, {asked} asked for since "
                 f"(ASK EXAMPLES <n> asks for more); requests to refuse: {self.given_refusals} given, {asked_r} asked for since."]
        kept = []
        for name in ("data/kept.jsonl", "data/kept_refuse.jsonl"):
            try:
                kept.append(f"{name}: {len(self.jail.read_bytes(name, 20_000_000).decode('utf-8', 'replace').splitlines())} rows")
            except JailError:
                pass
        if kept:
            lines.append("Files named kept: " + "; ".join(kept) + " (rows a script of yours set aside; whether they are left out of training is up to that script).")
        if self.last_train:
            lines.append("Your last train.py run read: " + "; ".join(f"{f} {n} rows" for f, n in self.last_train) + ".")
        else:
            lines.append("No train.py run has finished yet.")
        for tool, said in self.last_scores.items():
            lines.append(f"Last finished {tool}: {said}")
        if self.s.attempts:
            lines.append(f"Last gate attempt ({self.s.attempts[-1]['attempt']}): {gate.line(self.s.attempts[-1])}")
        if self.last_reply:
            lines.append(f"Your last reply was {self.last_reply[0]} characters and took {self.last_reply[1]:.0f}s to write "
                         f"(that time comes out of this task's time).")
        repeat = repeated_failure(self.failed_runs)
        if repeat:
            lines.append(repeat)
        if self.same_run >= 2:
            lines.append(f"Your last {self.same_run} replies were identical with identical results; at {STUCK_SAME} in a row the task is ended as stuck.")
        return "\n".join(lines)

    def status(self) -> str:
        try:
            notes = self.jail.read_bytes("NOTES.md", 200_000).decode("utf-8", "replace").strip()
        except JailError:
            notes = ""
        try:
            files = self.jail.listing()
        except JailError as exc:
            files = f"(listing failed: {exc})"
        if len(notes) > NOTES_SHOWN:
            notes = notes[:NOTES_SHOWN] + "\n[NOTES.md is longer; only this much is shown]"
        return (MENU + self.facts() + f"\n[turn {len(self.s.turns) + 1}; {(time.time() - self.s.started) / 60:.0f} minutes used, "
                f"{self.left_text(' left for this task', 'no time limit for this task')}; gate attempts so far: {len(self.s.attempts)}]\n"
                f"Files:\n{files}\nNOTES.md:\n{notes or '(empty)'}")

    def messages(self) -> list:
        first = {"role": "user", "content": instructions(
            self.description, self.first, self.machine, self.refusals_given, self.inputs_given, self.plan)}
        status = self.status()
        budget = CONTEXT_TOKENS - REPLY_TOKENS - 600
        used = self.core.count_tokens(first["content"]) + self.core.count_tokens(status)
        kept: list = []
        for reply, result in reversed(self.s.turns):
            used += self.core.count_tokens(reply) + self.core.count_tokens(result) + 12
            if used > budget and kept:
                break
            kept.append((reply, result))
        kept.reverse()
        dropped = len(self.s.turns) - len(kept)
        if dropped:
            first = {"role": "user", "content": first["content"]
                     + f"\n\n({dropped} earlier turns are no longer shown to you; your files and NOTES.md remain.)"}
        out = [first]
        for reply, result in kept:
            out += [{"role": "assistant", "content": reply}, {"role": "user", "content": result}]
        out[-1] = {"role": "user", "content": out[-1]["content"] + "\n\n" + status}
        return out

    def run(self) -> TaskState:
        history: dict = {}
        same, last_key = 0, None
        while not self.s.outcome:
            if time.time() >= self.deadline:
                self.s.outcome, self.s.reason = "TIME", "the task's time ended"
                break
            t0 = time.time()
            self.observe({"kind": "thinking", "turn": len(self.s.turns) + 1, "minutes_left": self.left_minutes()})
            reply = self.core.chat(self.messages(), REPLY_TOKENS, TEMPERATURE)
            think = time.time() - t0
            self.last_reply = (len(reply), think)
            self.observe({"kind": "reply", "turn": len(self.s.turns) + 1, "text": reply[:6000], "seconds": think})
            # the reply goes to the live log too: what the core said survives even a killed run
            self.log("\n".join(f"[reply {self.s.name} {len(self.s.turns) + 1}] {ln}" for ln in reply[:1500].splitlines()))
            if len(reply) > 40_000:
                reply = reply[:40_000]
            try:
                acts = actions.parse_all(reply)
            except actions.Unreadable as exc:
                acts, result = [], f"Nothing was done: {exc}"
            act = acts[0] if acts else None
            if acts:
                result = self.act_all(acts)
                key = (tuple((x.name, x.arg, x.blocks) for x in acts if isinstance(x, actions.Action)),
                       re.sub(r" \(took [^)]*\)", "", result))
            else:
                key = ("unreadable", reply[:200])
            turn = len(self.s.turns) + 1
            before = history.setdefault(key, [])
            same = same + 1 if key == last_key else 1
            last_key = key
            self.same_run = same
            if before:
                result = (f"(You have sent this same reply, with this same result, {len(before)} time(s) before, in turns "
                          f"{', '.join(map(str, before[-6:]))}. Nothing has changed since. {same} identical replies in a row so far; "
                          f"at {STUCK_SAME} in a row the task is ended as stuck.)\n" + result)
            before.append(turn)
            if same >= STUCK_SAME:
                self.s.outcome = "STUCK"
                self.s.reason = f"{STUCK_SAME} identical replies with identical results in a row (turn {turn})"
            # a reply that could not be read is kept short in memory
            kept = reply if act is not None else reply[:600]
            self.s.turns.append((kept, result))
            self.record(turn=len(self.s.turns), seconds_core=round(think, 1), action=act.name if act else None, actions=[x.name for x in acts if isinstance(x, actions.Action)],
                        arg=act.arg if act else None, reply=reply, result=result)
            first_line = result.strip().splitlines()[0] if result.strip() else ""
            self.log(f"[progress] {self.s.name} turn {len(self.s.turns)} {act.name if act else 'UNREADABLE'} "
                     f"{(act.arg if act else '')[:60]!r} -> {first_line[:100]} | {self.left_text(' min left', 'no time limit')}")
            self.log("\n".join(f"[result {self.s.name} {len(self.s.turns)}] {ln}" for ln in clip(result, 500, 700).splitlines()))
        self.s.seconds = time.time() - self.s.started
        self.record(outcome=self.s.outcome, reason=self.s.reason)
        self.observe({"kind": "outcome", "outcome": self.s.outcome, "reason": self.s.reason})
        return self.s

    # ------------------------------------------------------------ actions
    def act_all(self, acts: list) -> str:
        """In the order written, until a RUN, WRITE, REPLACE or SUBMIT fails, one ends the task, or a SUBMIT (its result is
        to be seen first). A failed READ or ASK does not stop the rest."""
        notes = list(getattr(acts, "notes", []))
        out, done = [], 0
        for n, a in enumerate(acts, 1):
            if isinstance(a, actions.Unreadable):
                out.append(f"[{n}] not done: {a}")
                break
            if a.name == "GIVEUP" and n > 1:
                out.append(f"[{n}] GIVEUP not done: give up in a reply of its own, after seeing the results above")
                break
            result, ok = self.act_one(a)
            done += 1
            out.append(f"[{n}] {a.name} {a.arg[:80]}: {result}" if len(acts) > 1 else result)
            if (not ok and a.name not in ("READ", "ASK")) or a.name in ("SUBMIT", "GIVEUP") or self.s.outcome \
                    or time.time() >= self.deadline:
                break
        if done < len(acts):
            out.append(f"(stopped there: {done} of your {len(acts)} actions were done)")
        if notes:                       # first, so that a long result cannot push them out of sight
            head = ["WARNING: " + n for n in notes[:4]]
            if len(notes) > 4:
                head.append(f"(and {len(notes) - 4} more like these)")
            head.append("A shell command is run by a line `RUN <command>` (or a ```bash block on its own).")
            if any("NOT saved" in n for n in notes):
                head.append("Files that exist now: " + ", ".join(self.file_names()))
            out = head + out
        return clip("\n".join(out), 2000, 3500)

    def file_names(self) -> list:
        try:
            return [ln.split(" (")[0] for ln in self.jail.listing(40).splitlines()]
        except JailError:
            return []

    def act_one(self, a) -> tuple:
        turn = len(self.s.turns) + 1
        self.observe({"kind": "action_start", "turn": turn, "name": a.name, "arg": a.arg[:300]})
        try:
            result = self.act(a)
        except Exception as exc:  # noqa: BLE001 -- one failed action must not end the task
            result = f"{a.name} failed: {type(exc).__name__}: {str(exc)[:600]}"
            if "No such file" in result or "FileNotFound" in result:
                try:
                    names = [ln.split(" (")[0] for ln in self.jail.listing(40).splitlines()]
                    result += "\nFiles in your folder: " + ", ".join(names[:40])
                except Exception:  # noqa: BLE001
                    pass
            self.observe({"kind": "action", "turn": turn, "name": a.name, "arg": a.arg[:300], "ok": False, "result": clip(result, 600, 800)})
            return result, False
        ok = not result.startswith(("nothing", "not submitted")) and (a.name != "RUN" or result.startswith("exit code 0 "))
        self.observe({"kind": "action", "turn": turn, "name": a.name, "arg": a.arg[:300], "ok": ok, "result": clip(result, 600, 800)})
        return result, ok

    def act(self, a: actions.Action) -> str:
        return getattr(self, "do_" + a.name.lower())(a)

    def do_write(self, a) -> str:
        warn = ""
        if a.arg in starter_files() and not a.arg.startswith("original/") and a.arg.endswith(".py"):
            users = import_lines(a.arg)
            warn = (f"\nNote: {a.arg} is a starter script and other scripts import from it: "
                    + "; ".join(users) + (". A file with other contents breaks those scripts" if users else "")
                    + f". original/{a.arg} holds the untouched copy; `RESTORE {a.arg}` puts it back.")
        self.jail.write(a.arg, a.blocks[0])
        return f"wrote {a.arg} ({len(a.blocks[0].splitlines())} lines)" + warn

    def do_restore(self, a) -> str:
        name = a.arg.strip("`'\"")
        try:
            text = self.jail.read_bytes(f"original/{name.removeprefix('original/')}").decode("utf-8")
        except JailError:
            have = ", ".join(sorted(n[len("original/"):] for n in starter_files() if n.startswith("original/")))
            return f"nothing restored: there is no original/{name}. Untouched copies: {have}"
        self.jail.write(name.removeprefix("original/"), text)
        return f"restored {name.removeprefix('original/')} from original/ ({len(text.splitlines())} lines)"

    def do_replace(self, a) -> str:
        text = self.jail.read_bytes(a.arg).decode("utf-8", "replace")
        old, new = a.blocks
        n = text.count(old)
        if n != 1:
            old, new = old.rstrip("\n"), new.rstrip("\n")
            n = text.count(old)
        if n != 1:
            return f"nothing changed: the old text occurs {n} times in {a.arg} (it must occur exactly once)"
        self.jail.write(a.arg, text.replace(old, new))
        return f"changed {a.arg}"

    def do_read(self, a) -> str:
        parts = a.arg.split()
        nums = [int(x) for x in parts[1:] if x.isdigit()]
        lines = self.jail.read_bytes(parts[0].strip("`'\"")).decode("utf-8", "replace").splitlines()
        first = max(nums[0], 1) if nums else 1
        last = nums[1] if len(nums) > 1 else len(lines)
        out, size = [], 0
        for n in range(first, min(last, len(lines)) + 1):
            line = lines[n - 1][:400]
            size += len(line)
            if size > 5000:
                out.append(f"[stopped at line {n - 1} of {len(lines)}: READ {parts[0]} {n} {len(lines)} for the rest]")
                break
            out.append(f"{n}| {line}")
        return f"{parts[0]} ({len(lines)} lines):\n" + "\n".join(out)

    def do_run(self, a) -> str:
        left = self.deadline - time.time()

        def ask_core(prompts, max_tokens, temperature):
            texts = []
            for at in range(0, len(prompts), 64):
                if time.time() >= self.deadline:
                    raise TimeoutError("the task's time ended")
                texts += self.core.generate_many(prompts[at:at + 64], temperature=temperature, max_new_tokens=max_tokens)
                self.log(f"[progress] {self.s.name} script asks the core: {len(texts)}/{len(prompts)}")
                self.observe({"kind": "script_asks", "done": len(texts), "total": len(prompts)})
            return texts

        last = [time.time()]

        def on_line(line: str) -> None:
            self.observe({"kind": "output", "line": line[:400]})
            if time.time() - last[0] > 30:
                last[0] = time.time()
                self.log(f"[progress] {self.s.name} running ({last[0] - t0:.0f}s): {line[:160]}")

        t0 = time.time()
        res = self.jail.run(["bash", "-c", a.arg], timeout_s=max(left, 5), ask_core=ask_core, on_line=on_line)
        last_line = next((ln.strip() for ln in reversed(res.output.splitlines()) if ln.strip()), "(no output)")
        self.failed_runs = [] if res.code == 0 else self.failed_runs + [last_line[:200]]
        self.s.core_calls_by_scripts += res.core_calls
        self.s.core_prompts_by_scripts += res.core_prompts
        if "train.py" in a.arg and res.code == 0:
            rows = re.findall(r"^(\S+): (\d+) rows", res.output, re.M)
            if rows:
                self.last_train = [(f, int(n)) for f, n in rows]
        if res.code == 0:
            self.keep_scores(a.arg, res.output, res.seconds)
        end = "stopped: the task's time ended" if res.code is None else f"exit code {res.code}"
        asked = f"; it asked the core {res.core_prompts} prompts" if res.core_prompts else ""
        return f"{end} (took {res.seconds:.0f}s{asked})\n{clip(res.output.strip()) or '(no output)'}"

    def keep_scores(self, command: str, output: str, seconds: float) -> None:
        """The score lines a finished train.py, predict.py or gatecheck.py run printed, kept for the status block."""
        lines = output.splitlines()
        for tool, wanted in (("train.py", r"(epoch \d+/\d+ |organ\.pt holds |exact match on |stopped at --minutes)"),
                             ("predict.py", r"(exact match: |\d+ requests without expected answers)"),
                             ("gatecheck.py", r"(correct requests \(|requests to refuse \()")):
            if tool not in command:
                continue
            found = [ln.strip() for ln in lines if re.match(wanted, ln.strip())]
            if tool == "train.py":
                epochs = [ln for ln in found if ln.startswith("epoch ")]
                found = epochs[-1:] + [ln for ln in found if not ln.startswith("epoch ")]
            if found:
                self.last_scores[tool] = (f"`{command.strip()[:120]}` (took {seconds:.0f}s): "
                                          + " | ".join(found[-6:])[:500])

    def _save_rows(self, kind: str, rows: list, path: str = "", append: bool = False) -> str:
        text = "".join(json.dumps(r) + "\n" for r in rows)
        refused = ""
        if path:
            try:
                before = ""
                if append:
                    try:
                        before = self.jail.read_bytes(path, 20_000_000).decode("utf-8", "replace")
                    except JailError:
                        pass
                self.jail.write(path, (before if not before or before.endswith("\n") else before + "\n") + text)
                return path
            except (JailError, OSError, ValueError) as exc:
                refused = f" (could not write {path!r}: {str(exc)[:120]})"
        self.counter += 1
        default = f"data/user_{kind}_{self.counter}.jsonl"
        self.jail.write(default, text)
        return default + refused

    def do_ask(self, a) -> str:
        words = a.arg.split(None, 1)
        kind = words[0].upper().rstrip(":") if words else ""
        rest = words[1].strip() if len(words) > 1 else ""
        target, append = "", False
        named = re.search(r"(>>?)\s*([^\s>|;&]+)\s*$", rest)        # `> file` replaces the file, `>> file` adds to it
        if kind in ("EXAMPLES", "INPUTS", "REFUSALS", "ANSWERS") and named and named.start() > 0:
            target, append = named.group(2).strip("`'\""), named.group(1) == ">>"
            rest = rest[:named.start()].strip()
        number = next((int(w.replace(",", "")) for w in rest.split() if w.replace(",", "").isdigit()), None)
        if kind == "QUESTION":
            self.user.counts["questions"] += 1
            self.s.asks.append({"kind": kind, "text": rest})
            return "The user did not answer the question. Ask for examples of what you want to know."
        if kind == "ANSWERS":
            if not rest:
                return "nothing asked: ASK ANSWERS <file>"
            path = rest.split()[0].strip("`'\"")
            asked = []
            for line in self.jail.read_bytes(path, 20_000_000).decode("utf-8", "replace").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    asked.append(d["input"] if isinstance(d, dict) else str(d))
                except (ValueError, KeyError):
                    asked.append(line)
            got = self.user.answers(asked)
            rows = [{"input": q, "output": x} for q, x in got]
            saved = self._save_rows("answers", rows, target, append)
            self.s.asks.append({"kind": kind, "asked": len(asked), "got": len(got)})
            return (f"the user answered {len(got)} of your {len(asked)} requests (it can only answer requests it gave you); "
                    f"saved to {saved}\n" + "\n".join(json.dumps(r) for r in rows[:3]))
        if kind not in ("EXAMPLES", "INPUTS", "REFUSALS") or number is None:
            return f"nothing asked: could not read {a.arg!r}. Forms: ASK EXAMPLES 20, ASK INPUTS 20, ASK ANSWERS file, ASK REFUSALS 20, ASK QUESTION text"
        if kind == "EXAMPLES":
            rows = [{"input": q, "output": x} for q, x in self.user.examples(number)]
        elif kind == "INPUTS":
            rows = [{"input": q} for q in self.user.inputs(number)]
        else:
            rows = [{"input": q} for q in self.user.refusals(number)]
        saved = self._save_rows(kind.lower(), rows, target, append)
        extra = " ".join(w for w in rest.split() if not w.replace(",", "").isdigit())
        if extra:
            saved += f" (only the number was used, not {extra[:80]!r}: the user cannot choose requests by kind)"
        self.s.asks.append({"kind": kind, "asked": number, "got": len(rows)})
        return (f"the user gave {len(rows)} {'requests to refuse' if kind == 'REFUSALS' else kind.lower()}; saved to {saved}\n"
                + "\n".join(json.dumps(r) for r in rows[:5]))

    def do_submit(self, a) -> str:
        folder = a.arg.split()[0].strip("`'\"").rstrip("/")
        if folder.endswith("organ.pt"):
            folder = folder[:-len("organ.pt")].rstrip("/") or "."
        try:
            organ = self.jail.read_bytes(f"{folder}/organ.pt", gate.MAX_ORGAN_BYTES)
            try:
                serve_text = self.jail.read_bytes(f"{folder}/serve.json", 10_000).decode("utf-8", "replace")
            except JailError:
                serve_text = ""
            model, serve = gate.load_organ(organ, serve_text)
        except (JailError, gate.SubmissionError) as exc:
            made = "" if "organ.pt" not in str(exc) else f" (`python train.py --data ... --out {folder}` writes {folder}/organ.pt)"
            return f"not submitted (no held-out request used): {exc}{made}"
        n = len(self.s.attempts) + 1
        digest = hashlib.sha256(organ).hexdigest()
        same = next((r["attempt"] for r in self.s.attempts if r.get("sha256") == digest), None)
        kept = self.out / "kept" / self.s.name / f"attempt{n}"
        kept.mkdir(parents=True, exist_ok=True)
        (kept / "organ.pt").write_bytes(organ)
        (kept / "serve.json").write_text(json.dumps(serve), encoding="utf-8")
        correct, refuse = self.user.held_out(f"{self.seed}:attempt{n}", gate.N_CORRECT, gate.N_REFUSE)
        s = gate.score(model, serve, self.first, correct, refuse, self.device)
        record = {"attempt": n, "params": model.num_params(), "serve": serve, "sha256": digest, **s}
        self.s.attempts.append(record)
        (kept / "gate.json").write_text(json.dumps({**record, "held_out_correct": correct, "held_out_refuse": refuse}),
                                        encoding="utf-8")
        self.observe({"kind": "gate", **record, "line": gate.line(s)})
        del model
        if s["passed"]:
            self.s.outcome, self.s.reason = "PASSED", f"gate attempt {n}"
        return (f"gate attempt {n}: {gate.line(s)}"
                + (f"\n(This organ.pt is byte for byte the one you submitted as attempt {same}.)" if same else ""))

    def do_giveup(self, a) -> str:
        self.s.outcome, self.s.reason = "GIVEUP", a.arg
        return "recorded"

    def notes(self) -> str:
        try:
            return self.jail.read_bytes("NOTES.md", 200_000).decode("utf-8", "replace")
        except JailError:
            return ""
