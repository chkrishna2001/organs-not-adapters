"""What happens when the user gives a task, before anything is built. The core decides each
step; code gathers the evidence, reads the reply and carries it out:

1. what does the task not say?  The core reads the description alone and names what is missing; the person answers or says
   it does not matter. The core then answers a few real requests and the person marks the wrong ones (organism/demo/engine.py).
2. if that fails: can a registered organ do it?  Evidence: each organ's card, the YES/NO routing and its answers on the examples.
3. if not: the core proposes size, rows and their source, time and what it needs; the user says yes or no.

No size, row count or time is set here. The time is the core's estimate, not a limit: nothing is stopped at it. Physical facts (GPU memory, the session's time) are shown to the core.
"""
from __future__ import annotations

import ast
import os
import re
import sys
import time
from pathlib import Path

from organism.agent import gate
from organism.organs.sizing import config_for_params, count_params

# fixed by the harness, none of them a limit on what the core may propose
SHOWN = 8              # worked examples in a prompt that answers or routes a request
CHECKED = 30           # requests (as many as the gate draws) used as evidence in steps 1 and 2
DECISION_TOKENS = 1000
PLAN_TOKENS = 1500
READ_TRIES = 3         # a reply that cannot be read is returned to the core with the reason, this many times in all
KAGGLE_SESSION_HOURS = 12.0

MISSING_ASK = "End your reply with one line: MISSING: <what you need that the task does not say, in a few words> or MISSING: nothing."
ORGAN_ASK = "End your reply with one line: ORGAN: <the organ's name> (it does this task) or ORGAN: none."
PLAN_ASK = """End your reply with these five lines, each on one line:
SIZE: <parameters of the organ, one number>
ROWS: <training rows, one number>
SOURCE: <where those rows come from>
MINUTES: <your estimate of the whole build in minutes, your own steps and the training, one number>
NEEDS: <what you need from the user, or nothing>"""

ANSWER_PROMPT = """You do this task for a user yourself. The user described it as:
{description}

{examples}A new request arrives:
{request}

Reply with only the answer, in the same form as the user's answers. If the request is not one of this task (unrelated, incomplete, or asking for something else), reply with exactly REFUSE."""

# the question measured in the development test of 2026-12-24: it named every missing piece, and also flagged 2 of 5 complete tasks
MISSING_PROMPT = """A user gave you this task:
{description}

No examples have been given. Before doing it, write down the rule you would follow to get the exact answer this user expects. Then list anything you had to assume because the task does not say it. {ask}"""


class Unreadable(RuntimeError):
    """The core's reply still could not be read after every try; nothing was decided."""


def diverse(rows: list, n: int) -> list:
    """n rows, those with an answer not yet shown first, so every kind of answer appears."""
    seen, first, rest = set(), [], []
    for q, a in rows:
        (rest if a in seen else first).append((q, a))
        seen.add(a)
    return (first + rest)[:n]


def worked(rows: list) -> str:
    return "\n".join(f"request: {q}\nanswer: {a}" for q, a in rows)


def split_examples(examples: list) -> tuple:
    """(shown, held back): at most half are shown, so with few examples some are still left to test on."""
    shown = diverse(examples, min(SHOWN, len(examples) // 2 or len(examples)))
    taken = {q for q, _a in shown}
    return shown, [(q, a) for q, a in examples if q not in taken][:CHECKED]


def answer_directly(core, description: str, examples: list, requests: list) -> list:
    """The core's own answers, one per request."""
    shown = f"Some requests and the answers the user gave:\n{worked(examples)}\n\n" if examples else ""
    prompts = [ANSWER_PROMPT.format(description=description, examples=shown, request=q) for q in requests]
    if not prompts:
        return []
    return [r.strip() for r in core.generate_many(prompts, temperature=0.0, max_new_tokens=gate.MAX_ANSWER_TOKENS)]


def _ask(core, prompt: str, read, tokens: int) -> tuple:
    """(what `read` made of the reply, the reply). `read` raises ValueError with what is wrong."""
    messages = [{"role": "user", "content": prompt}]
    for attempt in range(READ_TRIES):
        reply = core.chat(messages, tokens, 0.0)
        try:
            return read(reply), reply
        except ValueError as exc:
            why = str(exc)
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"Your reply could not be read: {why}"}]
    raise Unreadable(f"the core's reply could not be read after {READ_TRIES} tries: {why}")


def _last(reply: str, key: str) -> str:
    """The text after the last line that starts with `key:` (decoration such as ** or - is ignored)."""
    found = re.findall(rf"^[\s#>*`\-]*{key}[*`\s]*:[*`\s]*(.*?)[*`\s]*$", reply, re.M | re.I)
    if not found or not found[-1]:
        raise ValueError(f"there is no line '{key}: ...'")
    return found[-1]


# ------------------------------------------------------------ 1. what does the task not say
def missing_check(core, description: str) -> dict:
    """What the core says the description leaves out ("" for nothing). No example is shown."""
    def read(reply: str) -> str:
        said = _last(reply, "MISSING").strip("<>. ")
        return "" if said.lower().startswith("nothing") else said

    missing, reply = _ask(core, MISSING_PROMPT.format(description=description, ask=MISSING_ASK), read, DECISION_TOKENS)
    return {"missing": missing, "reply": reply}


# ------------------------------------------------------------ 2. can a registered organ do it
def organ_check(core, description: str, examples: list, organs: dict, route, device: str) -> dict:
    """`organs` is name -> Organ; `route(core, request)` is the store's YES/NO per card. Nothing is counted as served."""
    shown = diverse(examples, SHOWN)
    tested = list(examples)[:CHECKED]
    takes = {n: 0 for n in organs}
    for q, _a in shown:
        for r in route(core, q):
            takes[r["organ"]] += bool(r["takes"])
    facts, blocks = {}, []
    for name, organ in organs.items():
        right = 0
        for q, a in tested:
            out, logp = gate.answer(organ.model, q, device)
            right += not gate.is_refused(organ.serve, out, logp) and out == a
        facts[name] = {"takes": takes[name], "asked": len(shown), "right": right, "n": len(tested)}
        blocks.append(f"ORGAN {name}\nIts card: {organ.card}\nAsked whether it takes each of {len(shown)} of this task's "
                      f"requests, you said YES to {takes[name]}. Run on {len(tested)} of this task's requests, it gave the "
                      f"user's exact answer to {right}.")
    prompt = f"""A user gave you this task:
{description}

Some requests and the user's answers:
{worked(shown)}

These organs are registered:

""" + "\n\n".join(blocks) + f"""

Does one of them do this task? If none does, you go on to propose building one. {ORGAN_ASK}"""

    def read(reply: str) -> str:
        said = _last(reply, "ORGAN").split()[0].strip(".,;:\"'`*")
        if said.lower() == "none":
            return ""
        if said not in organs:
            raise ValueError(f"there is no organ named {said[:60]!r}; the names are {', '.join(organs)}, or none")
        return said

    name, reply = _ask(core, prompt, read, DECISION_TOKENS)
    return {"organ": name, "facts": facts, "reply": reply}


# ------------------------------------------------------------ 3. the plan
def session_facts(uptime_file: str = "/proc/uptime", kaggle: str = None, colab: str = None, env: dict = None) -> tuple:
    """(what is known about how long this machine lasts, minutes left or None when that is not known).

    The host's own environment variables decide first: Colab has a /kaggle folder too, so a folder alone does not say which
    host this is."""
    env = os.environ if env is None else env
    on_kaggle = "KAGGLE_KERNEL_RUN_TYPE" in env
    on_colab = not on_kaggle and "COLAB_RELEASE_TAG" in env
    linux = sys.platform.startswith("linux")      # the notebook hosts; elsewhere a folder of the same name means nothing
    kaggle = kaggle or ("/kaggle" if linux else "/no-such-folder")
    colab = colab or ("/content" if linux else "/no-such-folder")
    try:
        hours = float(Path(uptime_file).read_text().split()[0]) / 3600
    except (OSError, ValueError, IndexError):
        hours = time.process_time() / 3600
    if on_kaggle or (not on_colab and Path(kaggle).is_dir()):
        left = max(0.0, KAGGLE_SESSION_HOURS - hours)
        return (f"This is a Kaggle session. Kaggle ends one after {KAGGLE_SESSION_HOURS:.0f} hours; this machine has been up "
                f"{hours:.1f} h, so about {left:.1f} h are left. The account's weekly GPU quota cannot be read from here.", left * 60)
    if on_colab or Path(colab).is_dir():
        return (f"This is a Colab session, up {hours:.1f} h. Colab ends sessions at a time it does not state, and the GPU quota "
                "cannot be read from here.", None)
    return "How long this machine stays up, and any GPU quota, are not known to this program.", None


def measured_facts() -> str:
    """The FACTS list of the starter's facts.py, the same text the core can read in its folder."""
    tree = ast.parse((Path(__file__).with_name("starter") / "facts.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "FACTS":
            return "\n".join(f"- {text} (limits: {limits})" for _id, text, _source, limits in ast.literal_eval(node.value))
    raise RuntimeError("facts.py has no FACTS list")


def _number(text: str, key: str, units: dict) -> float:
    """One positive number with an optional unit; a range or a second number is returned to the core to settle."""
    clean = re.sub(r"(?<=\d)[,_](?=\d{3})", "", text.lower())
    found = re.findall(r"(\d+(?:\.\d+)?)\s*([a-z]*)", clean)
    if not found:
        raise ValueError(f"the line '{key}: {text[:60]}' has no number")
    if re.search(r"\d[\s\w]*?(-|–|\bto\b|\bor\b)\s*\d", clean):
        raise ValueError(f"the line '{key}: {text[:60]}' names a range; give one number")
    value = float(found[0][0]) * units.get(found[0][1], 1)
    if len(found) > 1 and found[0][1] in ("h", "hr", "hrs", "hour", "hours") and found[1][1].startswith("m"):
        value += float(found[1][0])          # "1 h 30 min"
    if value <= 0:
        raise ValueError(f"the line '{key}: {text[:60]}' is not a positive number")
    return value


_COUNT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}
_TIME = {"h": 60, "hr": 60, "hrs": 60, "hour": 60, "hours": 60}


def read_plan(reply: str) -> dict:
    return {"size": int(_number(_last(reply, "SIZE"), "SIZE", _COUNT)),
            "rows": int(_number(_last(reply, "ROWS"), "ROWS", _COUNT)),
            "source": _last(reply, "SOURCE")[:500],
            "minutes": _number(_last(reply, "MINUTES"), "MINUTES", _TIME),
            "needs": _last(reply, "NEEDS")[:500]}


def propose_plan(core, description: str, examples: list, n_refusals: int, n_inputs: int, facts: str) -> dict:
    prompt = f"""A user gave you this task:
{description}

Already handed over by the user: {len(examples)} requests with answers, {n_refusals} requests that must be refused, {n_inputs} requests without answers. Some of the answered ones:
{worked(diverse(examples, SHOWN))}

An organ is to be built for it: a small byte-level model trained from scratch that then does the task without you. You will write and run the scripts, make or ask for the training rows, train it and submit it to a gate, which tests it on requests you never see.

{facts}

Measured in earlier work with this kind of organ:
{measured_facts()}

Assess how complex the task is, then propose the build. The user reads your proposal and says yes or no. On yes you build it. The time you name is your estimate, shown to the user: nothing is stopped at it, and how long to train is your choice.
{PLAN_ASK}"""
    plan, reply = _ask(core, prompt, read_plan, PLAN_TOKENS)
    return {**plan, "reply": reply}


def built_size(params: int) -> int:
    """The number of parameters the organ builder (train.py --params) really makes for a size that is asked for."""
    return count_params(config_for_params(params))


def builder_facts() -> str:
    return (f"The organ builder (train.py --params) makes no organ smaller than {built_size(1):,} parameters: a size you name "
            "is built as the nearest one it can make.")


def plan_text(plan: dict) -> str:
    made = built_size(plan["size"])
    note = "" if made == plan["size"] else f" (the builder makes {made:,} for that)"
    return (f"organ size: {plan['size']:,} parameters{note}\ntraining rows: {plan['rows']:,}\nwhere they come from: {plan['source']}\n"
            f"your estimate of the time for the whole build: {plan['minutes']:.0f} minutes (not a limit)\nneeded from the user: {plan['needs']}")
