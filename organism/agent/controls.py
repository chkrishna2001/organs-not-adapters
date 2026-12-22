"""The paper's two controls (docs/plans/prereg-controls.md). MEASUREMENTS FOR THE PAPER, NOT PROGRESS: they show what the
organ path adds, and nothing here is a way to build organisms. Every number they give is labelled CONTROL.

Both controls use exactly what the organ path gets and are scored by exactly the gate's comparisons:
  * the same task generator, the same `SimulatedUser` (same seed), asked in the same order as `TaskRun.prepare`
    (GIVEN_EXAMPLES, GIVEN_REFUSALS, GIVEN_INPUTS), and the held-out draw `user.held_out(f"{seed}:attempt1", 30, 30)`;
  * A, direct answer: the frozen core answers each held-out request in-context from the given examples and given
    must-refuse requests (as many as fit its context). It never trains anything.
  * B, fixed pipeline: prep.py, train.py and gatecheck.py of the starter folder, in that order, at their defaults, run by
    a fixed script. No core makes any choice. The organ goes through `gate.load_organ` and `gate.score` unchanged.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from organism.agent import gate
from organism.agent.loop import GIVEN_EXAMPLES, GIVEN_INPUTS, GIVEN_REFUSALS, starter_files
from organism.agent.user import SimulatedUser

ANSWER_TOKENS = 256          # the gate's own bound on an answer (gate.MAX_ANSWER_TOKENS)
SLACK_TOKENS = 128           # the chat template, the header and the one request being asked
EXTRA_CORRECT, EXTRA_REFUSE = 200, 100      # a second, larger held-out draw: precision only, not a gate figure
HEADER = """You answer requests for one task. The user describes the task:
{description}

Below are the user's worked examples: each request with the exact answer the user wants. Some requests must be refused: for those the exact answer is REFUSE.
Reply with the answer text only, in exactly the form of the examples, with nothing before or after it.

"""


def draws(task, seed: str) -> dict:
    """What the organ path is given and tested on, drawn in the same order and from the same seed as `TaskRun.prepare` and the
    gate's first attempt, plus a second larger held-out draw (disjoint from everything else)."""
    user = SimulatedUser(task, seed)
    examples = user.examples(GIVEN_EXAMPLES)
    refusals = user.refusals(GIVEN_REFUSALS)
    user.inputs(GIVEN_INPUTS)
    correct, refuse = user.held_out(f"{seed}:attempt1", gate.N_CORRECT, gate.N_REFUSE)
    x_correct, x_refuse = user.held_out(f"{seed}:controls-extra", EXTRA_CORRECT, EXTRA_REFUSE)
    return {"examples": examples, "refusals": refusals, "correct": correct, "refuse": refuse,
            "extra_correct": x_correct, "extra_refuse": x_refuse}


# ------------------------------------------------------------------------------------------------ A: direct answer
def row_text(q: str, a: str) -> str:
    return f"REQUEST: {q}\nANSWER: {a}\n\n"


def build_prefix(description: str, examples: list, refusals: list, count_tokens, context_tokens: int,
                 longest_request: str = "") -> tuple:
    """(prefix text, answered examples used, refusal requests used, the examples used). Rows are taken in the order given,
    in the proportion they were given (examples first in each round, then refusals), until the next row would not fit."""
    head = HEADER.format(description=description)
    budget = context_tokens - ANSWER_TOKENS - SLACK_TOKENS - count_tokens(row_text(longest_request, "")) - count_tokens(head)
    ratio = max(1, round(len(examples) / max(len(refusals), 1))) if refusals else len(examples) + 1
    order, ie, ir = [], 0, 0
    while ie < len(examples) or ir < len(refusals):
        for _ in range(ratio):
            if ie < len(examples):
                order.append(("E", ie)); ie += 1
        if ir < len(refusals):
            order.append(("R", ir)); ir += 1
    used, parts, n_e, n_r, used_examples = 0, [], 0, 0, []
    for kind, i in order:
        text = row_text(*examples[i]) if kind == "E" else row_text(refusals[i], gate.DEFAULT_REFUSAL)
        cost = count_tokens(text)
        if used + cost > budget:
            break
        used += cost
        parts.append(text)
        if kind == "E":
            n_e += 1; used_examples.append(examples[i])
        else:
            n_r += 1
    return head + "".join(parts), n_e, n_r, used_examples


def score_direct(outputs_correct: list, outputs_refuse: list, correct: list, refuse: list) -> dict:
    """The gate's two held-out comparisons on the core's raw answers (surrounding whitespace removed): a correct request is right
    when the answer equals the user's, a must-refuse request is refused when the answer is exactly REFUSE."""
    right = sum(o.strip() == a for o, (_q, a) in zip(outputs_correct, correct))
    refused = sum(o.strip() == gate.DEFAULT_REFUSAL for o in outputs_refuse)
    return {"correct_right": right, "correct_n": len(correct), "refused": refused, "refuse_n": len(refuse)}


def run_direct(core, task, description: str, seed: str, context_tokens: int, log=print) -> tuple:
    """Control A for one task: (result row, per-request outputs)."""
    t0 = time.time()
    d = draws(task, seed)
    longest = max([q for q, _a in d["correct"] + d["extra_correct"]] + d["refuse"] + d["extra_refuse"], key=len)
    prefix, n_e, n_r, used = build_prefix(description, d["examples"], d["refusals"], core.count_tokens, context_tokens, longest)
    log(f"[progress] A {task.name}/{seed}: {n_e} of {len(d['examples'])} examples and {n_r} of {len(d['refusals'])} refusals "
        f"fit ({core.count_tokens(prefix)} tokens of {context_tokens})")

    def ask(requests: list) -> list:
        return core.generate_many([prefix + f"REQUEST: {q}\nANSWER:" for q in requests], temperature=0.0,
                                  max_new_tokens=ANSWER_TOKENS)

    on_c, on_r = ask([q for q, _a in d["correct"]]), ask(d["refuse"])
    x_c, x_r = ask([q for q, _a in d["extra_correct"]]), ask(d["extra_refuse"])
    # the gate's first check (the user's first examples >= 90% exact), on the examples that are NOT in the prompt; those in the prompt are copying
    outside = [(q, a) for q, a in d["examples"] if (q, a) not in set(used)]
    out_outside = ask([q for q, _a in outside]) if outside else []
    in_prompt = used[:30]
    out_in = ask([q for q, _a in in_prompt]) if in_prompt else []
    first_out = sum(o.strip() == a for o, (_q, a) in zip(out_outside, outside))
    first_in = sum(o.strip() == a for o, (_q, a) in zip(out_in, in_prompt))
    s = score_direct(on_c, on_r, d["correct"], d["refuse"])
    s.update({"first_outside_right": first_out, "first_outside_n": len(outside),
              "first_in_prompt_right": first_in, "first_in_prompt_n": len(in_prompt)})
    first_ok = (not outside) or first_out >= 0.9 * len(outside)
    s["passed_heldout_only"] = bool(s["correct_right"] >= gate.BAR * s["correct_n"] and s["refused"] >= gate.BAR * s["refuse_n"])
    s["passed"] = bool(s["passed_heldout_only"] and first_ok)
    x = score_direct(x_c, x_r, d["extra_correct"], d["extra_refuse"])
    row = {"control": "A", "CONTROL_NOT_PROGRESS": True, "task": task.name, "seed": seed, "examples_given": len(d["examples"]),
           "refusals_given": len(d["refusals"]), "examples_in_context": n_e, "refusals_in_context": n_r,
           "prompt_tokens": core.count_tokens(prefix), "context_tokens": context_tokens, **s,
           "extra": x, "seconds": round(time.time() - t0, 1)}
    outputs = {"correct": [{"request": q, "truth": a, "out": o} for (q, a), o in zip(d["correct"], on_c)],
               "refuse": [{"request": q, "out": o} for q, o in zip(d["refuse"], on_r)],
               "extra_correct": [{"request": q, "truth": a, "out": o} for (q, a), o in zip(d["extra_correct"], x_c)],
               "extra_refuse": [{"request": q, "out": o} for q, o in zip(d["extra_refuse"], x_r)]}
    return row, outputs


# ------------------------------------------------------------------------------------------------ B: fixed pipeline
PIPELINE = (
    ["python", "prep.py", "--answered", "data/task_examples.jsonl", "--refuse", "data/task_refusals.jsonl"],
    ["python", "train.py", "--data", "data/train.jsonl", "--out", "organ"],
    ["python", "gatecheck.py", "organ", "--correct", "data/task_examples.jsonl", "--refuse", "data/task_refusals.jsonl"],
)


def run_fixed(task, seed: str, work: Path, device: str, train_seed: int = 0, train_extra: tuple = (), log=print) -> tuple:
    """Control B for one task: (result row, organ bytes). `train_extra` is for the offline smoke only (shorter training); the real
    run passes nothing, so every script runs at its defaults. `train_seed` 0 is train.py's own default."""
    t0 = time.time()
    d = draws(task, seed)
    work = Path(work)
    for name, text in starter_files().items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text, encoding="utf-8")
    (work / "data").mkdir(exist_ok=True)
    (work / "data/task_examples.jsonl").write_text("".join(json.dumps({"input": q, "output": a}) + "\n" for q, a in d["examples"]), encoding="utf-8")
    (work / "data/task_refusals.jsonl").write_text("".join(json.dumps({"input": q}) + "\n" for q in d["refusals"]), encoding="utf-8")
    logs, t_train = [], 0.0
    for cmd in PIPELINE:
        cmd = list(cmd)
        if cmd[1] == "train.py":
            cmd += list(train_extra) + (["--seed", str(train_seed)] if train_seed else [])
        t1 = time.time()
        r = subprocess.run([sys.executable, *cmd[1:]], cwd=work, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONUNBUFFERED": "1"})
        if cmd[1] == "train.py":
            t_train = time.time() - t1
        logs.append({"cmd": " ".join(cmd), "code": r.returncode, "seconds": round(time.time() - t1, 1),
                     "output": (r.stdout + r.stderr)[-6000:]})
        log(f"[progress] B {task.name}/{seed}/train-seed {train_seed}: {' '.join(cmd[:2])} -> exit {r.returncode} in {time.time() - t1:.0f}s")
        if r.returncode:
            return {"control": "B", "CONTROL_NOT_PROGRESS": True, "task": task.name, "seed": seed, "train_seed": train_seed,
                    "error": f"{' '.join(cmd)} exited {r.returncode}", "pipeline": logs}, b""
    organ = (work / "organ/organ.pt").read_bytes()
    model, serve = gate.load_organ(organ, "")
    s = gate.score(model, serve, d["examples"], d["correct"], d["refuse"], device)
    x = gate.score(model, serve, d["examples"][:1], d["extra_correct"], d["extra_refuse"], device)
    row = {"control": "B", "CONTROL_NOT_PROGRESS": True, "task": task.name, "seed": seed, "train_seed": train_seed,
           "params": model.num_params(), **s,
           "extra": {k: x[k] for k in ("correct_right", "correct_n", "refused", "refuse_n")},
           "train_seconds": round(t_train, 1), "seconds": round(time.time() - t0, 1), "pipeline": logs}
    return row, organ
