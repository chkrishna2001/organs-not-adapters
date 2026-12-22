"""Ep99 (pre-registered in ep99_unseen_tasks_prereg_DRAFT.md): the core chooses any organ size within the [LOCKED]
bounds and may first measure what a size costs on this machine. Code measures, parses strictly and executes; it offers no
menu, prefers no size and substitutes nothing.
"""
from __future__ import annotations

import math
import re
import time
from typing import Callable, Optional

import torch

from organism.core import prompts
from organism.loop.core_decided import HARD_MAX_EPOCHS, NoDecision
from organism.loop.reask import REJECTED_TEMPLATE, SHOWN_REPLY_CHARS
from organism.loop.session_log import maybe_log
from organism.organs.model import TinyLM
from organism.organs.sizing import MAX_PARAMS, MIN_PARAMS, config_for_params
from organism.organs.tokenizer import IGNORE_INDEX

MAX_COST_PROBES = 4
MAX_NOTICES = 2  # Ep100: unusable replies while measuring, after which only SIZE is offered
SIZE_TOKENS = 16
PROBE_BATCH = 64
PROBE_STEPS = 5
_LINE_RE = re.compile(r"(COST|SIZE)[ :=]+([0-9][0-9,_]*)\.?")


def parse_size_line(raw: str) -> Optional[tuple[str, int]]:
    """("COST" or "SIZE", parameters) for exactly one such line with a size inside the bounds, else None."""
    m = _LINE_RE.fullmatch(raw.strip())
    if not m:
        return None
    n = int(m.group(2).replace(",", "").replace("_", ""))
    return (m.group(1), n) if MIN_PARAMS <= n <= MAX_PARAMS else None


def measure_cost(size: int, device: str, seq_len: int) -> dict:
    """Timed training steps of an organ of this size at batch size PROBE_BATCH on random bytes."""
    cuda = str(device).startswith("cuda")
    out: dict = {"asked": size, "batch": PROBE_BATCH, "seq_len": seq_len, "fits": True}
    model = optimizer = None
    try:
        torch.manual_seed(0)
        model = TinyLM(config_for_params(size))
        out["params"] = model.num_params()
        out["checkpoint_mb"] = round(out["params"] * 4 / 1e6, 1)
        model.to(device)
        model.train()
        if cuda:
            torch.cuda.empty_cache()
            out["free_mb"] = round(torch.cuda.mem_get_info()[0] / 1e6)
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        ids = torch.randint(0, 256, (PROBE_BATCH, seq_len), device=device)
        labels = ids.clone()
        labels[:, : seq_len // 2] = IGNORE_INDEX
        t = 0.0
        for step in range(PROBE_STEPS + 1):
            if step == 1:  # the first step warms up and is not timed
                if cuda:
                    torch.cuda.synchronize()
                t = time.time()
            _, loss = model(ids, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if cuda:
            torch.cuda.synchronize()
            out["peak_mb"] = round((torch.cuda.max_memory_allocated() - base) / 1e6
                                   + out["params"] * 4 / 1e6)
        out["step_seconds"] = (time.time() - t) / PROBE_STEPS
    except torch.cuda.OutOfMemoryError:
        out["fits"] = False
    finally:
        model = optimizer = None
        if cuda:
            torch.cuda.empty_cache()
    return out


def cost_line(c: dict, pool: int) -> str:
    head = f"asked {c['asked']:,} parameters -> built {c.get('params', c['asked']):,} parameters"
    if not c["fits"]:
        return f"{head}: does not fit in the free GPU memory at batch size {c['batch']}"
    per_epoch = max(1, math.ceil(pool / c["batch"])) * c["step_seconds"]
    line = (f"{head}: one training step at batch size {c['batch']} takes {c['step_seconds'] * 1000:.1f} ms; one epoch "
            f"over the current {pool} training examples about {per_epoch:.1f} s; {HARD_MAX_EPOCHS} epochs about "
            f"{per_epoch * HARD_MAX_EPOCHS / 60:.1f} minutes")
    if "peak_mb" in c:
        line += f"; GPU memory used {c['peak_mb']} MB of {c['free_mb']} MB free"
    return f"{line}; checkpoint {c['checkpoint_mb']} MB"


def _why_unusable(parsed, left: int, measured: set, exclude: Optional[int]) -> Optional[str]:
    if parsed is None:
        return f"it is not one line of the required form with a size from {MIN_PARAMS} to {MAX_PARAMS}"
    word, n = parsed
    if word == "SIZE":
        return f"the size must differ from the current size, {exclude:,}" if n == exclude else None
    if left <= 0:
        return "no further measurement is available"
    return f"{n:,} is already measured and its result is listed" if n in measured else None


def make_size_fn(device: str, records: list, probe_fn: Callable[[int, str, int], dict] = measure_cost,
                 max_probes: int = MAX_COST_PROBES) -> Callable:
    """A `size_fn` for run_core_decided_acquisition (same arguments as core_decided.choose_size). `records` receives one
    entry per size decision: the measurements asked for and the choice.

    With `run.attempts` > 1 (Ep100) the prompt offers only what can be done: COST while a measurement is left, only SIZE
    afterwards. An unusable reply (also a repeated measurement) is returned with the reason; after MAX_NOTICES of them
    only SIZE is offered, and the core then has `run.attempts` replies. No size is ever suggested or substituted."""

    def choose_reasked(core, run, logger, round_number: int, exclude, record: dict, seq_len: int, pool: int) -> int:
        notices, failures, last = 0, 0, ""
        while True:
            measured_sizes = {c["asked"] for c in record["costs"]}
            left = max_probes - len(record["costs"]) if notices < MAX_NOTICES else 0
            must = "" if exclude is None else f" The size must differ from the current size, {exclude:,}."
            measured = "\n".join(cost_line(c, pool) for c in record["costs"]) or "none"
            evidence = run.evidence(exclude)
            prompt = (prompts.render_size_tool_prompt(MIN_PARAMS, MAX_PARAMS, left, must, evidence, measured) if left
                      else prompts.render_size_only_prompt(MIN_PARAMS, MAX_PARAMS, must, evidence, measured))
            sent = prompt
            if last:
                sent = REJECTED_TEMPLATE.format(prompt=prompt, raw=record["raw"][-1][:SHOWN_REPLY_CHARS], why=last)
            raw = core.generate(sent, temperature=0.0, max_new_tokens=SIZE_TOKENS)
            record["raw"].append(raw)
            parsed = parse_size_line(raw)
            why = _why_unusable(parsed, left, measured_sizes, exclude)
            maybe_log(logger, "core_decision", kind="organ_size" if why is None and parsed[0] == "SIZE" else "size_cost",
                      round=round_number, prompt=sent, raw_output=raw, parsed=parsed,
                      choice=None if why else parsed[1], consumed=why is None, rejected_why=why, low=MIN_PARAMS,
                      high=MAX_PARAMS)
            if why is None:
                last = ""
                if parsed[0] == "SIZE":
                    record["chosen"] = parsed[1]
                    return parsed[1]
                record["costs"].append(probe_fn(parsed[1], device, seq_len))
                continue
            record.setdefault("rejected", []).append({"raw": raw, "why": why})
            last = why
            if left:
                notices += 1
                continue
            failures += 1
            if failures >= run.attempts:
                raise NoDecision("organ_size", raw)

    def choose(core, run, logger, round_number: int, exclude: Optional[int] = None) -> int:
        examples = run.state.seeds + run.state.pool
        # one byte per character plus the start, separator and end tokens, capped at the organ's context length
        longest = max(len(e.query.encode("utf-8")) + len(e.answer.encode("utf-8")) + 3 for e in examples)
        seq_len = min(256, longest)
        pool = len(run.state.pool)
        record = {"round": round_number, "exclude": exclude, "costs": [], "chosen": None, "raw": []}
        records.append(record)
        if run.attempts > 1:
            return choose_reasked(core, run, logger, round_number, exclude, record, seq_len, pool)
        while True:
            left = MAX_COST_PROBES - len(record["costs"])
            must = "" if exclude is None else f" The size must differ from the current size, {exclude:,}."
            measured = "\n".join(cost_line(c, pool) for c in record["costs"]) or "none"
            prompt = prompts.render_size_tool_prompt(MIN_PARAMS, MAX_PARAMS, left, must, run.evidence(exclude), measured)
            raw = core.generate(prompt, temperature=0.0, max_new_tokens=SIZE_TOKENS)
            record["raw"].append(raw)
            parsed = parse_size_line(raw)
            ok = parsed is not None and (parsed[0] == "SIZE" or left > 0)
            ok = ok and not (parsed[0] == "SIZE" and parsed[1] == exclude)
            maybe_log(logger, "core_decision", kind="organ_size" if ok and parsed[0] == "SIZE" else "size_cost",
                      round=round_number, prompt=prompt, raw_output=raw, parsed=parsed,
                      choice=parsed[1] if ok else None, consumed=ok, low=MIN_PARAMS, high=MAX_PARAMS)
            if not ok:
                raise NoDecision("organ_size", raw)
            if parsed[0] == "SIZE":
                record["chosen"] = parsed[1]
                return parsed[1]
            record["costs"].append(probe_fn(parsed[1], device, seq_len))

    return choose
