"""Development phase before Ep105, 2026-12-04: the chains of the 7B replay (part A,
repeats 0-5) on one stronger open model. Inference only; never evidence; nothing is trained or recorded back.

The screens are the 7B's: the tool states take the standard judgement of every test answer from the recorded Ep103/Ep104
files, so the new model is never asked to judge. `check` proves it without a model: every stored 7B chain is run again with
its stored replies and every prompt must come out as the 7B was sent it.

    python scripts/dev105_compare.py check --recorded <dir with ep103/ ep104/> --replay7b <replay.json>
    python scripts/dev105_compare.py run --recorded <dir> --replay7b <replay.json> --out <dir> --deadline <epoch s>

Reading rules: docs/analysis/phase3-remediation-experiments/dev_phase_before_ep105.md, "Stronger model comparison".
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import dev105_replay as r  # noqa: E402
from organism.core.frozen_core import FrozenCore  # noqa: E402
from organism.loop import core_owned as co  # noqa: E402
from organism.loop.decide import REASON_REQUEST  # noqa: E402

MODELS = ("Qwen/Qwen2.5-32B-Instruct-AWQ", "Qwen/Qwen2.5-14B-Instruct-AWQ")  # the second only if the first does not fit
REPEATS = range(6)               # 0 greedy, 1-5 sampled: the repeats the 7B completed
MAX_MODEL_LEN = 16_384           # as the 7B run
GPU_MEMORY_UTILIZATION = 0.85    # the 7B ran at 0.75; the rest of each GPU is for organ training
FIT_PARAMS, FIT_SEQ = 20_000_000, 64  # the largest organ; a sequence about as long as the recorded tasks'
FIT_BATCH, MAX_BATCH = 64, 256        # the size tool's own probe decides the fit; the largest batch is also reported
BLOCKS = ((0, 1, 2), (3, 4, 5))
NO_FIT = 3                       # exit code: the model could not be used, nothing was asked of it
CONTROLS = {"ep104:240:ferry_booking", "ep104:241:lamp_timer"}
CHAT_FRAME = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\nX<|im_end|>\n<|im_start|>assistant\n")  # the 7B's, as logged in the end-to-end run


class NoJudgeCore(r.ChainCore):
    """A chain's core that keeps every reasoning prompt whole and refuses to judge: every judgement is the recorded one."""

    def generate(self, prompt: str, temperature: float = 0.0, max_new_tokens: int = 256) -> str:
        if prompt.startswith("You are a strict verifier"):
            self.verify("", "", {})
        out = super().generate(prompt, temperature, max_new_tokens)
        if REASON_REQUEST in prompt:
            self.log[-1]["prompt"] = prompt
        return out

    def verify(self, query: str, answer: str, card: dict) -> bool:
        raise RuntimeError("a judgement was asked of the model; the screens must use the recorded ones")


def recorded_verdicts(skill: str, stage: dict) -> dict:
    """The recorded standard judgement of every test answer, rebuilt from check 1's complete lists of wrong outcomes."""
    cs, first = stage["check"]["check_set"], stage["check"]["checks"][0]
    m = first["measure"]
    assert first["kind"] == "standard" and not m["program_errors"] and not m["rejected_right_by_floor"]
    assert len(m["wrongly_rejected"]) == m["n_right"] - m["accepted_right"]
    assert len(m["wrongly_accepted"]) == m["n_wrong"] - m["rejected_wrong"]
    assert len(m.get("accepted_requests", [])) == m.get("n_refuse", 0) - m.get("refused", 0)
    assert (m["n_right"], m["n_wrong"], m.get("n_refuse", 0)) == (len(cs["right"]), len(cs["wrong"]),
                                                                 len(cs.get("refuse", [])))
    rejected = {(x[0], x[1]) for x in m["wrongly_rejected"]}
    served = {(x[0], x[1]) for x in m["wrongly_accepted"] + m.get("accepted_requests", [])}
    out = {}
    for i, x in enumerate(co._cases(cs)):
        pair = (x["query"], x["answer"])
        out[(1, *pair)] = (pair not in rejected if i < len(cs["right"]) else pair in served, None)
    return out


def load_states(recorded: Path) -> dict:
    results = {ep: r.load_results(recorded / ep / "evidence") for ep in ("ep103", "ep104")}
    out = {}
    for key in r.CHAIN_STATES:
        stage = r.stage_of(results[key[0]], key[1], key[2])
        out[key] = (stage, recorded_verdicts(key[2], stage))
    return out


# ------------------------------------------------------------------ the 7B's own chains, run again without a model
class _Stored:
    """Stands where the batcher stands: answers each call with the 7B's stored reply and keeps the prompt."""

    def __init__(self, replies: list):
        self.core, self.replies, self.sent = _Text(), list(replies), []

    def ask(self, prompt, temperature, max_new_tokens, seed):
        self.sent.append(prompt)
        return self.replies[len(self.sent) - 1]


class _Text:
    _render_seed_block = staticmethod(FrozenCore._render_seed_block)
    _render_card = staticmethod(FrozenCore._render_card)
    _extract_code_block = staticmethod(FrozenCore._extract_code_block)


def reproduce(states: dict, replay7b: dict) -> dict:
    """{"chains": n, "prompts": n, "whole": n compared character for character, "differences": [...], "rebuilt": [...]}"""
    r.ChainCore, plain = NoJudgeCore, r.ChainCore
    try:
        report = {"chains": 0, "prompts": 0, "whole": 0, "differences": [], "rebuilt": []}
        for old in replay7b["chains"]:
            ep, id_, skill = old["state"].split(":")
            key = (ep, int(id_), skill)
            stored = _Stored([c["out"] for c in old["calls"]])
            got: list = []
            r.run_chain(stored, key, *states[key], old["repeat"], got)
            new = got[0]
            where = f"{old['state']} repeat {old['repeat']}"
            report["chains"] += 1
            report["rebuilt"].append(new)
            if "error" in new or len(new["calls"]) != len(old["calls"]):
                report["differences"].append(f"{where}: {new.get('error')} {len(new['calls'])} of "
                                             f"{len(old['calls'])} calls")
                continue
            for i, (a, b) in enumerate(zip(old["calls"], new["calls"])):
                sent = stored.sent[i]
                report["prompts"] += 1
                report["whole"] += "prompt" in a
                if len(sent) != a["chars"] or a.get("prompt", sent) != sent \
                        or not sent.split(r._THEN)[0].endswith(a["prompt_head"]):
                    report["differences"].append(f"{where}: call {i} differs")
            for word in ("first", "final", "settings_meeting_both"):
                if new.get(word) != old.get(word):
                    report["differences"].append(f"{where}: {word} {new.get(word)} was {old.get(word)}")
        return report
    finally:
        r.ChainCore = plain


# ------------------------------------------------------------------ counts
def coarse_picks(chain: dict) -> list[str]:
    """For every coarse-list choice of a chain: whether the shown rows next to the pick include one meeting both."""
    out = []
    calls = chain["calls"]
    for i, c in enumerate(calls[:-1]):
        base = c.get("prompt", "").split(r._THEN)[0]
        if not c["reasoning_call"] or "in order of floor (the first has no floor" not in base:
            continue
        raw = calls[i + 1]["out"].strip()
        out.append(r.judge_verbatim(base, int(raw))["outcome"] if raw.isdigit() else "unreadable")
    return out


def counts(chains: list) -> dict:
    out: dict = {"states": {}}
    for c in chains:
        s = out["states"].setdefault(c["state"], {"chains": 0, "errors": 0, "first": 0, "final": 0, "unreadable": 0,
                                                  "other_action": 0, "first_coarse": [], "coarse": []})
        if "error" in c:
            s["errors"] += 1
            continue
        s["chains"] += 1
        s["first"] += bool(c["first"] and c["first"]["meets"])
        s["final"] += bool(c["final"] and c["final"]["meets"])
        s["unreadable"] += str(c["final"]["choice"]).startswith("unreadable")
        s["other_action"] += str(c["final"]["choice"]).startswith("other action")
        picks = coarse_picks(c)
        s["first_coarse"] += picks[:1]
        s["coarse"] += picks
    mine = [v for k, v in out["states"].items() if k not in CONTROLS]
    total = {w: sum(v[w] for v in mine) for w in ("chains", "errors", "first", "final", "unreadable", "other_action")}
    for word in ("first_coarse", "coarse"):
        every = [x for v in mine for x in v[word]]
        total[word] = {"in_band": sum("with a meeting row" in x for x in every), "of": len(every)}
    total["missing"] = 6 * len(REPEATS) - total["chains"]
    out["with_passing_setting"] = total
    out["reading"] = reading(total)
    return out


def reading(total: dict) -> str:
    """The pre-written reading of the 36 chains where a passing setting existed."""
    if total["unreadable"] > 6:
        return "unresolved: more than 6 chains ended unreadable"
    if total["final"] >= 30:
        return "the 7B is a main limit"
    if total["final"] + total["missing"] <= 22:
        return "our interface is a main limit"
    return "unresolved"


# ------------------------------------------------------------------ the run on the model
class OneBatch(r.Batcher):
    """The replay's batcher, but each round goes to the model as one batch with the parameters per request, requests of
    the same screen next to each other. Prompts, seeds and sampling are unchanged. A larger model leaves little KV cache:
    neighbours share their common beginning, and greedy and sampled calls no longer wait for each other."""

    def run(self, jobs: list, report_every: float = 0.0) -> None:
        def wrap(job):
            try:
                job()
            finally:
                with self.cond:
                    self.active -= 1
                    self.cond.notify_all()

        with self.cond:
            self.active = len(jobs)
        threads = [threading.Thread(target=wrap, args=(job,), daemon=True) for job in jobs]
        for t in threads:
            t.start()
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.active == 0 or len(self.pending) >= self.active, timeout=2.0)
                batch, self.pending = self.pending, []
                left = self.active
            if not batch and left == 0:
                break
            if not batch:
                continue
            t0 = time.time()
            batch.sort(key=lambda x: x["prompt"])
            try:
                outs = one_batch(self.core, batch)
            except Exception as exc:  # noqa: BLE001
                outs = [exc] * len(batch)
            with self.cond:
                for x, o in zip(batch, outs):
                    x["out"] = o
                self.cond.notify_all()
            self.calls += len(batch)
            r.say(f"round of {len(batch)} calls took {time.time() - t0:.0f}s; {self.calls} calls so far, "
                  f"{left} chains running")
        for t in threads:
            t.join()


def one_batch(core, batch: list) -> list:
    """Sampling per request exactly as dev105_replay.send and the core's own greedy call set it."""
    if getattr(core, "llm", None) is None:  # the offline stand-in
        return [r.send(core, [x["prompt"]], x["t"], x["m"], [x["seed"]])[0] for x in batch]
    from vllm import SamplingParams

    common = {"repetition_penalty": core._repetition_penalty}
    params = [SamplingParams(temperature=x["t"], top_p=core._top_p, top_k=core._top_k, max_tokens=x["m"],
                             seed=x["seed"], **common) if x["t"] > 0
              else SamplingParams(temperature=0.0, max_tokens=x["m"], **common) for x in batch]
    texts = [core.tokenizer.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False,
                                                add_generation_prompt=True) for x in batch]
    return [o.outputs[0].text.strip() for o in core.llm.generate(texts, params, use_tqdm=False)]
def run_chains(core, states: dict, out: Path, deadline: float, res: dict) -> None:
    r.ChainCore = NoJudgeCore
    batcher = OneBatch(core)
    lock = threading.Lock()
    res["chains"] = []

    def save():
        res["counts"] = counts(res["chains"])
        (out / "compare.json").write_text(json.dumps(res), encoding="utf-8")
        (out / "counts.json").write_text(json.dumps(res["counts"], indent=1), encoding="utf-8")

    def job(key, k):
        got: list = []
        r.run_chain(batcher, key, *states[key], k, got)
        with lock:
            res["chains"].append(got[0])
            save()  # every finished chain is kept, whatever cuts the run later
        r.say(f"chain {got[0]['state']} repeat {k}: first {got[0]['first']} final {got[0]['final']}")

    for block in BLOCKS:
        if time.time() > deadline:
            res["cut"] = f"stopped before repeats {block} (time)"
            r.say(res["cut"])
            break
        t0 = time.time()
        batcher.run([lambda key=key, k=k: job(key, k) for k in block for key in r.CHAIN_STATES])
        save()
        r.say(f"repeats {block} done in {time.time() - t0:.0f}s: {json.dumps(res['counts']['with_passing_setting'])}")
        for c in res["chains"]:
            if c["repeat"] == 0 and 0 in block:
                for call in c["calls"]:
                    r.say(f"  {c['state']} {'reasoning' if call['reasoning_call'] else 'reply'}: {call['out']}")
    save()


def load_model(name: str):
    from organism.core.core_config import CoreConfig, check_files, snapshot_dir
    from organism.core.vllm_core import VLLMFrozenCore

    cfg = CoreConfig(key="compare", model_name=name, dtype="float16", device_map=None, safetensors_sha256={},
                     backend="vllm", parallel_batches=8)
    snap = snapshot_dir(name)
    r.say(f"downloaded {name} to {snap.name}")
    hashes = check_files(cfg, snap, "before run")
    core = VLLMFrozenCore(cfg, str(snap), parallel_batches=8, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                          max_model_len=MAX_MODEL_LEN)
    return core, cfg, snap, hashes


def organ_fit() -> dict:
    """Training steps of the largest organ on the GPU the core now occupies: at the size tool's batch (decides the fit)
    and at the largest batch (reported)."""
    import torch

    from organism.loop import size_tool

    free = [round(torch.cuda.mem_get_info(i)[0] / 1e6) for i in range(torch.cuda.device_count())]
    got = size_tool.measure_cost(FIT_PARAMS, "cuda", FIT_SEQ)
    size_tool.PROBE_BATCH, usual = MAX_BATCH, size_tool.PROBE_BATCH
    largest = size_tool.measure_cost(FIT_PARAMS, "cuda", FIT_SEQ)
    size_tool.PROBE_BATCH = usual
    assert usual == FIT_BATCH
    return {"free_mb_per_gpu": free, **got, "at_largest_batch": largest}


def run_one(name: str, recorded: Path, replay7b: Path, out: Path, deadline: float) -> int:
    from organism.core.core_config import safetensors_hashes

    out.mkdir(parents=True, exist_ok=True)
    states = load_states(recorded)
    res: dict = {"model": name, "max_model_len": MAX_MODEL_LEN, "gpu_memory_utilization": GPU_MEMORY_UTILIZATION}
    try:
        core, _cfg, snap, hashes = load_model(name)
        res["safetensors_sha256"] = hashes
        frame = core.tokenizer.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False,
                                                   add_generation_prompt=True)
        res["chat_template_same"] = frame == CHAT_FRAME
        res["sampling"] = {"top_p": core._top_p, "top_k": core._top_k, "repetition_penalty": core._repetition_penalty}
        res["organ_fit"] = organ_fit()
        r.say(f"loaded {name}; chat template same: {res['chat_template_same']}; sampling {res['sampling']}; "
              f"organ fit {res['organ_fit']}")
        assert res["chat_template_same"], repr(frame)
        assert res["sampling"] == {"top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}
        if not res["organ_fit"]["fits"]:
            raise MemoryError("the largest organ does not train beside the core")
    except Exception as exc:  # noqa: BLE001
        res["no_fit"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
        (out / f"no_fit_{name.split('/')[-1]}.json").write_text(json.dumps(res), encoding="utf-8")
        r.say(f"{name} cannot be used: {exc!r}")
        return NO_FIT
    run_chains(core, states, out, deadline, res)
    res["weights_unchanged"] = safetensors_hashes(snap) == hashes
    res["finished_at"] = time.time()
    (out / "compare.json").write_text(json.dumps(res), encoding="utf-8")
    r.say(f"counts {json.dumps(res['counts'])}")
    r.say(f"weights unchanged: {res['weights_unchanged']}")
    return 0


def check(recorded: Path, replay7b: Path) -> dict:
    states = load_states(recorded)
    old = json.loads(replay7b.read_text(encoding="utf-8"))
    rep = reproduce(states, old)
    seen = {c["state"] for c in old["chains"] if c["calls"] and "prompt" in c["calls"][0]}
    rep["first_screens_compared"] = len(seen)
    rep["counts_7b"] = counts(rep.pop("rebuilt"))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("check", "run", "one"))
    ap.add_argument("--recorded", type=Path, required=True)
    ap.add_argument("--replay7b", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    if args.what == "one":
        return run_one(args.model, args.recorded, args.replay7b, args.out, args.deadline)
    rep = check(args.recorded, args.replay7b)
    r.say("screen check " + json.dumps(rep))
    ok = not rep["differences"] and rep["chains"] == 48 and rep["first_screens_compared"] == len(r.CHAIN_STATES)
    if args.what == "check" or not ok:
        return 0 if ok else 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "screen_check.json").write_text(json.dumps(rep), encoding="utf-8")
    for name in MODELS:  # each in its own process, so a failed load frees the GPUs
        code = subprocess.run([sys.executable, "-u", __file__, "one", "--model", name, "--recorded", str(args.recorded),
                               "--replay7b", str(args.replay7b), "--out", str(args.out),
                               "--deadline", str(args.deadline)]).returncode
        if code != NO_FIT:
            return code
    return NO_FIT


if __name__ == "__main__":
    sys.exit(main())
