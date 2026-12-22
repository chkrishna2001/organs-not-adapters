"""The gate hand-over: the parent loads the submitted organ as data, in its own `TinyLM`, and scores it on held-out requests
the sandbox never holds. No code from the sandbox runs here, and the held-out requests never enter the sandbox.

Passing needs all of (the [LOCKED] registration gate, unchanged, plus the served path, which can only make it stricter):
  * `check_registration_gate`: the user's first examples >= 90% exact, the held-out correct requests >= 80% exact;
  * served (refusal text and floor applied): held-out correct requests right >= 80%;
  * served: held-out must-refuse requests refused >= 80%.
The core gets these counts and nothing else. Every attempt draws new held-out requests and is recorded.
"""
from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, fields

import torch

from organism.core.frozen_core import Example
from organism.loop.gate import check_registration_gate
from organism.organs.model import TinyLM, TinyLMConfig
from organism.organs.sizing import count_params
from organism.organs.tokenizer import ByteTokenizer

N_CORRECT, N_REFUSE = 30, 30
BAR = 0.8
DEFAULT_REFUSAL = "REFUSE"
MAX_PARAMS_LOADABLE = 300_000_000     # what the parent will build to score it
MAX_ORGAN_BYTES = 1_500_000_000
MAX_ANSWER_TOKENS = 256      # the lifted answer length (organism/loop/limits.py)


class SubmissionError(RuntimeError):
    """The submission cannot be scored. No held-out request is used."""


def load_organ(organ_bytes: bytes, serve_text: str = "") -> tuple:
    try:
        ckpt = torch.load(io.BytesIO(organ_bytes), map_location="cpu", weights_only=True)
        cfg, state = dict(ckpt["config"]), ckpt["model_state_dict"]
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"organ.pt must be torch.save of {{'config': dict, 'model_state_dict': ...}}: {str(exc)[:300]}")
    known = {f.name for f in fields(TinyLMConfig)}
    if set(cfg) - known:
        raise SubmissionError(f"unknown config keys {sorted(set(cfg) - known)}; the gate builds the organ with the original tinylm.py")
    ints = ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "context_len", "n_recur")
    config = TinyLMConfig(**cfg)
    if not all(isinstance(getattr(config, k), int) and 0 < getattr(config, k) <= 100_000 for k in ints) \
            or config.vocab_size != 260 or config.context_len > 4096 or config.n_layers > 64 or config.n_recur > 16 \
            or config.d_model % config.n_heads or (config.d_model // config.n_heads) % 2:
        raise SubmissionError(f"config is not one the gate can build: {asdict(config)}")
    if count_params(config) > MAX_PARAMS_LOADABLE:
        raise SubmissionError(f"organ has {count_params(config):,} parameters; the gate can score at most {MAX_PARAMS_LOADABLE:,}")
    try:
        model = TinyLM(config)
        model.load_state_dict(state)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"the weights do not fit the original tinylm.py built from your config: {str(exc)[:300]}")
    serve = {"refusal_text": DEFAULT_REFUSAL, "floor": None}
    if serve_text.strip():
        try:
            d = json.loads(serve_text)
            text, floor = d.get("refusal_text", DEFAULT_REFUSAL), d.get("floor")
            assert isinstance(text, str) and text.strip()
            assert floor is None or (isinstance(floor, (int, float)) and math.isfinite(floor))
        except Exception:  # noqa: BLE001
            raise SubmissionError('serve.json must be {"refusal_text": <non-empty text>, "floor": <number or null>}')
        serve = {"refusal_text": text, "floor": floor}
    model.eval()
    return model, serve


@torch.no_grad()
def answer(model: TinyLM, query: str, device: str) -> tuple:
    """(greedy answer, mean log probability of its tokens)."""
    tok = ByteTokenizer()
    ids = torch.tensor([tok.encode_prompt(query)], dtype=torch.long, device=device)
    n, logps = ids.shape[1], []
    for _ in range(MAX_ANSWER_TOKENS):
        logits, _ = model(ids[:, -model.config.context_len:])
        logp = logits[0, -1].float().log_softmax(-1)
        next_id = int(logp.argmax())
        logps.append(float(logp[next_id]))
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
        if next_id == tok.eos_id:
            break
    out = ids[0, n:].tolist()
    if tok.eos_id in out:
        out = out[:out.index(tok.eos_id)]
    return tok.decode(out), sum(logps) / max(len(logps), 1)


def served(model: TinyLM, serve: dict, query: str, device: str) -> tuple:
    """(answer or None when refused, raw answer)."""
    raw, logp = answer(model, query, device)
    return (None if is_refused(serve, raw, logp) else raw), raw


def is_refused(serve: dict, raw: str, logp: float) -> bool:
    return raw.strip() == serve["refusal_text"].strip() or (serve["floor"] is not None and logp < serve["floor"])


def score(model: TinyLM, serve: dict, first_examples: list, correct: list, refuse: list, device: str) -> dict:
    model.to(device)
    tok = ByteTokenizer()
    reg = check_registration_gate(model, tok, [Example(q, a) for q, a in first_examples],
                                  [Example(q, a) for q, a in correct], device)
    right = sum(served(model, serve, q, device)[0] == a for q, a in correct)
    refused = sum(served(model, serve, q, device)[0] is None for q in refuse)
    out = {"first_right": round(reg.seed_accuracy * len(first_examples)), "first_n": len(first_examples),
           "correct_right": right, "correct_n": len(correct), "refused": refused, "refuse_n": len(refuse),
           "registration_gate_passed": reg.passed}
    out["passed"] = bool(reg.passed and right >= BAR * len(correct) and refused >= BAR * len(refuse))
    return out


def line(s: dict) -> str:
    return (f"user's first examples exact: {s['first_right']}/{s['first_n']} (needs 90%); held-out correct requests answered "
            f"right: {s['correct_right']}/{s['correct_n']} (needs {math.ceil(BAR * s['correct_n'])}); held-out must-refuse "
            f"requests refused: {s['refused']}/{s['refuse_n']} (needs {math.ceil(BAR * s['refuse_n'])}). "
            + ("PASSED." if s["passed"] else "NOT PASSED."))
