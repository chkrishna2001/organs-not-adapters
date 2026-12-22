"""Organ wrapper: load a trained TinyLM checkpoint, generate answers, and
compute a calibrated confidence score. See ORGANISM-SPEC.md section 5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from organism.organs.model import TinyLM, TinyLMConfig
from organism.organs.tokenizer import ByteTokenizer


@dataclass
class ConfidenceCalibration:
    """sigmoid(a * mean_logprob + b), fit on val data at registration time and
    stored in the capability card (ORGANISM-SPEC.md section 6)."""

    a: float = 1.0
    b: float = 0.0

    def apply(self, mean_logprob: float) -> float:
        return 1.0 / (1.0 + math.exp(-(self.a * mean_logprob + self.b)))

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "ConfidenceCalibration":
        return cls(a=d["a"], b=d["b"])


class Organ:
    """Loads a trained TinyLM checkpoint. `generate()` answers a query;
    `confidence()` estimates how trustworthy that answer is -- out-of-distribution
    queries should produce a visibly flat (low-confidence) distribution at this
    scale, which is the second gap signal alongside routing (ORGANISM-SPEC.md
    section 5)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        calibration: Optional[ConfidenceCalibration] = None,
        device: str = "cpu",
    ):
        ckpt = torch.load(checkpoint_path, map_location=device)
        config = TinyLMConfig(**ckpt["config"])
        self.model = TinyLM(config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.tokenizer = ByteTokenizer()
        self.device = device
        self.calibration = calibration or ConfidenceCalibration()

    @torch.no_grad()
    def _generate_with_logprobs(
        self, query: str, max_new_tokens: int = 256
    ) -> tuple[str, list[float]]:
        prompt_ids = self.tokenizer.encode_prompt(query)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        logprobs: list[float] = []

        for _ in range(max_new_tokens):
            context = input_ids[:, -self.model.config.context_len :]
            logits, _ = self.model(context)
            next_logits = logits[:, -1, :]
            log_probs = F.log_softmax(next_logits, dim=-1)
            next_id = next_logits.argmax(dim=-1, keepdim=True)
            logprobs.append(log_probs[0, next_id.item()].item())
            input_ids = torch.cat([input_ids, next_id], dim=-1)
            if next_id.item() == self.tokenizer.eos_id:
                break

        generated = input_ids[0, len(prompt_ids) :].tolist()
        if self.tokenizer.eos_id in generated:
            eos_pos = generated.index(self.tokenizer.eos_id)
            generated = generated[:eos_pos]
            logprobs = logprobs[: eos_pos + 1]  # include the EOS decision itself
        answer = self.tokenizer.decode(generated)
        return answer, logprobs

    def generate(self, query: str, max_new_tokens: int = 256) -> str:
        answer, _ = self._generate_with_logprobs(query, max_new_tokens)
        return answer

    def confidence(self, query: str, max_new_tokens: int = 256) -> float:
        _, logprobs = self._generate_with_logprobs(query, max_new_tokens)
        if not logprobs:
            return 0.0
        mean_logprob = sum(logprobs) / len(logprobs)
        return self.calibration.apply(mean_logprob)


def calibrate_confidence(
    organ: Organ,
    val_pairs: list[tuple[str, str]],
    epochs: int = 300,
    lr: float = 0.1,
    weight_decay: float = 1e-2,
) -> ConfidenceCalibration:
    """Fit sigmoid(a*mean_logprob + b) to predict exact-match correctness on
    val_pairs via 1D logistic regression. weight_decay keeps a/b bounded when
    val accuracy is near 0% or 100% (a degenerate/constant target)."""
    xs, ys = [], []
    for query, answer in val_pairs:
        pred, logprobs = organ._generate_with_logprobs(query)
        mean_logprob = sum(logprobs) / len(logprobs) if logprobs else -10.0
        xs.append(mean_logprob)
        ys.append(1.0 if pred == answer else 0.0)

    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.float32)
    a = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([a, b], lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        optimizer.zero_grad()
        logits = a * x + b
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        optimizer.step()

    return ConfidenceCalibration(a=a.item(), b=b.item())
