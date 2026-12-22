"""Ep102: an organ whose answer signal is fixed, unfitted and readable.

The Ep96-101 confidence was sigmoid(a * mean_logprob + b) with a and b fitted on the pool's validation split. With
nearly every fit target right the slope went to zero (or below), so right and wrong answers differed in the 6th decimal
or the order reversed. Here the signal is -log10 of the mean doubt (the mean negative log-probability of the produced
characters), computed in double precision: higher is always surer, nothing is fitted, and it is stored unrounded.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from organism.organs.organ import ConfidenceCalibration, Organ

MIN_DOUBT = 1e-12  # so the signal is at most 12


def signal_from_logprobs(logprobs: list[float]) -> float:
    if not logprobs:
        return -100.0
    doubt = -sum(logprobs) / len(logprobs)
    return -math.log10(max(doubt, MIN_DOUBT))


class DoubtOrgan(Organ):
    """`confidence()` is the signal above; answers are the same greedy answers as `Organ`'s. The calibration stored on
    a card is ignored."""

    @torch.no_grad()
    def _generate_with_logprobs(self, query: str, max_new_tokens: int = 256) -> tuple[str, list[float]]:
        prompt_ids = self.tokenizer.encode_prompt(query)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        logprobs: list[float] = []
        for _ in range(max_new_tokens):
            logits, _ = self.model(input_ids[:, -self.model.config.context_len:])
            next_logits = logits[:, -1, :]
            next_id = next_logits.argmax(dim=-1, keepdim=True)
            log_probs = F.log_softmax(next_logits.double(), dim=-1)
            logprobs.append(log_probs[0, next_id.item()].item())
            input_ids = torch.cat([input_ids, next_id], dim=-1)
            if next_id.item() == self.tokenizer.eos_id:
                break
        generated = input_ids[0, len(prompt_ids):].tolist()
        if self.tokenizer.eos_id in generated:
            generated = generated[:generated.index(self.tokenizer.eos_id)]
        return self.tokenizer.decode(generated), logprobs

    def confidence(self, query: str, max_new_tokens: int = 256) -> float:
        return signal_from_logprobs(self._generate_with_logprobs(query, max_new_tokens)[1])


def no_calibration(organ, val_pairs) -> ConfidenceCalibration:
    """In the place of calibrate_confidence: nothing is fitted."""
    return ConfidenceCalibration()
