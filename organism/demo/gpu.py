"""Which core the demo loads on which GPU. Plain data and arithmetic: no torch, so it can be tested anywhere.

`tested` says what has actually been run, and nothing else. `share` is vLLM's fraction of the GPU: the rest is left for the
organ training, which runs beside the core.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    key: str            # an entry of known_cores in organism/configs/core.yaml
    label: str          # what the page calls it
    min_gb: float       # the smallest GPU it is offered on (nvidia-smi's MiB / 1024)
    share: float        # vLLM gpu_memory_utilization; 0 = keep the value in core.yaml
    download_gb: float  # about, for the person waiting
    tested: str


CHOICES = (
    Choice("qwen2.5-7b-awq", "Qwen2.5-7B-Instruct (4-bit AWQ)", 14, 0, 5.5,
           "Run on a Kaggle T4, not on Colab. Other GPUs untested."),
    Choice("qwen2.5-14b-awq", "Qwen2.5-14B-Instruct (4-bit AWQ)", 21, 0.65, 9,
           "Untested in this demo."),
    Choice("qwen2.5-7b", "Qwen2.5-7B-Instruct (fp16, the paper's core)", 21, 0.75, 15,
           "Untested in this demo on one GPU (the paper ran it on two T4s, without this page)."),
    Choice("llama-3.3-70b-awq", "Llama 3.3 70B Instruct (4-bit AWQ, casperhansen copy)", 75, 0.70, 40,
           "Run only on a Modal A100-80GB, served separately. Loading it inside this notebook is untested."),
)
BY_KEY = {c.key: c for c in CHOICES}
DEFAULT_KEY = CHOICES[0].key


def automatic(gb: float) -> str:
    """The core "auto" picks for a GPU of this size. Above the T4 row every pick is untested."""
    if gb >= BY_KEY["llama-3.3-70b-awq"].min_gb:
        return "llama-3.3-70b-awq"
    if gb >= BY_KEY["qwen2.5-14b-awq"].min_gb:
        return "qwen2.5-14b-awq"
    return DEFAULT_KEY


def pick(gb: float, wanted: str = "auto") -> Choice:
    """The core for a GPU of `gb` GiB, or ValueError with the reason in plain words."""
    key = automatic(gb) if wanted in ("", "auto") else wanted
    if key not in BY_KEY:
        raise ValueError(f"unknown model {key!r}; choose auto or one of {', '.join(BY_KEY)}")
    choice = BY_KEY[key]
    if gb < choice.min_gb:
        raise ValueError(f"the GPU has {gb:.1f} GB; {choice.label} plus organ training needs about {choice.min_gb:g} GB")
    return choice
