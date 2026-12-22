"""Organ size.

`config_for_params()` deterministically builds the TinyLM architecture whose real parameter count is closest to a target
(d_ff = 4 x d_model, depth and heads by size band; byte vocab, context and RoPE unchanged from the YAMLs). It has no
fixed size bounds (the user, 2026-12-07: the core decides the size from the task, limited only by the free GPU's memory
and time); what limits a size is physical and is measured by `organism.loop.recipe_tool.physical_check`.

MIN_PARAMS and MAX_PARAMS remain only as the range shown by the Ep99-104 size tool (organism/loop/size_tool.py) and the
Ep95-98 menu; nothing here enforces them. The open recipe (organism/loop/recipe_tool.py) has no range at all.
"""
from __future__ import annotations

from functools import lru_cache

from organism.organs.model import TinyLMConfig

MIN_PARAMS = 1_000_000   # the Ep99-104 size tool's prompt range only
MAX_PARAMS = 20_000_000  # the Ep99-104 size tool's prompt range only
# Log-spaced choices of the Ep81-98 menus (letters A.. in the prompt).
SIZE_GRID = [1_000_000, 2_000_000, 3_000_000, 5_000_000, 8_000_000, 12_000_000, 20_000_000]


def _band(target: int) -> tuple[int, int]:
    """(n_layers, n_heads) for a target size: same depth/heads as the original YAMLs
    at 1M/2M (4, 4) and 5M (6, 8), deeper above that."""
    if target <= 3_000_000:
        return 4, 4
    if target <= 8_000_000:
        return 6, 8
    return 8, 8


@lru_cache(maxsize=None)
def config_for_params(target: int) -> TinyLMConfig:
    if target <= 0:
        raise ValueError(f"organ size {target} is not a positive number of parameters")
    n_layers, n_heads = _band(target)
    best = None
    d_model = n_heads * 8
    while True:
        cfg = TinyLMConfig(d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=4 * d_model)
        n = count_params(cfg)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (cfg, n)
        if n > target:
            return best[0]
        d_model += n_heads * 2


def count_params(cfg: TinyLMConfig) -> int:
    """TinyLM(cfg).num_params(), by arithmetic (no model is built, so any size can be counted)."""
    w, f = cfg.d_model, cfg.d_ff
    per_block = 4 * w * w + 2 * w * f + 7 * w + f  # two norms, qkv and out projections, two feed-forward layers
    embeddings = cfg.vocab_size * w * (1 if cfg.tie_embeddings else 2)
    return cfg.n_layers * per_block + embeddings + w  # + the final norm
