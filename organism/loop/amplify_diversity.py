"""Ep89 opt-in diversity settings for FrozenCore.amplify() (ep89_diverse_amplify_prereg_DRAFT.md). Default off.

Set `core.amplify_diversity = AmplifyDiversity(seed=...)` to turn on:
  T1  attribute-conditioned input generation: one extra core call per amplify() call reads only the seed INPUTS and
      returns variation axes (3-5 values each); each generation prompt in a wave then gets its own directive that
      fixes one value per axis, sampled with Random(f"{seed}:{counter}"). Unparseable axes -> no directives (logged).
  T2  coverage selection: survivors are collected up to `collect_factor` x n_target, then n_target are chosen
      round-robin across task-agnostic structural signatures (organism.loop.pool_coverage).
Leave `core.amplify_diversity = None` (the class default) and amplify() is exactly the pre-Ep89 behavior.
Uses seeds only: no ground truth, no task generator.
"""
from __future__ import annotations

import json
import random
from typing import Optional

from organism.core import prompts
from organism.loop import pool_coverage as pc

MAX_AXES = 4
MAX_VALUES = 5
MAX_NAME_LEN = 40
MAX_VALUE_LEN = 60


def parse_axes(raw: str) -> dict[str, list[str]]:
    """First JSON object in `raw` -> {axis name: 2-5 distinct short string values}; up to 4 axes; {} if none usable."""
    i = raw.find("{")
    if i < 0:
        return {}
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[i:])
    except ValueError:
        return {}
    if not isinstance(obj, dict):
        return {}
    axes: dict[str, list[str]] = {}
    for name, vals in obj.items():
        if not isinstance(vals, list):
            continue
        clean: list[str] = []
        for v in vals:
            s = str(v).strip()[:MAX_VALUE_LEN]
            if s and s not in clean:
                clean.append(s)
        if len(clean) >= 2:
            axes[str(name).strip()[:MAX_NAME_LEN]] = clean[:MAX_VALUES]
        if len(axes) == MAX_AXES:
            break
    return axes


class AmplifyDiversity:
    def __init__(self, seed: str, attributes: bool = True, coverage: bool = True, collect_factor: int = 2):
        self.seed = str(seed)
        self.attributes = attributes
        self.coverage = coverage
        self.collect_factor = collect_factor
        self.counter = 0  # directive index, running across amplify() calls so re-amplify rounds differ
        self.axes: dict[str, list[str]] = {}
        self.shared: frozenset = frozenset()
        self.calls: list[dict] = []  # one record per amplify() call
        self._cur: Optional[dict] = None

    def begin(self, core, seed_examples, n_target: int) -> None:
        self.shared = pc.shared_vocab([e.query for e in seed_examples])
        self.axes = {}
        raw = None
        if self.attributes:
            raw = core.generate(prompts.render_amplify_axes_prompt([e.query for e in seed_examples]),
                                temperature=0.0, max_new_tokens=300)
            self.axes = parse_axes(raw)
        self._cur = {"n_target": n_target, "axes": self.axes, "axes_fallback": bool(self.attributes and not self.axes),
                     "axes_raw": (raw or "")[:600], "directives": 0}
        self.calls.append(self._cur)

    def collect_target(self, n_target: int) -> int:
        return n_target * self.collect_factor if self.coverage else n_target

    def directives(self, k: int) -> list[Optional[str]]:
        if not self.axes:
            return [None] * k
        out: list[Optional[str]] = []
        for _ in range(k):
            rng = random.Random(f"{self.seed}:{self.counter}")
            self.counter += 1
            parts = [f"{name}: {rng.choice(vals)}" for name, vals in self.axes.items()]
            out.append("For this batch, every new query must satisfy all of: " + "; ".join(parts) + ".")
        if self._cur is not None:
            self._cur["directives"] += k
        return out

    def select(self, examples: list, n_target: int) -> list:
        selected = list(examples)
        if self.coverage and len(examples) > n_target:
            selected = pc.select_round_robin(examples, lambda e: pc.signature(e.query, self.shared), n_target)
        if self._cur is not None:
            self._cur["n_collected"] = len(examples)
            self._cur["n_selected"] = len(selected)
            self._cur["coverage_collected"] = pc.coverage_report([e.query for e in examples], self.shared)
            self._cur["coverage_selected"] = pc.coverage_report([e.query for e in selected], self.shared)
        return selected
