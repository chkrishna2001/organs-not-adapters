"""Card-description strategies compared in Ep92 (pre-registered in ep92_routing_descriptions_prereg_DRAFT.md).

Each strategy writes ONE description from the user's seeds alone (no ground truth, no task generator). Nothing here is
imported by production code; no [LOCKED] component (`describe_skill`, `route()`, the match prompt, gate, amplify) is changed.

  S0  `describe_skill`                      the production description
  S1  `describe_with_selfcheck`             Ep88 I1, 3 attempts, unchanged
  S2  verbatim-wording prompt               S0's prompt plus one added instruction (core-written)
  S3  template appended                     S0's description + the tokens common to all seed queries (deterministic)
"""
from __future__ import annotations

from typing import Optional

from organism.core import prompts
from organism.core.frozen_core import Example
from organism.loop.card_selfcheck import describe_with_selfcheck

STRATEGIES = ("S0", "S1", "S2", "S3")
VERBATIM_INSTRUCTION = "Reuse, word for word, the distinctive wording that appears in the example inputs."
GAP = "{...}"


def _lcs(a: list, b: list) -> list:
    n, m = len(a), len(b)
    t = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            t[i][j] = t[i + 1][j + 1] + 1 if a[i] == b[j] else max(t[i + 1][j], t[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif t[i + 1][j] >= t[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def template_from_seeds(queries: list[str]) -> Optional[str]:
    """The whitespace tokens common to every query, in order, with GAP for each stretch that varies (aligned on the
    first query). None if the queries share no token or are fewer than two."""
    toks = [q.split() for q in queries]
    if len(toks) < 2:
        return None
    common = toks[0]
    for t in toks[1:]:
        common = _lcs(common, t)
    if not common:
        return None
    out, k, in_gap = [], 0, False
    for tok in toks[0]:
        if k < len(common) and tok == common[k]:
            out.append(tok)
            k += 1
            in_gap = False
        elif not in_gap:
            out.append(GAP)
            in_gap = True
    return " ".join(out)


def s0(core, seeds: list[Example]) -> tuple[str, dict]:
    return core.describe_skill(seeds), {}


def s1(core, seeds: list[Example], skill: str) -> tuple[str, dict]:
    description, report = describe_with_selfcheck(core, skill, seeds)
    return description, report


def s2_prompt(seed_block: str) -> str:
    system = prompts.CARD_DESCRIPTION_SYSTEM_PROMPT
    marker = "Output ONLY the one-sentence description"
    assert system.count(marker) == 1
    system = system.replace(marker, f"{VERBATIM_INSTRUCTION} {marker}")
    return prompts.CARD_DESCRIPTION_PROMPT_TEMPLATE.format(system=system, seed_block=seed_block)


def s2(core, seeds: list[Example]) -> tuple[str, dict]:
    prompt = s2_prompt(core._render_seed_block(seeds))
    return core.generate(prompt, temperature=0.0, max_new_tokens=64).strip(), {}


def s3(core, seeds: list[Example]) -> tuple[str, dict]:
    description = core.describe_skill(seeds)
    template = template_from_seeds([e.query for e in seeds])
    if template is None or template.replace(GAP, "").strip() == "":
        return description, {"template": None}
    return f'{description} Typical request: "{template}"', {"template": template}


def write_description(strategy: str, core, seeds: list[Example], skill: str) -> tuple[str, dict]:
    if strategy == "S0":
        return s0(core, seeds)
    if strategy == "S1":
        return s1(core, seeds, skill)
    if strategy == "S2":
        return s2(core, seeds)
    if strategy == "S3":
        return s3(core, seeds)
    raise ValueError(strategy)
