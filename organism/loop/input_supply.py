"""User-supplied unlabeled inputs for amplify() (Ep93 arms C and D; opt-in, default off, set as `core.amplify_input_supply`).

The user brings real inputs (queries) without answers. amplify() then does not invent queries: it takes them, in order, from
this supply and has the core label them, using the same filters it already has:
  * code mode (a program validated against every seed): the program labels each input (exact execution);
  * direct mode: the core derives each answer greedily with the production amplify check prompt; the label is kept only if the
    skill's deterministic structural validator accepts it, or, when the seeds give no such validator, if an independent sampled
    derivation (temperature 0.8) agrees with the greedy one (the same candidate-then-check shape the batched direct mode uses).
Inputs the filter rejects are dropped, never repaired. No ground truth is used. Nothing here changes the production path when
`amplify_input_supply` is None.
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

from organism.core import prompts, sandbox
from organism.core.frozen_core import AmplifyResult, Example

LABEL_TOKENS = 512


class InputSupply:
    def __init__(self, inputs: Iterable[str]):
        seen: set[str] = set()
        self.inputs = [q for q in inputs if not (q in seen or seen.add(q))]
        self.consumed: set[str] = set()
        self.calls: list[dict] = []
        self.fn: Optional[Callable[[str], str]] = None  # the program of the latest labelling (None: direct)
        self._fresh = True
        # Ep100 (set by the label review when the core asks): in addition to the filter, keep a label only if this many
        # further independent sampled derivations equal it. 0 = off.
        self.agree_extra = 0
        # Ep114 (set by the label review when the core asks): "direct" = no program is written, the core derives each label.
        self.method: Optional[str] = None
        # Ep115: inputs kept for the independent check (the user's answers to them are never worked examples or training
        # data): never offered for labelling.
        self.reserved: set[str] = set()
        # inputs a pass passed over because they are already worked or training examples: not offered, so not "unused"
        self.skipped: set[str] = set()
        # core guide: what else is true about getting more inputs, shown when a count above what there is gets refused
        self.more_fact: Callable[[], str] = lambda: ""

    def add(self, inputs: Iterable[str]) -> int:
        """Further inputs the user gave or the core wrote later, after those already held. Returns how many were new."""
        have = set(self.inputs)
        new = [q for q in dict.fromkeys(inputs) if q not in have]
        self.inputs += new
        return len(new)

    def begin(self, fresh: bool) -> None:
        """fresh=True for a first amplify or a full regeneration (no extra_seen_queries): every input is available again;
        fresh=False for a top-up: inputs already offered are not offered twice."""
        self._fresh = fresh
        if fresh:
            self.consumed = set()
            self.skipped = set()

    def _take(self, n: int, seen: set[str]) -> list[str]:
        out: list[str] = []
        for q in self.inputs:
            if len(out) >= n:
                break
            if q in self.consumed or q in self.reserved:
                continue
            if q in seen:
                self.skipped.add(q)
                continue
            self.consumed.add(q)
            out.append(q)
        return out

    def amplify(self, core, rule: str, seed_block: str, fn: Optional[Callable[[str], str]],
                structural_validator: Optional[Callable[[Example], bool]], code: Optional[str], attempts: int,
                n_target: int, seen_queries: set[str]) -> AmplifyResult:
        survivors: list[Example] = []
        audit: list[list] = []  # [query, label, accepted] for every offered input
        offered = 0
        mode = "code" if fn is not None else "direct"
        self.fn = fn
        while len(survivors) < n_target:
            chunk = self._take(n_target - len(survivors), seen_queries)
            if not chunk:
                break
            offered += len(chunk)
            rows = self._label(core, rule, seed_block, fn, structural_validator, chunk)
            if self.agree_extra:
                rows = self._agree(core, rule, seed_block, rows, self.agree_extra)
            for q, label, ok in rows:
                audit.append([q, label, ok])
                if ok:
                    survivors.append(Example(query=q, answer=label))
        exhausted = len(survivors) < n_target
        self.calls.append({"mode": mode, "fresh": self._fresh, "n_target": n_target, "offered": offered,
                           "kept": len(survivors), "exhausted": exhausted,
                           "filter": "program" if fn is not None else ("structural" if structural_validator else "sampled_agreement"),
                           "agree_extra": self.agree_extra, "labeled": audit})
        return AmplifyResult(rule=rule, examples=survivors, n_requested=n_target, n_generated=offered,
                             n_survived=len(survivors), survival_rate=len(survivors) / offered if offered else 0.0,
                             mode=mode, synthesis_attempts=attempts, code=code, batch_failures=[])

    @staticmethod
    def _agree(core, rule, seed_block, rows: list, n: int) -> list:
        kept = [(q, a) for q, a, ok in rows if ok]
        if not kept:
            return rows
        checks = [prompts.render_amplify_check_prompt(rule, seed_block, q) for q, _a in kept]
        agree = [True] * len(kept)
        for _ in range(n):
            out = core.generate_many(checks, temperature=0.8, max_new_tokens=LABEL_TOKENS)
            agree = [ok and o.strip() == a for ok, o, (_q, a) in zip(agree, out, kept)]
        agreed = {q for (q, _a), ok in zip(kept, agree) if ok}
        return [(q, a, ok and q in agreed) for q, a, ok in rows]

    @staticmethod
    def _label(core, rule, seed_block, fn, structural_validator, chunk: list[str]) -> list[tuple[str, Optional[str], bool]]:
        if fn is not None:
            out = []
            for q in chunk:
                try:
                    out.append((q, sandbox.call_with_timeout(fn, q, timeout_s=1.0), True))
                except Exception:  # noqa: BLE001  (the validated program does not parse this input: dropped)
                    out.append((q, None, False))
            return out
        check = [prompts.render_amplify_check_prompt(rule, seed_block, q) for q in chunk]
        greedy = [o.strip() for o in core.generate_many(check, temperature=0.0, max_new_tokens=LABEL_TOKENS)]
        if structural_validator is not None:
            return [(q, a, bool(a) and bool(structural_validator(Example(query=q, answer=a)))) for q, a in zip(chunk, greedy)]
        sampled = [o.strip() for o in core.generate_many(check, temperature=0.8, max_new_tokens=LABEL_TOKENS)]
        return [(q, a, bool(a) and a == s) for q, a, s in zip(chunk, greedy, sampled)]
