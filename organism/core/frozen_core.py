"""FrozenCore: the [LOCKED] orchestrating LLM.

Qwen2.5-1.5B-Instruct, loaded once, weights never modified. All capabilities
(route, verify, amplify, consolidate) are just prompted generation at
temperature 0 (routing/verification) or 0.8 (amplification). See
ORGANISM-SPEC.md section 4.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from organism.core.fit import fit
from organism.core import prompts
from organism.core import sandbox

CORE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

_ROUTE_LINE_RE = re.compile(r"^ORGAN:\s*(\S+)$")

# Optional observer for amplify() progress (one call per generation batch/wave and per
# code-synthesis attempt) so long runs are never silent. None (default) = no calls.
AMPLIFY_PROGRESS_HOOK: Optional[Callable[[dict], None]] = None


def _amplify_progress(**d) -> None:
    if AMPLIFY_PROGRESS_HOOK is not None:
        AMPLIFY_PROGRESS_HOOK(d)


@dataclass
class RouteDecision:
    organ: Optional[str]  # None means UNKNOWN
    raw_output: str
    ambiguous: bool = False  # True if 2+ cards independently matched (disambiguation ran)
    candidates: list[str] = field(default_factory=list)  # the tied candidates, if ambiguous


@dataclass
class Example:
    query: str
    answer: str


@dataclass
class AmplifyResult:
    rule: str
    examples: list[Example]
    n_requested: int
    n_generated: int
    n_survived: int
    survival_rate: float
    # Two-mode amplify() (ORGANISM-SPEC.md section 4): "code" means a
    # sandboxed, seed-validated program produced `examples` with perfect
    # ground truth; "direct" means code synthesis never validated against all
    # K seeds and amplify() fell back to generate-and-self-consistency-check.
    # synthesis_attempts counts code-synthesis tries regardless of which mode
    # won (code mode is always attempted first). code is the synthesized
    # program text -- the validated one if mode="code", else the last failed
    # attempt (kept for diagnostics), or None if code mode wasn't reached.
    mode: str = "direct"
    synthesis_attempts: int = 0
    code: Optional[str] = None
    # Diagnostic record of every batch that produced zero usable examples --
    # each entry {"reason": ..., "consecutive_count": ...}, reason being one
    # of _classify_empty_batch_reason's labels. Empty means every batch
    # produced at least one example (the common case). Never affects control
    # flow -- purely so a caller (run_acquisition_loop's SessionLogger) can
    # tell a transient generation hiccup apart from persistent truncation/
    # content failures without re-running to capture the raw output.
    batch_failures: list[dict] = field(default_factory=list)


class WeightIntegrityError(RuntimeError):
    """Raised when the frozen core's weights have changed since load time."""


class FrozenCore:
    """Loads Qwen2.5-1.5B-Instruct once. Weights are frozen and never modified.

    [LOCKED] per ORGANISM-SPEC.md section 2: never fine-tuned, LoRA'd, or otherwise
    modified. Enforced two ways: requires_grad=False on every parameter, and a
    state-dict hash computed at load time, re-checked on demand via
    assert_weights_unchanged().
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        device_map: Optional[str] = None,
        config=None,
        snapshot_path: Optional[str] = None,
    ):
        """model_name=None loads the configured core (organism/configs/core.yaml via
        organism.core.core_config, or `config` if given) with that entry's dtype and
        device_map. An explicit model_name keeps the original behavior (fp32 unless
        `dtype` is given, single device unless `device_map` is given).
        `snapshot_path` loads from an already-verified local snapshot directory
        (see core_config.verified_core)."""
        if model_name is None:
            from organism.core.core_config import load_core_config

            cfg = config or load_core_config()
            model_name = cfg.model_name
            dtype = dtype or getattr(torch, cfg.dtype)
            device_map = device_map or cfg.device_map
        self.model_name = model_name
        self.device_map = device_map
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # float32 on CUDA too, not bfloat16: confirmed via a live RunPod diagnostic
        # that bf16 matmuls can hit CUBLAS_STATUS_EXECUTION_FAILED on some
        # GPU/driver combinations (RAM/VRAM both had plenty of headroom at the
        # time -- not an OOM, a real cuBLASLt execution failure on the very
        # first generate() call). The 1.5B model fits fp32 in 24GB VRAM with
        # room to spare; correctness here matters far more than the speed
        # difference, and this removes bf16-cuBLASLt as a failure class entirely.
        self.dtype = dtype or torch.float32

        source = snapshot_path or model_name
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        if device_map:
            # Sharded across the visible GPUs (e.g. the 7B in fp16 on 2 x 16 GB, as in
            # Episode 77); inputs go to the first shard's device.
            self.model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=self.dtype, device_map=device_map)
            self.device = str(self.model.device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=self.dtype)
            self.model.to(self.device)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

        self._initial_hash = self._compute_state_dict_hash()

    def _compute_state_dict_hash(self) -> str:
        hasher = hashlib.sha256()
        state_dict = self.model.state_dict()
        for name in sorted(state_dict.keys()):
            tensor = state_dict[name].detach().to("cpu").contiguous()
            hasher.update(name.encode("utf-8"))
            hasher.update(tensor.view(torch.uint8).numpy().tobytes())
        return hasher.hexdigest()

    @property
    def weight_hash(self) -> str:
        return self._initial_hash

    def assert_weights_unchanged(self) -> None:
        """Re-hash the state dict and compare to the load-time hash. Call this in
        tests (and periodically at runtime) to prove the core was never modified."""
        current = self._compute_state_dict_hash()
        if current != self._initial_hash:
            raise WeightIntegrityError(
                f"Frozen core weights changed! expected {self._initial_hash}, got {current}"
            )

    # Generation batches requested at once by direct-mode amplify(). 1 = the original
    # sequential behavior (HF backend); the vLLM backend raises it.
    parallel_batches: int = 1

    # Ep89 opt-in (organism/loop/amplify_diversity.py, ep89_diverse_amplify_prereg_DRAFT.md): None = amplify()
    # behaves exactly as before. When set, only the parallel_batches > 1 paths are instrumented.
    amplify_diversity = None

    def _diversity(self):
        div = getattr(self, "amplify_diversity", None)
        if div is not None and self.parallel_batches <= 1:
            raise ValueError("amplify_diversity needs parallel_batches > 1 (sequential paths are not instrumented)")
        return div

    # Ep91 opt-in (organism/loop/value_fill.py, ep91_value_fill_prereg_DRAFT.md): None = amplify() behaves exactly as
    # before. When set, survivors' key=value slots are refilled with fresh random strings (profile read off the seeds).
    amplify_value_fill = None

    def _value_fill(self):
        vf = getattr(self, "amplify_value_fill", None)
        if vf is not None and (self.parallel_batches <= 1 or getattr(self, "amplify_diversity", None) is not None):
            raise ValueError("amplify_value_fill needs parallel_batches > 1 and cannot be combined with amplify_diversity")
        return vf

    # Ep93 opt-in (organism/loop/input_supply.py, ep93_data_ladder_prereg_DRAFT.md): None = amplify() behaves exactly as
    # before. When set, amplify() labels user-supplied unlabeled inputs instead of inventing queries.
    amplify_input_supply = None

    def _input_supply(self):
        sup = getattr(self, "amplify_input_supply", None)
        if sup is not None and (getattr(self, "amplify_diversity", None) is not None
                                or getattr(self, "amplify_value_fill", None) is not None):
            raise ValueError("amplify_input_supply cannot be combined with amplify_diversity or amplify_value_fill")
        return sup

    def _wave_prompts(self, seed_block: str, batch_size: int, closed_field_hints, div) -> list[str]:
        """One generation prompt per parallel batch; with diversity on, each carries its own directive."""
        if div is None:
            one = prompts.render_amplify_generate_prompt(seed_block, batch_size, closed_field_hints=closed_field_hints)
            return [one] * self.parallel_batches
        return [prompts.render_amplify_generate_prompt(seed_block, batch_size, closed_field_hints=closed_field_hints,
                                                       directive=d)
                for d in div.directives(self.parallel_batches)]

    def generate_many(self, prompts_: list[str], temperature: float = 0.0, max_new_tokens: int = 256) -> list[str]:
        """One output per prompt. This backend just loops generate() (so any per-call
        wrapper still sees every call); the vLLM backend runs them as one batch."""
        return [self.generate(p, temperature=temperature, max_new_tokens=max_new_tokens) for p in prompts_]

    def generate(self, prompt: str, temperature: float = 0.0, max_new_tokens: int = 256) -> str:
        """Raw chat-templated generation. temperature=0 -> greedy (routing/verification);
        temperature=0.8 -> sampled (amplification)."""
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        do_sample = temperature > 0.0
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    @staticmethod
    def _render_card(card: dict) -> str:
        return (
            f"- name: {card['name']}\n"
            f"  description: {card['description']}\n"
            f"  example_queries: {json.dumps(card.get('example_queries', []))}\n"
            f"  io_format: {card['io_format']}"
        )

    def _render_cards_block(self, cards: list[dict]) -> str:
        if not cards:
            return "(none registered)"
        return "\n".join(self._render_card(c) for c in cards)

    def _card_matches(self, query: str, card: dict) -> bool:
        """Single-card YES/NO capability-match judgment. Strict parse: only an
        exact "YES" counts; anything else (including malformed output) fails
        safe to NO."""
        card_block = self._render_card(card)
        prompt = prompts.render_card_match_prompt(query, card_block)
        raw = self.generate(prompt, temperature=0.0, max_new_tokens=8)
        return raw.strip().upper() == "YES"

    def _disambiguate(self, query: str, tied_cards: list[dict]) -> Optional[str]:
        """Pick one winner among cards that all independently matched. Returns
        None (fall back to the caller's highest-retrieval-similarity candidate)
        on any malformed or unrecognized output."""
        cards_block = self._render_cards_block(tied_cards)
        prompt = prompts.render_disambiguate_prompt(query, cards_block)
        raw = self.generate(prompt, temperature=0.0, max_new_tokens=32)

        valid_names = {c["name"] for c in tied_cards}
        lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
        if len(lines) == 1:
            m = _ROUTE_LINE_RE.match(lines[0])
            if m and m.group(1) in valid_names:
                return m.group(1)
        return None

    # ------------------------------------------------------------------
    # route() -- binary-decomposed card matching [LOCKED, empirically derived]
    # ------------------------------------------------------------------
    def route(self, query: str, cards: list[dict]) -> RouteDecision:
        """Route `query` to a named organ, or UNKNOWN. See ORGANISM-SPEC.md section 4.

        Asks the core one independent single-card YES/NO question per card,
        never an N-way menu choice: exactly one YES routes there; zero YES is
        UNKNOWN; multiple YES triggers one disambiguation prompt over just the
        tied cards (falling back to the first-listed -- i.e. highest retrieval
        similarity, assuming `cards` is pre-sorted -- on malformed disambiguation
        output), logged via `ambiguous=True`. Replaces an earlier N-way menu
        router (kept as `route_menu()` for the Phase 4 ablation only) after
        measuring that menu routing gets more conservative as card count grows
        -- see the note in prompts.py and ORGANISM-SPEC.md sections 4 & 11.
        """
        if not cards:
            return RouteDecision(organ=None, raw_output="(no cards)")

        matches = [c for c in cards if self._card_matches(query, c)]

        if len(matches) == 0:
            return RouteDecision(organ=None, raw_output="NO" * len(cards))
        if len(matches) == 1:
            return RouteDecision(organ=matches[0]["name"], raw_output="YES")

        winner = self._disambiguate(query, matches)
        return RouteDecision(
            organ=winner or matches[0]["name"],
            raw_output="TIEBREAK",
            ambiguous=True,
            candidates=[c["name"] for c in matches],
        )

    # ------------------------------------------------------------------
    # route_menu() -- N-way menu routing, Phase 4 ablation only
    # ------------------------------------------------------------------
    def route_menu(self, query: str, cards: list[dict]) -> RouteDecision:
        """N-way menu routing: one prompt lists every card plus UNKNOWN, core
        picks one line. NOT used by the orchestrator or any acceptance
        criterion -- kept only so Phase 4 can chart menu-vs-decomposed routing
        accuracy as organ count grows (ORGANISM-SPEC.md section 4).

        Output is parsed strictly: only an exact "ORGAN: <name>" line where <name>
        is one of the provided cards counts as a route. Anything else -- extra
        lines, an unrecognized name, stray punctuation -- fails safe to UNKNOWN,
        because an abstention is always recoverable and a wrong route is not.
        """
        cards_block = self._render_cards_block(cards)
        prompt = prompts.render_route_prompt(query, cards_block)
        raw = self.generate(prompt, temperature=0.0, max_new_tokens=32)

        valid_names = {c["name"] for c in cards}
        organ = None
        lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
        if len(lines) == 1:
            line = lines[0]
            if line == "UNKNOWN":
                organ = None
            else:
                m = _ROUTE_LINE_RE.match(line)
                if m and m.group(1) in valid_names:
                    organ = m.group(1)
        return RouteDecision(organ=organ, raw_output=raw)

    # ------------------------------------------------------------------
    # verify() -- Phase 2 (Routing + registry)
    # ------------------------------------------------------------------
    def verify(self, query: str, organ_answer: str, card: dict) -> bool:
        """Judge whether organ_answer is plausibly responsive to query.

        Strict parse: only an exact "YES" counts as acceptance. Anything else --
        "NO", malformed output, extra text -- fails safe to rejection (False),
        consistent with the project's abstain-over-hallucinate stance.
        """
        card_block = self._render_card(card)
        prompt = prompts.render_verify_prompt(query, organ_answer, card_block)
        raw = self.generate(prompt, temperature=0.0, max_new_tokens=8)
        return raw.strip().upper() == "YES"

    @staticmethod
    def _render_seed_block(seeds: list[Example]) -> str:
        # json.dumps (not manual f-string quoting) so a query/answer that
        # itself contains a literal `"` -- e.g. any skill whose answer is a
        # JSON string, agent_scope being the first this project has hit --
        # gets properly escaped instead of colliding with the wrapping
        # quotes. Confirmed this session: the naive version produced a
        # visually ambiguous, unparseable seed block for such a skill, and
        # the model faithfully mimicked that same broken quoting in its own
        # generated output (0 parseable candidates), on every prompt that
        # includes this block (rule inference, self-consistency check,
        # generation), not just this one skill's generation step.
        return "\n".join(fit(
            [f"Input: {json.dumps(e.query)} -> Output: {json.dumps(e.answer)}" for e in seeds]
        ))

    def _infer_rule(self, seed_block: str) -> str:
        prompt = prompts.render_amplify_rule_prompt(seed_block)
        return self.generate(prompt, temperature=0.0, max_new_tokens=128).strip()

    @staticmethod
    def _extract_examples(data: object) -> list[Example]:
        if not isinstance(data, list):
            return []
        examples = []
        for item in data:
            if not isinstance(item, dict):
                continue
            q, a = item.get("query"), item.get("answer")
            if isinstance(q, str) and isinstance(a, str) and q and a:
                examples.append(Example(query=q, answer=a))
        return examples

    @staticmethod
    def _parse_json_pairs(raw: str) -> list[Example]:
        """Best-effort extraction of a JSON list of {"query", "answer"} objects
        from a generation that may include stray text around it despite
        instructions not to, or may be cut off mid-list by max_new_tokens.
        Malformed output yields an empty list (survives as zero examples, not
        a crash) rather than raising.
        """
        start = raw.find("[")
        if start == -1:
            return []
        candidate = raw[start:]

        end = candidate.rfind("]")
        if end != -1:
            try:
                return FrozenCore._extract_examples(json.loads(candidate[: end + 1]))
            except json.JSONDecodeError:
                pass

        # Fallback: the list got truncated mid-object by the token budget --
        # salvage every complete "...}," object up to the last one and close
        # the array ourselves, rather than discarding the whole batch.
        last_complete = candidate.rfind("},")
        if last_complete != -1:
            try:
                return FrozenCore._extract_examples(
                    json.loads(candidate[: last_complete + 1] + "]")
                )
            except json.JSONDecodeError:
                return []
        return []

    @staticmethod
    def _classify_empty_batch_reason(raw: str) -> str:
        """Diagnostic-only classification of why `_parse_json_pairs(raw)`
        produced zero examples -- never affects control flow, purely so a
        caller can log a batch failure's kind instead of just its count.
        Distinguishes a token-budget/truncation problem (raise
        max_new_tokens or shrink batch_size) from a content/schema problem
        (the model produced parseable JSON, just not a usable list of
        {query, answer} objects -- a prompt/schema issue, not truncation).

        Mirrors _parse_json_pairs's own parse attempts exactly (full parse,
        then the same "},"-salvage fallback) so the classification reflects
        the real reason that function gave up, not a second guess."""
        start = raw.find("[")
        if start == -1:
            return "no_array_found"
        candidate = raw[start:]

        end = candidate.rfind("]")
        if end != -1:
            try:
                json.loads(candidate[: end + 1])
                return "valid_json_no_usable_pairs"
            except json.JSONDecodeError:
                pass

        last_complete = candidate.rfind("},")
        if last_complete == -1:
            return "truncated_unrecoverable"
        try:
            json.loads(candidate[: last_complete + 1] + "]")
            return "valid_json_no_usable_pairs"
        except json.JSONDecodeError:
            return "truncated_unrecoverable"

    @staticmethod
    def _estimate_tokens_per_pair(seed_examples: list[Example]) -> int:
        """Rough per-pair token budget from seed length, so the batch-generation
        max_new_tokens scales with how verbose this skill's queries/answers
        are (a fixed constant truncated real JSON output for a skill with long
        query text -- see ORGANISM-SPEC.md section 11 / git history)."""
        if not seed_examples:
            return 60
        avg_chars = sum(len(e.query) + len(e.answer) for e in seed_examples) / len(seed_examples)
        return max(30, int(avg_chars / 2.5) + 20)  # generous chars-per-token + JSON overhead

    def _generate_batch(
        self,
        rule: str,
        seed_block: str,
        n: int,
        tokens_per_pair: int = 60,
        closed_field_hints: Optional[str] = None,
    ) -> tuple[list[Example], str]:
        # `rule` is accepted (callers still hold it for self-consistency
        # checking and the returned AmplifyResult) but deliberately not
        # forwarded to the generation prompt -- see
        # prompts.render_amplify_generate_prompt's docstring/comment.
        # `closed_field_hints` IS forwarded -- see
        # _render_closed_field_hints's docstring for why this is not the same
        # kind of thing as the removed `rule` and doesn't reopen that finding.
        prompt = prompts.render_amplify_generate_prompt(
            seed_block, n, closed_field_hints=closed_field_hints
        )
        max_new_tokens = max(256, n * tokens_per_pair + 100)
        raw = self.generate(prompt, temperature=0.8, max_new_tokens=max_new_tokens)
        # `raw` is returned alongside the parsed examples (not just the
        # examples) so a caller whose batch comes back empty can classify
        # WHY via _classify_empty_batch_reason without re-generating --
        # the whole point of the diagnostic is to avoid needing a second run
        # just to see what the model actually produced.
        return self._parse_json_pairs(raw), raw

    _STRUCTURAL_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9]+")

    @staticmethod
    def _structural_tokenize(s: str) -> list[str]:
        return FrozenCore._STRUCTURAL_TOKEN_RE.findall(s)

    @staticmethod
    def _build_structural_validator(
        seed_examples: list[Example],
        field_kinds: Optional[dict[str, dict]] = None,
    ) -> Optional[Callable[[Example], bool]]:
        """Derive a deterministic, LLM-free self-consistency check from the
        seed examples alone -- for MECHANICAL skills only, never hardcoded
        per-skill. Replaces a serial per-candidate LLM call (the dominant
        cost of amplify() at large n_target, measured this session: a single
        n_target=1500 direct-mode call took well over an hour, because
        _self_consistency_check runs one full generation per candidate) with
        a microsecond structural check.

        This is a small dispatcher: it tries each candidate strategy in turn
        and returns the first one that successfully derives a validator, or
        None if none of them can. The dispatcher tries (1) the pure-copy
        strategy (answers are a fixed token-template where the variable
        slots are always literal substrings copied from the query),
        (2) the fixed character-substitution strategy (answers are derived
        from queries by a single global per-character mapping, e.g. ROT13 or
        a Caesar shift), and (3) the JSON-field strategy (answers are flat
        JSON objects, possibly with a varying key set per example, where each
        key is independently either a copied value or a closed-enum
        classification -- e.g. agent_scope's `action` field). Any ambiguity
        means falling back to the LLM-based check, never guessing: per the
        project's decline-on-doubt philosophy, a wrong structural validator
        silently corrupts the whole amplify() output, so the bar to
        activating one is "the seeds unambiguously and consistently satisfy
        it".

        `field_kinds`, when provided, is passed straight through to the
        JSON-field strategy so that a skill declaring its schema explicitly
        via `amplify(..., field_schema=...)` doesn't need the seeds'
        repeat-statistics inference to agree -- see `_build_json_field_validator`
        and `_normalize_field_schema`. The pure-copy and substitution
        strategies ignore `field_kinds` (they don't deal with JSON-object
        answers at all). When `field_kinds` is None (the default), behavior
        is identical to the pre-declaration code path.
        """
        if len(seed_examples) < 2:
            return None

        copy_validator = FrozenCore._build_copy_validator(seed_examples)
        if copy_validator is not None:
            return copy_validator

        substitution_validator = FrozenCore._build_char_substitution_validator(seed_examples)
        if substitution_validator is not None:
            return substitution_validator

        json_field_validator = FrozenCore._build_json_field_validator(
            seed_examples, field_kinds=field_kinds
        )
        if json_field_validator is not None:
            return json_field_validator

        return None

    @staticmethod
    def _build_copy_validator(
        seed_examples: list[Example],
    ) -> Optional[Callable[[Example], bool]]:
        """Pure-copy mechanical skill: tokenize every seed ANSWER (alternating
        alnum runs and separator runs). If every seed answer tokenizes to the
        SAME LENGTH, positions that are IDENTICAL across all seeds are the
        skill's fixed vocabulary/delimiters; positions that VARY are value
        slots. If (and only if) every seed's value-slot tokens are themselves
        literal substrings of that seed's own query -- i.e. the answer's
        variable parts are always copied from the input, never invented --
        this is a pure-copy mechanical skill, and a candidate can be
        validated by the same two checks: same token-length template, fixed
        positions match exactly, value-slot tokens are substrings of the
        candidate's own query. If the seeds don't satisfy this (e.g. a value
        is inferred from phrasing rather than copied -- smart_home's "cmd"
        field is not literally present in its query), return None so the
        caller falls back to the LLM-based check instead of silently
        validating wrong.

        Caller is expected to have already checked `len(seed_examples) >= 2`
        (the dispatcher in `_build_structural_validator` does); kept defensive
        here so the helper is safe to call directly from tests too.
        """
        if len(seed_examples) < 2:
            return None

        tokenized = [FrozenCore._structural_tokenize(e.answer) for e in seed_examples]
        length = len(tokenized[0])
        if length == 0 or any(len(t) != length for t in tokenized):
            return None  # answers don't share one fixed token-count template

        fixed_positions: dict[int, str] = {}
        value_positions: set[int] = set()
        for pos in range(length):
            values_at_pos = {t[pos] for t in tokenized}
            if len(values_at_pos) == 1:
                fixed_positions[pos] = next(iter(values_at_pos))
            else:
                value_positions.add(pos)

        if not value_positions:
            return None  # nothing varies -- degenerate, not a useful validator

        # Verify the copy-fidelity assumption actually holds on the seeds
        # themselves before trusting this validator for new candidates.
        for ex, toks in zip(seed_examples, tokenized):
            for pos in value_positions:
                token = toks[pos]
                if token.strip() and token not in ex.query:
                    return None  # not a pure-copy skill; decline, caller falls back to LLM check

        def validate(candidate: Example) -> bool:
            toks = FrozenCore._structural_tokenize(candidate.answer)
            if len(toks) != length:
                return False
            for pos, fixed_val in fixed_positions.items():
                if toks[pos] != fixed_val:
                    return False
            for pos in value_positions:
                token = toks[pos]
                if token.strip() and token not in candidate.query:
                    return False
            return True

        return validate

    @staticmethod
    def _build_char_substitution_validator(
        seed_examples: list[Example],
    ) -> Optional[Callable[[Example], bool]]:
        """Fixed per-character substitution cipher: answers are derived from
        queries by applying a single global 1:1 character mapping (ROT13,
        Caesar shift on letters, ASCII offset shifts, etc.).

        Why this strategy exists separately from the pure-copy strategy:
        character-substitution answers are NOT literal substrings of their
        queries -- by construction, every answer character is the result of
        applying the cipher to a DIFFERENT query character -- so the
        pure-copy check correctly declines them, but without this fallback
        those skills would force every candidate through `_self_consistency_check`,
        and the core has been observed (this session) to fail that LLM check
        reliably for character-shift ciphers even when given the correct rule.
        That produced a structural 0% survival rate that looks like a model
        capability ceiling but is actually a filter-design gap.

        Method: (1) require every seed to satisfy `len(query) == len(answer)`
        -- character substitutions are length-preserving by construction, so
        any seed that breaks this isn't this skill class. (2) Derive a
        candidate mapping `query_char -> set(answer_chars)` by walking every
        (query[i], answer[i]) pair across every seed. (3) Consistency check:
        if any source character maps to MORE THAN ONE distinct target character
        across the seeds, the skill is NOT a fixed substitution (could be a
        positional rule, a context-dependent transform, a polyalphabetic
        cipher, etc.) -- decline. This is the critical fail-safe: a genuinely
        fixed cipher is consistent everywhere; an inconsistency means the
        real rule is more complex than a single 1:1 mapping and this simple
        check must not pretend otherwise. (4) Collapse to a final
        `mapping: dict[str, str]`. Require at least 4 distinct source
        characters to be mapped before trusting it -- a 1-2 character mapping
        is too little evidence to validate arbitrary new candidates against.
        (5) Build the validator closure.

        Per the decline-on-doubt philosophy, a candidate containing ANY
        query character not observed in the seeds' mapping is REJECTED
        (return False), not silently accepted -- there is no way to verify an
        unseen character's transform deterministically, and silently accepting
        an unverifiable position would propagate the wrong filter's confidence.
        The trade-off is real (some valid candidates using novel characters
        get needlessly rejected) but deliberate: the validator for a given
        skill is chosen ONCE for the whole amplify() call, not per-candidate,
        matching the existing pure-copy validator's same one-shot-per-skill
        design -- so a per-candidate LLM fallback is not available here.

        Caller is expected to have already checked `len(seed_examples) >= 2`.
        """
        if len(seed_examples) < 2:
            return None

        # (1) Length-preservation gate -- substitutions are 1:1 by construction.
        if any(len(ex.query) != len(ex.answer) for ex in seed_examples):
            return None

        # (2) Build candidate mapping: each source char -> set of observed targets.
        observed: dict[str, set[str]] = {}
        for ex in seed_examples:
            for src, tgt in zip(ex.query, ex.answer):
                observed.setdefault(src, set()).add(tgt)

        # (3) Consistency check: every source must map to at most one target.
        for targets in observed.values():
            if len(targets) > 1:
                return None  # not a fixed substitution; decline

        # (4) Collapse and apply minimum-evidence gate.
        mapping: dict[str, str] = {src: next(iter(tgts)) for src, tgts in observed.items()}
        if len(mapping) < 4:
            # Too few distinct source characters to trust for arbitrary new
            # candidates -- a 3-character mapping would silently accept or
            # reject anything else based on nothing. Decline.
            return None

        # (5) Build the validator closure.
        # Pre-bind for the closure hot path: avoids attribute lookups inside
        # the per-candidate validate() call, which runs once per generated
        # pair in the direct-mode amplify() loop.
        frozen_mapping = mapping

        def validate(candidate: Example) -> bool:
            if len(candidate.query) != len(candidate.answer):
                return False
            for i, src in enumerate(candidate.query):
                expected = frozen_mapping.get(src)
                if expected is None:
                    return False  # unseen source char -- unverifiable, reject
                if candidate.answer[i] != expected:
                    return False
            return True

        return validate

    @staticmethod
    def _json_value_is_copied(value: str, query: str) -> bool:
        """Strict verbatim substring check: is `value` literally present in
        `query` (case-sensitive, no normalization of any kind)?

        History: an earlier version of this function tolerated
        hyphen/underscore/space-as-interchangeable-separators (case-
        insensitive). That tolerance was originally added to accommodate
        agent_scope seed data that slugs repo names with hyphens while the
        query phrases them with spaces (e.g. value "billing-repo" against
        query "the billing repo"). That seed inconsistency was fixed
        directly in the SEED_DATA (all 10 seeds now use verbatim substrings
        with no hyphenation needed), so the tolerance is no longer
        required.

        Worse than unneeded, it is now actively DANGEROUS: a measurement
        ran on agent_scope today (docs/plans/agent-scope-demo-validation.md
        step A3) showed the old tolerance was wrongly accepting copy-drift
        from the generator on novel multi-word resource phrases that have
        no seed precedent -- e.g. query "staging env" -> generated answer
        resource="staging-env", query "production logs" -> resource=
        "production-logs", query "development branch" -> resource=
        "development-branch". 10 of 31 survivors (32%) in that categorize
        output were exactly this pattern. These are NOT verbatim substrings
        of their queries (the query has a space, the generated value has a
        hyphen) and would leak into organ training data, teaching the organ
        a hyphenation habit no seed ever demonstrated.

        The strict check `value in query` closes that gap completely: it
        rejects any value that isn't byte-for-byte present in the query
        text. It is a drop-in replacement for the previous implementation
        for callers that already expect a "literal substring of the query"
        semantic (which is what `_build_copy_validator` and
        `_build_json_field_validator` / `_detect_json_field_kinds` all
        express).

        Edge case: an empty `value` is never considered "copied" -- in
        Python `"" in <any string>` is always True regardless of the
        query's content, so the bare substring check would silently
        accept an empty-string value as "verbatim" for any query. An empty
        value carries no information from the query, so it cannot be
        verified as a copy; guard explicitly via `bool(value)`."""
        return bool(value) and value in query

    @staticmethod
    def _detect_json_field_kinds(
        seed_examples: list[Example],
    ) -> Optional[dict[str, dict]]:
        """Classify each key of a flat-JSON-object answer schema as either
        `"copy"` (its value is always a literal substring of its own query --
        e.g. agent_scope's `agent`/`resource`/`access`/`ttl`) or `"enum"`
        (its value is drawn from a small, repeated, closed set that is NOT
        copied from the query -- e.g. agent_scope's `action`, which is a
        classification like "grant_scope", never literal text in the input).

        This reuses the EXACT SAME "is this value a literal substring of its
        query" signal the pure-copy validator already uses, just applied
        per-JSON-key instead of requiring one uniform positional template --
        which is what lets this handle answer schemas with a VARYING key set
        per example (not every agent_scope action uses every field), unlike
        `_build_copy_validator`.

        Decline-on-doubt, at two levels: (1) if any seed's answer isn't valid
        JSON (a flat dict), return None -- this whole strategy doesn't apply.
        (2) for any individual key where the value is NEITHER always a copy
        NOR shows repeat-evidence of being a closed set (i.e. every observed
        value for that key is unique -- one occurrence each, no repeats),
        return None for the WHOLE skill, not just skip that key -- an
        unclassifiable key means this key's correctness can't be verified
        deterministically, and partially validating a JSON object while
        ignoring one key would let bad data through for exactly that key.

        Returns a dict like:
          {"agent": {"kind": "copy"}, "action": {"kind": "enum",
           "values": {"grant_scope", "revoke_scope", ...}}}
        or None if this seed set isn't a JSON-object skill, or contains an
        unclassifiable key.
        """
        if len(seed_examples) < 2:
            return None

        parsed: list[tuple[dict, str]] = []
        for ex in seed_examples:
            try:
                d = json.loads(ex.answer)
            except (json.JSONDecodeError, ValueError):
                return None
            if not isinstance(d, dict):
                return None
            parsed.append((d, ex.query))

        # Collect every (value, query) occurrence per key across all seeds.
        occurrences: dict[str, list[tuple[str, str]]] = {}
        for d, query in parsed:
            for key, value in d.items():
                occurrences.setdefault(key, []).append((str(value), query))

        field_kinds: dict[str, dict] = {}
        for key, obs in occurrences.items():
            if all(FrozenCore._json_value_is_copied(value, query) for value, query in obs):
                field_kinds[key] = {"kind": "copy"}
                continue

            # Every distinct value must repeat at least twice -- not just
            # "some value happens to repeat somewhere". A single coincidental
            # repeat in a small seed sample is NOT evidence the set is
            # closed: confirmed via a real regression this session, a
            # 3-seed smart_home fixture with cmd values [LIGHT_ON, LIGHT_ON,
            # LOCK_DOOR] has one repeat (LIGHT_ON) but LOCK_DOOR is a
            # singleton -- trusting that as "closed to these 2 commands"
            # would silently reintroduce the exact K-coverage problem this
            # project already found and fixed for smart_home (real
            # deployments have many more commands than 2; the sample just
            # hadn't shown them yet). Requiring EVERY distinct value to
            # repeat directly encodes the standing project rule: "every
            # [enum value] appearing at least twice in the seeds is
            # non-negotiable" for trusting closed-vocabulary coverage.
            value_counts: dict[str, int] = {}
            for value, _query in obs:
                value_counts[value] = value_counts.get(value, 0) + 1
            if len(value_counts) >= 2 and all(c >= 2 for c in value_counts.values()):
                field_kinds[key] = {"kind": "enum", "values": set(value_counts)}
                continue

            # Neither a reliable copy nor evidence of a closed set -- refuse
            # to guess for this key, decline the whole skill.
            return None

        return field_kinds

    @staticmethod
    def _normalize_field_schema(
        field_schema: dict[str, dict],
    ) -> dict[str, dict]:
        """Normalize a caller-supplied field_schema to the canonical internal
        shape used by `_build_json_field_validator` /
        `_render_closed_field_hints`: dict[str, {"kind": "copy"}] for free
        copy-from-query fields, or dict[str, {"kind": "enum", "values":
        set[str]}] for closed-enum fields, with `values` always a set.

        Centralizes the validation that callers haven't given us garbage
        (unknown `kind`, non-iterable values, non-string enum members): the
        pipeline uses field_schema in two distinct places (validator + prompt
        hints) and either silently accepting malformed input or rejecting it
        in two different places would be worse than failing fast here with a
        ValueError that points at the source.

        Raises ValueError on bad shape -- callers/tests are expected to pass
        a well-formed dict. Pure function, no I/O, no model. Declared beats
        inferred (per the project standing rule): even a schema declaring a
        1-value enum is honored verbatim, never silently "expanded" to the
        inference path's heuristic."""
        normalized: dict[str, dict] = {}
        for key, info in field_schema.items():
            if not isinstance(info, dict):
                raise ValueError(
                    f"field_schema[{key!r}] must be a dict, got {type(info).__name__}"
                )
            kind = info.get("kind")
            if kind == "copy":
                normalized[key] = {"kind": "copy"}
                # Optional canonical-form constraint: a copy value must not
                # END with this suffix. Declared per field (agent_scope uses
                # it to pin agent names to the bare form -- "qa", never
                # "qa-agent"; see FINDINGS.md Episode 68).
                forbid_suffix = info.get("forbid_suffix")
                if forbid_suffix is not None:
                    if not isinstance(forbid_suffix, str) or not forbid_suffix:
                        raise ValueError(
                            f"field_schema[{key!r}].forbid_suffix must be a non-empty string, "
                            f"got {forbid_suffix!r}"
                        )
                    normalized[key]["forbid_suffix"] = forbid_suffix
            elif kind == "enum":
                raw_values = info.get("values")
                if raw_values is None:
                    raise ValueError(
                        f"field_schema[{key!r}] is enum but has no 'values'"
                    )
                try:
                    values_set = {str(v) for v in raw_values}
                except TypeError as exc:
                    raise ValueError(
                        f"field_schema[{key!r}].values is not iterable: {exc}"
                    ) from exc
                if not values_set:
                    raise ValueError(
                        f"field_schema[{key!r}].values is empty -- declaring an "
                        f"empty enum would make the validator reject every candidate"
                    )
                normalized[key] = {"kind": "enum", "values": values_set}
            else:
                raise ValueError(
                    f"field_schema[{key!r}].kind must be 'copy' or 'enum', got {kind!r}"
                )
        return normalized

    @staticmethod
    def _build_json_field_validator(
        seed_examples: list[Example],
        field_kinds: Optional[dict[str, dict]] = None,
    ) -> Optional[Callable[[Example], bool]]:
        """Flat JSON-object answers with a per-key classification (see
        `_detect_json_field_kinds` for the inference path, or pass an
        explicit `field_kinds` to override inference -- typically forwarded
        from `amplify(..., field_schema=...)`): each key independently
        required to either be a literal substring of the candidate's query
        (`"copy"` kind) or a member of the closed set of values declared for
        that field (`"enum"` kind). Handles answer schemas where different
        examples use different SUBSETS of keys (e.g. agent_scope's
        `create_agent` action has no `resource` field) -- something
        `_build_copy_validator`'s uniform-token-length-template requirement
        cannot express.

        `field_kinds` resolution order: if supplied (not None), it is used
        AS-IS -- the inference path (`_detect_json_field_kinds`) is NOT
        called for any key covered by an explicit declaration. If None,
        falls back to `_detect_json_field_kinds(seed_examples)`, which
        preserves the original behavior for callers that don't yet declare
        a schema.

        A candidate is valid iff: (a) its answer parses as a JSON object, and
        (b) EVERY key present in it is a recognized key from `field_kinds`,
        with a value satisfying that key's kind. A key not seen in
        `field_kinds` (whether inferred or declared) is rejected outright --
        an unrecognized field is as unverifiable as an unseen character was
        for the substitution validator, and gets the same decline-to-reject
        treatment, not a silent pass.

        Note: when `field_kinds` is supplied but its key set doesn't cover
        what the seeds actually use (e.g. a declared schema omits a field
        the seeds do contain), the validator will reject every candidate
        that has that omitted field -- which is exactly the desired strict
        behavior, and matches the "unrecognized key -- unverifiable, reject"
        contract documented above.
        """
        if field_kinds is None:
            field_kinds = FrozenCore._detect_json_field_kinds(seed_examples)
        if field_kinds is None:
            return None

        def validate(candidate: Example) -> bool:
            try:
                d = json.loads(candidate.answer)
            except (json.JSONDecodeError, ValueError):
                return False
            if not isinstance(d, dict):
                return False
            for key, value in d.items():
                kind_info = field_kinds.get(key)
                if kind_info is None:
                    return False  # unrecognized key -- unverifiable, reject
                value_str = str(value)
                if kind_info["kind"] == "copy":
                    if not FrozenCore._json_value_is_copied(value_str, candidate.query):
                        return False
                    forbidden = kind_info.get("forbid_suffix")
                    if forbidden and value_str.endswith(forbidden):
                        return False  # non-canonical spelling of a copy value
                else:  # "enum"
                    if value_str not in kind_info["values"]:
                        return False
            return True

        return validate

    @staticmethod
    def _render_closed_field_hints(field_kinds: Optional[dict[str, dict]]) -> Optional[str]:
        """Render an explicit, mechanically-derived enumeration of any
        closed-enum JSON fields (see `_detect_json_field_kinds`) into prompt
        text, for injection into the amplify generation prompt.

        This is NOT a reintroduction of the removed verbal `rule` parameter
        (see `prompts.render_amplify_generate_prompt`'s docstring/comment for
        why that was stripped -- a wrong PARAPHRASE of the pattern measurably
        hurt yield). This is categorically different: a literal, exhaustive
        list of values mechanically read off the seeds themselves, not an
        interpretation of them. Confirmed this session: without ANY mention
        that `action`-like fields are closed, the generator free-associates
        plausible new categories for novel-sounding queries (e.g. invented
        `"modify_logging_level"`, `"reset_scope"` actions never in the seeds)
        -- not because it can't respect a closed set, but because nothing in
        the prompt told it one exists. Stating the exact closed set is a
        fact, not a guess about the rule; the earlier rule-stripping finding
        doesn't apply here.
        """
        if not field_kinds:
            return None
        enum_lines = [
            f'- "{key}" must be exactly one of: {", ".join(sorted(info["values"]))} '
            f"-- do not invent new values for this field"
            for key, info in sorted(field_kinds.items())
            if info["kind"] == "enum"
        ]
        suffix_lines = [
            f'- "{key}" must be the bare name exactly as the worked examples show it: '
            f'never end it with "{info["forbid_suffix"]}" '
            f'(if the query says "X{info["forbid_suffix"]}", the "{key}" value is "X")'
            for key, info in sorted(field_kinds.items())
            if info["kind"] == "copy" and info.get("forbid_suffix")
        ]
        if not enum_lines and not suffix_lines:
            return None
        parts = []
        if enum_lines:
            parts.append(
                "Some fields in these worked examples are a CLOSED set of exact values, "
                "not free text:\n" + "\n".join(enum_lines) + "\n"
                "Every other value must be copied verbatim from the query -- do not "
                "reformat, abbreviate, or normalize copied values (e.g. keep spacing, "
                "punctuation, and casing exactly as they appear in the query)."
            )
        if suffix_lines:
            parts.append("Canonical spelling of copied values:\n" + "\n".join(suffix_lines))
        return "\n".join(parts)

    def _self_consistency_check(self, rule: str, seed_block: str, example: Example) -> bool:
        """Re-prompt the core to apply the rule to a generated query and check
        it reproduces the generated answer exactly. This is the filter that
        catches generation errors/hallucinated pairs before they become
        training data.

        Grounded in the worked (seed) examples, not just the rule text --
        the rule text alone can be an inaccurate restatement even when the
        core's example-following behavior is correct (see the note above
        AMPLIFY_RULE_SYSTEM_PROMPT in prompts.py for the measured finding
        that motivated this)."""
        prompt = prompts.render_amplify_check_prompt(rule, seed_block, example.query)
        raw = self.generate(prompt, temperature=0.0, max_new_tokens=64)
        return raw.strip() == example.answer.strip()

    @staticmethod
    def _extract_code_block(raw: str) -> str:
        """Pull code out of ```python ... ``` / ``` ... ``` fences; falls back
        to the raw text if no fence is present (some generations omit it
        despite instructions).

        When reasoning is allowed before the code (see
        CODE_SYNTHESIS_SYSTEM_PROMPT), the model sometimes shows its own small
        inline fenced snippets WHILE deriving a constant (e.g. a single
        `shift_xi = ord('i') - ord('x')` expression) before the real, complete
        function -- taking the FIRST fence then grabs a fragment, not the
        answer (confirmed: this silently produced a harness false-negative in
        an instrumented diagnostic, 2026-07-22). Collect every fenced block
        instead and prefer the last one that actually defines `transform`;
        only fall back to the last fence (or raw text) if none do."""
        text = raw.strip()
        fences: list[str] = []
        pos = 0
        while True:
            start = text.find("```", pos)
            if start == -1:
                break
            first_newline = text.find("\n", start)
            if first_newline == -1:
                break
            end = text.find("```", first_newline)
            if end == -1:
                fences.append(text[first_newline + 1 :].strip())
                break
            fences.append(text[first_newline + 1 : end].strip())
            pos = end + 3

        if not fences:
            return text

        for block in reversed(fences):
            if re.search(r"^\s*def\s+transform\s*\(", block, re.MULTILINE):
                return block
        return fences[-1]

    def _synthesize_program(
        self,
        seed_block: str,
        seed_examples: list[Example],
        max_attempts: int = 3,
    ) -> tuple[Optional[Callable[[str], str]], int, Optional[str]]:
        """Try to write a `transform(query) -> answer` function and validate
        it EXACTLY against all K user seeds, in the sandbox (organism.core.
        sandbox). Up to `max_attempts` tries; each retry sees the previous
        code plus exactly which seeds it got wrong and what it produced
        instead. Returns (validated_fn_or_None, attempts_used, last_code_text).

        Deliberately never sees the amplify()-inferred rule text -- see
        prompts.render_code_synthesis_prompt's docstring for why.
        """
        previous_code: Optional[str] = None
        failure_block: Optional[str] = None
        last_code: Optional[str] = None
        # Exact Python literal reprs of the seeds -- lets the synthesized code
        # derive any numeric constant via a literal arithmetic expression
        # (e.g. `6752.50 / 1825`) that PYTHON evaluates exactly at runtime,
        # rather than the core having to state or estimate the constant's
        # value itself (the same mental-arithmetic gap the constant would
        # otherwise depend on).
        seed_literals = "[\n" + ",\n".join(
            f"    ({e.query!r}, {e.answer!r})" for e in seed_examples
        ) + "\n]"

        for attempt in range(1, max_attempts + 1):
            prompt = prompts.render_code_synthesis_prompt(
                seed_block, seed_literals, previous_code, failure_block
            )
            temperature = 0.0 if attempt == 1 else 0.5  # deterministic first try, vary on retry
            # 1500, not 400: confirmed via an instrumented diagnostic (2026-07-22)
            # that allowing brief reasoning before the code (needed for correct
            # cipher/derivation mechanics) means 400-700 tokens frequently ran out
            # mid-function (unclosed parens, unterminated strings) before the code
            # completed -- a harness truncation bug, not a model capability limit.
            _amplify_progress(mode="code_synthesis", attempt=attempt, max_attempts=max_attempts)
            raw = self.generate(prompt, temperature=temperature, max_new_tokens=1500)
            code = self._extract_code_block(raw)
            last_code = code

            try:
                fn = sandbox.compile_sandboxed_function(code, "transform")
            except sandbox.SandboxError as exc:
                previous_code, failure_block = code, f"Code failed to compile/execute: {exc}"
                continue

            mismatches = []
            for ex in seed_examples:
                try:
                    got = sandbox.call_with_timeout(fn, ex.query, timeout_s=1.0)
                except Exception as exc:  # noqa: BLE001 -- report any failure as a mismatch, not a crash
                    got = f"<error: {exc}>"
                if got != ex.answer:
                    mismatches.append((ex.query, ex.answer, got))

            if not mismatches:
                return fn, attempt, code

            previous_code = code
            failure_block = "\n".join(
                f'Input: "{q}" -> expected "{exp}", got "{got}"' for q, exp, got in mismatches
            )

        return None, max_attempts, last_code

    def _amplify_code_mode(
        self,
        rule: str,
        seed_block: str,
        fn: Callable[[str], str],
        code: str,
        attempts: int,
        n_target: int,
        batch_size: int,
        tokens_per_pair: int,
        max_overgeneration_factor: float,
        seen_queries: set[str],
        max_consecutive_empty_batches: int = 5,
    ) -> AmplifyResult:
        """Once `fn` is validated against every seed, only NEW query strings
        are needed -- the program computes guaranteed-correct answers, so
        there is no self-consistency check here at all (checking is exact
        execution, not the core's judgment). Reuses `_generate_batch` purely
        as a query-diversity source; its own attempted "answer" field is
        discarded and recomputed via `fn`.

        A batch that parses to zero examples is SKIPPED, not fatal -- a
        stochastic generator occasionally producing unparseable output is
        expected, and giving up on the entire n_target the instant that
        happens (the previous behavior) meant a single bad batch could
        starve the whole accumulate-to-floor loop regardless of how large
        n_target was escalated to. Only `max_consecutive_empty_batches` in a
        row (a persistent, not transient, failure) actually stops the loop."""
        survivors: list[Example] = []
        n_generated = 0
        max_generated = int(n_target * max_overgeneration_factor)
        consecutive_empty_batches = 0
        batch_failures: list[dict] = []
        div = self._diversity()
        vf = self._value_fill()
        collect = div.collect_target(n_target) if div is not None else n_target

        while len(survivors) < collect and n_generated < max_generated:
            if self.parallel_batches > 1:
                # Batched query generation (approved amplify() change): one generate_many
                # call returns `parallel_batches` batches; each is then processed in order
                # exactly as a sequential batch would be.
                raws = self.generate_many(self._wave_prompts(seed_block, batch_size, None, div), temperature=0.8,
                                          max_new_tokens=max(256, batch_size * tokens_per_pair + 100))
                wave = [(self._parse_json_pairs(r), r) for r in raws]
            else:
                wave = [self._generate_batch(rule, seed_block, batch_size, tokens_per_pair)]
            stop = False
            for batch, raw in wave:
                if not batch:
                    consecutive_empty_batches += 1
                    batch_failures.append({
                        "reason": self._classify_empty_batch_reason(raw),
                        "consecutive_count": consecutive_empty_batches,
                    })
                    if consecutive_empty_batches >= max_consecutive_empty_batches:
                        stop = True
                        break
                    continue
                consecutive_empty_batches = 0
                for ex in batch:
                    n_generated += 1
                    if ex.query in seen_queries:
                        continue
                    seen_queries.add(ex.query)
                    try:
                        answer = sandbox.call_with_timeout(fn, ex.query, timeout_s=1.0)
                    except Exception:  # noqa: BLE001 -- query didn't fit this program's parsing; skip it
                        continue
                    survivors.append(Example(query=ex.query, answer=answer))
                    if len(survivors) >= collect:
                        stop = True
                        break
                if stop or n_generated >= max_generated:
                    break
            _amplify_progress(mode="code", generated=n_generated, kept=len(survivors), target=n_target)
            if stop:
                break

        survival_rate = len(survivors) / n_generated if n_generated else 0.0
        if div is not None:
            survivors = div.select(survivors, n_target)
        if vf is not None:
            survivors = vf.apply(survivors, lambda q: sandbox.call_with_timeout(fn, q, timeout_s=1.0), seen_queries)
        return AmplifyResult(
            rule=rule,
            examples=survivors,
            n_requested=n_target,
            n_generated=n_generated,
            n_survived=len(survivors),
            survival_rate=survival_rate,
            mode="code",
            synthesis_attempts=attempts,
            code=code,
            batch_failures=batch_failures,
        )

    def _amplify_direct_mode(
        self,
        rule: str,
        seed_block: str,
        n_target: int,
        batch_size: int,
        tokens_per_pair: int,
        max_overgeneration_factor: float,
        seen_queries: set[str],
        synthesis_attempts: int,
        last_code: Optional[str],
        structural_validator: Optional[Callable[[Example], bool]] = None,
        closed_field_hints: Optional[str] = None,
        max_consecutive_empty_batches: int = 5,
    ) -> AmplifyResult:
        """The original (pre-code-mode) behavior: batched generation with
        seeds in context, then a survival check grounded in the worked seed
        examples. Fallback for fuzzy/linguistic skills not expressible as a
        short program, or when code synthesis never validated against all K
        seeds within the attempt budget.

        If `structural_validator` is provided (built once from the seeds by
        FrozenCore._build_structural_validator -- only for skills whose
        answers are a fixed template with copied-from-query value slots),
        it's used instead of the LLM-based self-consistency check: a
        microsecond deterministic check instead of one full generation call
        per candidate. This is the dominant cost at large n_target -- see
        _build_structural_validator's docstring.

        `closed_field_hints`, if provided (see _render_closed_field_hints),
        is forwarded into the generation prompt so the generator itself stops
        inventing new values for closed-enum fields, instead of relying
        entirely on the validator to reject them after the fact -- confirmed
        this session that without it, most generated candidates for a
        closed-enum skill are wasted on invented out-of-set actions.

        A batch that parses to zero examples is SKIPPED, not fatal -- see
        _amplify_code_mode's docstring for why (same fix, same reasoning).
        Confirmed as a real production bug this session: an escalated
        re-amplify targeting 1500 examples stopped after generating only 61
        total candidates because the 4th batch came back unparseable and the
        old `break` abandoned the entire remaining budget. Only
        `max_consecutive_empty_batches` in a row now stops the loop."""
        survivors: list[Example] = []
        n_generated = 0
        max_generated = int(n_target * max_overgeneration_factor)
        consecutive_empty_batches = 0
        batch_failures: list[dict] = []
        self._diversity()  # raises if amplify_diversity is set but this would run the sequential path
        self._value_fill()  # likewise for amplify_value_fill

        if self.parallel_batches > 1:
            return self._amplify_direct_mode_batched(
                rule, seed_block, n_target, batch_size, tokens_per_pair, max_generated, seen_queries,
                synthesis_attempts, last_code, structural_validator, closed_field_hints,
                max_consecutive_empty_batches,
            )

        while len(survivors) < n_target and n_generated < max_generated:
            batch, raw = self._generate_batch(
                rule, seed_block, batch_size, tokens_per_pair,
                closed_field_hints=closed_field_hints,
            )
            if not batch:
                consecutive_empty_batches += 1
                batch_failures.append({
                    "reason": self._classify_empty_batch_reason(raw),
                    "consecutive_count": consecutive_empty_batches,
                })
                if consecutive_empty_batches >= max_consecutive_empty_batches:
                    break  # persistent, not transient -- stop rather than spin forever
                continue
            consecutive_empty_batches = 0
            for ex in batch:
                n_generated += 1
                if ex.query in seen_queries:
                    continue
                seen_queries.add(ex.query)
                is_valid = (
                    structural_validator(ex)
                    if structural_validator is not None
                    else self._self_consistency_check(rule, seed_block, ex)
                )
                if is_valid:
                    survivors.append(ex)
                    if len(survivors) >= n_target:
                        break
            _amplify_progress(mode="direct", generated=n_generated, kept=len(survivors), target=n_target)

        survival_rate = len(survivors) / n_generated if n_generated else 0.0
        return AmplifyResult(
            rule=rule,
            examples=survivors,
            n_requested=n_target,
            n_generated=n_generated,
            n_survived=len(survivors),
            survival_rate=survival_rate,
            mode="direct",
            synthesis_attempts=synthesis_attempts,
            code=last_code,
            batch_failures=batch_failures,
        )

    def _amplify_direct_mode_batched(
        self, rule, seed_block, n_target, batch_size, tokens_per_pair, max_generated, seen_queries,
        synthesis_attempts, last_code, structural_validator, closed_field_hints, max_consecutive_empty_batches,
    ) -> AmplifyResult:
        """Same acceptance logic as the sequential loop above, in waves: each wave asks
        for `parallel_batches` generation batches in ONE generate_many() call, then runs
        every candidate's self-consistency check in ONE more call (skipped when a
        structural validator applies). Candidates are then accepted strictly in order with
        the same dedup / validity / stop rules, so the only differences from sequential
        are (a) different random draws and (b) work done past the target in the last
        wave, which is discarded and reported in `wasted_*`. Approved change to the
        [LOCKED] amplify() for the core-managed lifecycle task (vLLM speed)."""
        survivors: list[Example] = []
        n_generated = 0
        consecutive_empty_batches = 0
        batch_failures: list[dict] = []
        gen_prompt = prompts.render_amplify_generate_prompt(seed_block, batch_size, closed_field_hints=closed_field_hints)
        gen_tokens = max(256, batch_size * tokens_per_pair + 100)
        stop = False
        div = self._diversity()
        vf = self._value_fill()
        collect = div.collect_target(n_target) if div is not None else n_target
        while not stop and len(survivors) < collect and n_generated < max_generated:
            wave_prompts = ([gen_prompt] * self.parallel_batches if div is None
                            else self._wave_prompts(seed_block, batch_size, closed_field_hints, div))
            raws = self.generate_many(wave_prompts, temperature=0.8, max_new_tokens=gen_tokens)
            batches = [(self._parse_json_pairs(raw), raw) for raw in raws]
            fresh: list[Example] = []
            wave_seen: set[str] = set()
            for batch, _ in batches:
                for ex in batch:
                    if ex.query not in seen_queries and ex.query not in wave_seen:
                        wave_seen.add(ex.query)
                        fresh.append(ex)
            if structural_validator is not None:
                verdicts = {ex.query: structural_validator(ex) for ex in fresh}
            else:
                checks = [prompts.render_amplify_check_prompt(rule, seed_block, ex.query) for ex in fresh]
                outs = self.generate_many(checks, temperature=0.0, max_new_tokens=64) if checks else []
                verdicts = {ex.query: out.strip() == ex.answer.strip() for ex, out in zip(fresh, outs)}
            for batch, raw in batches:
                if not batch:
                    consecutive_empty_batches += 1
                    batch_failures.append({"reason": self._classify_empty_batch_reason(raw),
                                           "consecutive_count": consecutive_empty_batches})
                    if consecutive_empty_batches >= max_consecutive_empty_batches:
                        stop = True
                        break
                    continue
                consecutive_empty_batches = 0
                for ex in batch:
                    n_generated += 1
                    if ex.query in seen_queries:
                        continue
                    seen_queries.add(ex.query)
                    if verdicts.get(ex.query):
                        survivors.append(ex)
                        if len(survivors) >= collect:
                            stop = True
                            break
                if stop or n_generated >= max_generated:
                    break
            _amplify_progress(mode="direct", generated=n_generated, kept=len(survivors), target=n_target,
                              wave_batches=len(batches))
        survival_rate = len(survivors) / n_generated if n_generated else 0.0
        if div is not None:
            survivors = div.select(survivors, n_target)
        if vf is not None:
            survivors = vf.apply(survivors, None, seen_queries)
        return AmplifyResult(
            rule=rule, examples=survivors, n_requested=n_target, n_generated=n_generated,
            n_survived=len(survivors), survival_rate=survival_rate, mode="direct",
            synthesis_attempts=synthesis_attempts, code=last_code, batch_failures=batch_failures,
        )

    # ------------------------------------------------------------------
    # amplify() -- Phase 3 (Amplification + full loop); two-mode per
    # ORGANISM-SPEC.md section 4 [LOCKED]: code synthesis first, direct
    # generate-and-self-consistency-check as fallback. The harness must
    # never substitute oracle/programmatic seed data for this loop -- if
    # neither mode amplifies a skill, that is the reported result.
    # ------------------------------------------------------------------
    def amplify(
        self,
        seed_examples: list[Example],
        n_target: int,
        # 40, not the previous 20: each batch is ONE sequential model.generate()
        # call producing a JSON array of `batch_size` pairs (not `batch_size`
        # separate calls) -- raising this amortizes the fixed per-call prefill
        # cost (seed_block + rule + hints) over more survivors per call,
        # reducing the total number of sequential generate() calls needed to
        # reach a large escalated n_target. Confirmed necessary this session:
        # reaching DATA_INSUFFICIENT_RETRY_TARGET=1500 at ~20% survival needs
        # ~7500 generated candidates -- at batch_size=20 that's ~375 sequential
        # calls, which is what pushed a single re-amplify round past a 3600s
        # SSH budget. This does NOT reduce total decode work (that scales with
        # total tokens generated regardless of chunking) -- only the per-call
        # fixed overhead. Bug 2's batch_failures/_classify_empty_batch_reason
        # instrumentation will show directly if a longer per-call generation
        # increases the truncated_unrecoverable rate; revisit this value if so.
        batch_size: int = 40,
        max_overgeneration_factor: float = 3.0,
        rule_override: Optional[str] = None,
        max_code_attempts: int = 3,
        field_schema: Optional[dict[str, dict]] = None,
        extra_seen_queries: Optional[Iterable[str]] = None,
    ) -> AmplifyResult:
        """Amplify K seed examples into up to n_target synthetic pairs.

        Returns an AmplifyResult (rule + survivors + survival-rate stats,
        plus which mode produced them), a superset of the spec's literal
        `list[Example]` -- the orchestrator's confirm/correct flow (section 7
        step 5) needs the stated rule alongside the generated pairs.

        1. State the inferred rule in plain language -- unless `rule_override`
           is given, in which case that text is used verbatim instead of
           re-inferring (lets the orchestrator's re-amplify-once step reuse
           the user's own correction rather than re-inferring the same rule).
        2. Try code mode: ask the core to write a `transform(query) -> answer`
           function, validate it EXACTLY against all K seeds in a sandbox (up
           to `max_code_attempts` tries, each seeing the previous failure).
           On success, every generated pair's answer is computed by the
           validated program -- perfect ground truth, no self-consistency
           check needed.
        3. If code mode never validates, fall back to direct mode: batched
           generation at temperature 0.8 with seeds in context, then
           self-consistency filtering grounded in the worked examples.
        4. Either mode dedupes by query and stops once n_target survivors are
           collected or the overgeneration budget (`max_overgeneration_factor`
           * n_target attempted generations) is exhausted, whichever first.

        `field_schema` (optional, default None): an explicit per-JSON-key
        declaration of the skill's answer structure, alternative to letting
        the pipeline infer it from seed repeat-statistics. Same shape as
        `_detect_json_field_kinds`'s return value, e.g.:

          {
            "action": {"kind": "enum", "values": {"grant_scope", "revoke_scope", ...}},
            "agent":  {"kind": "copy"},
            ...
          }

        When provided, it is normalized via `_normalize_field_schema`
        (iterables accepted for `values`, internally stored as a `set[str]`)
        and used AS-IS for both the JSON-field validator and the closed-set
        prompt hints -- `_detect_json_field_kinds` is NOT consulted for any
        key covered by the declaration. When None (the default), today's
        exact behavior is preserved: `_detect_json_field_kinds` is called and
        its result (or its decline-to-None decision) drives the validator +
        hints. Use this to declare closed-enum fields whose values don't
        happen to repeat enough in the seeds for the inference path to
        trust them (the documented A2 motivation -- agent_scope's `access` is
        `{read, write}` but each only occurs once across the 10 seeds, so
        inference would (and does) misclassify it as a free copy field).
        """
        seed_block = self._render_seed_block(seed_examples)
        rule = rule_override if rule_override is not None else self._infer_rule(seed_block)
        tokens_per_pair = self._estimate_tokens_per_pair(seed_examples) 
        seen_queries: set[str] = {e.query for e in seed_examples}
        if extra_seen_queries:
            seen_queries |= set(extra_seen_queries)

        # Resolve field_kinds ONCE per call: if the caller declared an
        # explicit schema, normalize and use it as-is (skipping
        # _detect_json_field_kinds entirely -- that's the whole point of the
        # declaration, per A2 in docs/plans/agent-scope-demo-validation.md).
        # Otherwise fall back to the inference path unchanged.
        if field_schema is not None:
            resolved_field_kinds: Optional[dict[str, dict]] = (
                self._normalize_field_schema(field_schema)
            )
        else:
            resolved_field_kinds = self._detect_json_field_kinds(seed_examples)

        div = self._diversity()
        if div is not None:
            div.begin(self, seed_examples, n_target)
        vf = self._value_fill()
        if vf is not None:
            vf.begin(seed_examples)

        sup = self._input_supply()
        if sup is not None:
            sup.begin(fresh=not extra_seen_queries)

        if sup is not None and sup.method == "direct":   # Ep114: the core chose to read every input itself
            fn, attempts, code = None, 0, None
        else:
            fn, attempts, code = self._synthesize_program(seed_block, seed_examples, max_code_attempts)
        if sup is not None:
            sv = None if fn is not None else self._build_structural_validator(seed_examples, field_kinds=resolved_field_kinds)
            return sup.amplify(self, rule, seed_block, fn, sv, code, attempts, n_target, seen_queries)
        if fn is not None:
            return self._amplify_code_mode(
                rule, seed_block, fn, code, attempts, n_target, batch_size,
                tokens_per_pair, max_overgeneration_factor, seen_queries,
            )

        # Pass the resolved field_kinds through to the structural validator
        # so the JSON-field strategy uses the same declared (or inferred)
        # schema -- no second, divergent inference call under the hood.
        # If resolved_field_kinds is None (e.g. inference declined and no
        # declaration was given), the dispatcher still works: the copy and
        # substitution strategies ignore field_kinds, and the JSON-field
        # strategy just falls back to its own inference, same as before.
        structural_validator = self._build_structural_validator(
            seed_examples, field_kinds=resolved_field_kinds
        )
        # Reuses the same per-key classification the JSON-field validator (if
        # any) is built from, purely to render an explicit closed-set
        # enumeration into the generation prompt -- see
        # _render_closed_field_hints's docstring for why this differs from
        # the removed verbal `rule`. Computed even when the JSON-field
        # validator itself declined to activate (e.g. a different structural
        # strategy won instead), since the hint is independently useful to
        # the generator regardless of which validator ends up filtering.
        closed_field_hints = self._render_closed_field_hints(resolved_field_kinds)
        return self._amplify_direct_mode(
            rule, seed_block, n_target, batch_size, tokens_per_pair,
            max_overgeneration_factor, seen_queries, attempts, code,
            structural_validator=structural_validator,
            closed_field_hints=closed_field_hints,
        )

    # ------------------------------------------------------------------
    # describe_skill() -- capability card description for a newly-acquired organ
    # ------------------------------------------------------------------
    def describe_skill(self, seed_examples: list[Example]) -> str:
        """A short, routing-oriented description of the skill demonstrated by
        seed_examples -- deliberately NOT the amplify() rule text (see the note
        above prompts.CARD_DESCRIPTION_SYSTEM_PROMPT for the measured finding
        that motivated keeping these separate)."""
        seed_block = self._render_seed_block(seed_examples)
        prompt = prompts.render_card_description_prompt(seed_block)
        return self.generate(prompt, temperature=0.0, max_new_tokens=64).strip()

    # ------------------------------------------------------------------
    # consolidate() -- stub; not needed for the proof (ORGANISM-SPEC.md section 4)
    # ------------------------------------------------------------------
    def consolidate(self, query: str, organ_answers: dict[str, str]) -> str:
        """Multi-organ merge. v1: single-organ answers pass through untouched."""
        if len(organ_answers) == 1:
            return next(iter(organ_answers.values()))
        raise NotImplementedError(
            "Multi-organ consolidation is a stub in v1 -- not needed for the proof "
            "(ORGANISM-SPEC.md section 4)."
        )
