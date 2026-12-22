"""All prompt templates for FrozenCore, in one place, versioned.

Bump PROMPTS_VERSION whenever any template text changes so eval runs can be
correlated with the exact prompt wording that produced them.
"""

import re
from collections.abc import Sequence
from typing import Optional

PROMPTS_VERSION = "v2.17.0"  # experiment loop; label evidence; full training runs the planned epochs


# ---------------------------------------------------------------------------
# route() -- binary-decomposed card matching [LOCKED, empirically derived]
# ---------------------------------------------------------------------------
# CARD_MATCH: one card in context, one YES/NO judgment. This is what route()
# calls once per shortlisted card (ORGANISM-SPEC.md section 4). Replaces an
# earlier N-way "menu" router (still kept below as ROUTE_* for route_menu(),
# used only for the Phase 4 ablation) after a measured Phase 2 finding: with
# 2 semantically-similar cards in one prompt, menu routing accuracy dropped
# from ~97% (either card alone) to 83% purely from the core getting more
# conservative -- never a wrong route, just excess UNKNOWN. Decomposing into
# independent single-card judgments keeps per-decision difficulty constant as
# the organ population grows, which the menu approach does not.

CARD_MATCH_SYSTEM_PROMPT = """You are a strict capability-matching function. You are \
given ONE capability card describing a tiny specialist model ("organ") and a user \
query. Decide whether this organ's capability plausibly covers the query.

Rules:
- Output EXACTLY one word: YES or NO.
- Only answer YES if the query clearly matches the card's description and I/O format.
- If unsure, answer NO.
- Do not answer the query yourself. Do not add explanation or punctuation."""

CARD_MATCH_FEWSHOT_EXAMPLES = """Example 1:
Capability card:
- name: rot13_cipher
  description: Encodes English text using the ROT13 letter substitution.
  example_queries: ["Encode 'hello' in the cipher", "Apply rot13 to 'attack at dawn'"]
  io_format: input: plain text instruction; output: encoded string only

Query: "Encode the word 'banana' with rot13"
Output:
YES

Example 2:
Capability card:
- name: rot13_cipher
  description: Encodes English text using the ROT13 letter substitution.
  example_queries: ["Encode 'hello' in the cipher", "Apply rot13 to 'attack at dawn'"]
  io_format: input: plain text instruction; output: encoded string only

Query: "What's the capital of France?"
Output:
NO
"""

CARD_MATCH_PROMPT_TEMPLATE = """{system}

{fewshot}
Now the real task.

Capability card:
{card_block}

Query: "{query}"
Output:
"""


def render_card_match_prompt(query: str, card_block: str) -> str:
    return CARD_MATCH_PROMPT_TEMPLATE.format(
        system=CARD_MATCH_SYSTEM_PROMPT,
        fewshot=CARD_MATCH_FEWSHOT_EXAMPLES,
        card_block=card_block,
        query=query,
    )


# DISAMBIGUATE: only reached when 2+ cards independently said YES. No UNKNOWN
# option here -- we already know one of these organs matches; the only
# question is which. Malformed output falls back to the tied candidate with
# the highest retrieval similarity (ORGANISM-SPEC.md section 4/6) and is
# logged as an ambiguous_routing event.

DISAMBIGUATE_SYSTEM_PROMPT = """You are given a user query and two or more capability \
cards, each of which independently matched this query. Decide which ONE organ is the \
single best fit.

Rules:
- Output EXACTLY one line: "ORGAN: <name>", naming exactly one of the given organs.
- Do not output anything else."""

DISAMBIGUATE_PROMPT_TEMPLATE = """{system}

Capability cards:
{cards_block}

Query: "{query}"
Output:
"""


def render_disambiguate_prompt(query: str, cards_block: str) -> str:
    return DISAMBIGUATE_PROMPT_TEMPLATE.format(
        system=DISAMBIGUATE_SYSTEM_PROMPT,
        cards_block=cards_block,
        query=query,
    )


# ---------------------------------------------------------------------------
# route_menu() -- N-way menu routing, Phase 4 ablation only
# ---------------------------------------------------------------------------
# Kept only to produce the "menu vs. decomposed routing accuracy as organ
# count grows" ablation chart in Phase 4. Not used by the orchestrator or any
# acceptance criterion -- route() (above) is what those use.

ROUTE_SYSTEM_PROMPT = """You are a strict routing function. You are given a list of \
"capability cards" describing tiny specialist models ("organs") and a user query. \
Decide which organ, if any, can answer the query.

Rules:
- Output EXACTLY one line, nothing else: either "ORGAN: <name>" or "UNKNOWN".
- Only route to an organ if the query clearly matches its description and I/O format.
- If no organ matches, or you are unsure, output "UNKNOWN". Do not guess.
- Do not answer the query yourself. Do not add explanation, punctuation, or extra lines."""

ROUTE_FEWSHOT_EXAMPLES = """Example 1:
Capability cards:
- name: rot13_cipher
  description: Encodes English text using the ROT13 letter substitution.
  example_queries: ["Encode 'hello' in the cipher", "Apply rot13 to 'attack at dawn'"]
  io_format: input: plain text instruction; output: encoded string only

Query: "Encode the word 'banana' with rot13"
Output:
ORGAN: rot13_cipher

Example 2:
Capability cards:
- name: rot13_cipher
  description: Encodes English text using the ROT13 letter substitution.
  example_queries: ["Encode 'hello' in the cipher", "Apply rot13 to 'attack at dawn'"]
  io_format: input: plain text instruction; output: encoded string only

Query: "What's the capital of France?"
Output:
UNKNOWN
"""

ROUTE_PROMPT_TEMPLATE = """{system}

{fewshot}
Now the real task.

Capability cards:
{cards_block}

Query: "{query}"
Output:
"""


def render_route_prompt(query: str, cards_block: str) -> str:
    return ROUTE_PROMPT_TEMPLATE.format(
        system=ROUTE_SYSTEM_PROMPT,
        fewshot=ROUTE_FEWSHOT_EXAMPLES,
        cards_block=cards_block,
        query=query,
    )


# ---------------------------------------------------------------------------
# verify()
# ---------------------------------------------------------------------------
# Exploits the verify-vs-predict asymmetry: judging an answer's plausibility
# is easier and more reliable for a frozen LLM than generating the answer
# itself or predicting its own knowledge boundary in advance.

VERIFY_SYSTEM_PROMPT = """You are a strict verifier. You are given a capability card \
describing what a specialist model ("organ") is supposed to do, the user's query, and \
the organ's answer. Judge only whether the answer is PLAUSIBLY RESPONSIVE to the query \
given the organ's stated capability -- not whether it is factually the single correct \
answer. Output EXACTLY one word: YES or NO."""

VERIFY_PROMPT_TEMPLATE = """{system}

Capability card:
{card_block}

Query: "{query}"
Organ answer: "{answer}"

Is this answer plausibly responsive to this query, given this organ's capability card?
Output YES or NO:
"""


def render_verify_prompt(query: str, answer: str, card_block: str) -> str:
    return VERIFY_PROMPT_TEMPLATE.format(
        system=VERIFY_SYSTEM_PROMPT,
        card_block=card_block,
        query=query,
        answer=answer,
    )


# ---------------------------------------------------------------------------
# amplify()
# ---------------------------------------------------------------------------
# Step 1: state the inferred rule in plain language.
# Step 2: generate new (query, answer) pairs following that rule, in batches.
# Step 3 (self-consistency filter, separate prompt below): re-apply the rule
# to each generated query and check it reproduces the answer -- grounded in
# the same worked (seed) examples used for generation, not the rule text
# alone. Phase 3 testing found the core's verbal rule restatement can be
# inaccurate/garbled (e.g. "add 5 years, shift month by 1" for a pure
# day/month/year reorder) even when its direct example-following behavior is
# correct, because generation has the seed examples in context to
# pattern-match against while the original consistency-check prompt had only
# the (possibly wrong) rule text. This collapsed survival rate to ~3% on a
# real skill (vs ~27% in isolated testing with a cleaner rule). Including the
# worked examples in the consistency-check prompt too, with an explicit
# "trust the examples over the rule text if they conflict" instruction, fixes
# this the same way binary-decomposed routing fixed the menu-router finding:
# ground the check in the evidence the model is actually reliable at, not in
# an intermediate verbal abstraction it isn't reliable at producing.

AMPLIFY_RULE_SYSTEM_PROMPT = """You are inferring a hidden transformation rule from a \
small number of input -> output examples. State the rule precisely and generally, in \
plain language, so that it could be applied mechanically to new inputs. Do not include \
any input/output pairs in your answer -- only the rule description."""

AMPLIFY_RULE_PROMPT_TEMPLATE = """{system}

Examples:
{seed_block}

State the inferred rule in one or two sentences:
"""


def render_amplify_rule_prompt(seed_block: str) -> str:
    return AMPLIFY_RULE_PROMPT_TEMPLATE.format(
        system=AMPLIFY_RULE_SYSTEM_PROMPT,
        seed_block=seed_block,
    )


# ---------------------------------------------------------------------------
# amplify() code-synthesis mode [LOCKED, ORGANISM-SPEC.md section 4]
# ---------------------------------------------------------------------------
# Tried FIRST, before the direct generate-and-self-consistency-check mode
# below. Empirical motivation: at 1.5B scale the core categorically cannot
# COMPUTE certain transforms even with the rule and worked examples in
# context (measured 0/59 correct on a mod-26 character shift, 0/38 correct on
# multi-digit-times-decimal multiplication) -- but writing the four lines of
# Python that perform that same computation is a different capability
# (pattern-matching over a massively-represented category of task, not
# mental arithmetic). Validating the synthesized function against all K user
# seeds, in a sandbox, exactly, means correctness becomes a deterministic
# fact about the program, not the core's opinion about its own output --
# which is also why this mode needs no self-consistency check at all: once
# validated, every answer the program produces for a NEW query is exactly
# correct by construction (barring a query the program can't parse, which is
# simply skipped, not silently wrong).

CODE_SYNTHESIS_SYSTEM_PROMPT = """You are writing a small, pure Python function that \
implements a transformation rule inferred from worked examples. The function must be \
named `transform`, take a single string argument (the exact query text, in the same \
style as the worked examples), and return a single string (the exact answer text).

Rules:
- Only use plain Python (string methods, arithmetic, loops, conditionals, comprehensions, \
f-strings). You may `import` these modules if needed: re, string, math, itertools, \
functools. Do not import anything else, and never use file I/O, network, subprocess, or \
the os/sys modules.
- The function receives the FULL query sentence, not a pre-extracted value. Look at the \
worked examples carefully: if the query wraps the relevant text or number inside other \
words (quotes, a sentence, punctuation), your function must extract exactly that part \
first (e.g. with a regex or string slicing) and apply the transformation ONLY to it -- \
never to the whole query string.
- If the rule involves a numeric constant (a ratio, factor, offset, or character shift), \
do NOT state its value from memory or estimate it -- you are not reliable at mental \
arithmetic on numbers this size. Instead, write the constant in your code as a literal \
arithmetic expression over two corresponding values taken directly from the worked \
examples below (e.g. the difference or ratio between one input value and its matching \
output value), so Python computes the exact value when the code runs, not you. Verify \
the same expression gives a consistent result against a second worked example before \
finalizing the function. Do not anchor on any specific number mentioned elsewhere in \
this prompt -- the only numbers that matter are the ones in the worked examples below.
- Reason BRIEFLY first (2-4 sentences, no more) about what transformation the worked \
examples demonstrate. Then output a single fenced Python code block containing the \
complete function definition (and any helper code it needs above it). Prioritize a \
complete, working function over long reasoning."""

CODE_SYNTHESIS_PROMPT_TEMPLATE = """{system}

Worked examples:
{seed_block}

The same worked examples as exact Python (query, answer) string literals, for copying \
numbers out of precisely:
{seed_literals}
{retry_block}
Write the `transform` function:
"""

CODE_SYNTHESIS_RETRY_TEMPLATE = """
Your previous attempt did not reproduce all worked examples exactly. Fix the bug.

Previous code:
{previous_code}

Failures (input -> expected vs. what your code actually produced):
{failure_block}
"""


def render_code_synthesis_prompt(
    seed_block: str,
    seed_literals: str,
    previous_code: str | None = None,
    failure_block: str | None = None,
) -> str:
    """Deliberately does NOT include the amplify()-inferred verbal rule: an
    instrumented diagnostic (2026-07-22) showed the core's own rule inference
    is often wrong even for trivial transforms (e.g. stating "reverse year
    and month" for a full DD-MM-YYYY reversal, or mislabeling which DSL token
    means multiply vs. sum) -- and code synthesis, unlike direct mode, has no
    self-consistency check to catch a synthesis run that follows the wrong
    rule instead of the worked examples. Dropping the rule text entirely
    removes that contamination path; the worked examples + seed_literals
    are the only signal, matching the grounding lesson in
    feedback_amplify_grounding.md."""
    retry_block = ""
    if previous_code is not None and failure_block is not None:
        retry_block = CODE_SYNTHESIS_RETRY_TEMPLATE.format(
            previous_code=previous_code, failure_block=failure_block
        )
    return CODE_SYNTHESIS_PROMPT_TEMPLATE.format(
        system=CODE_SYNTHESIS_SYSTEM_PROMPT,
        seed_block=seed_block,
        seed_literals=seed_literals,
        retry_block=retry_block,
    )


# ---------------------------------------------------------------------------
# amplify() direct mode -- fallback when code synthesis doesn't validate
# ---------------------------------------------------------------------------

AMPLIFY_GENERATE_SYSTEM_PROMPT = """You generate new training examples demonstrating a \
transformation pattern. The worked examples below are the AUTHORITATIVE ground truth for \
this pattern. Generate diverse, plausible new \
inputs (vary length, content, edge cases) that follow the SAME pattern as the worked \
examples, and compute their correct outputs by applying that pattern -- not by reasoning \
about the pattern in the abstract. Identify which parts of the worked examples vary from \
one example to another (e.g. values, order, phrasing, content) and which parts are \
identical across every single one of them (e.g. specific field names, labels, keywords, \
or other fixed identifiers/vocabulary). Only vary the parts that actually vary across \
the worked examples. Every part that is identical across ALL of the worked examples is \
part of the pattern's fixed, closed vocabulary -- it is NOT a placeholder or an example \
of a category, it is the literal exact text that must appear, unchanged, in every one of \
your generated examples too. Do not invent, substitute, or generalize to new field names, \
labels, or keywords beyond that fixed set, even if the surrounding values differ. Output \
ONLY a JSON list of {{"query": ..., "answer": ...}} \
objects, nothing else -- no markdown fences, no commentary. Output COMPACT JSON: the \
entire list on as few lines as possible, no pretty-printing or indentation -- this \
matters because your output is truncated at a fixed token budget, and indentation \
wastes tokens that should go toward completing the list."""

AMPLIFY_GENERATE_PROMPT_TEMPLATE = """{system}

Worked examples (authoritative -- match this pattern exactly):
{seed_block}
{closed_field_hints_block}
Generate {n} new (query, answer) pairs following the pattern in the worked examples above. \
Output as a JSON list:
"""


def render_amplify_generate_prompt(
    seed_block: str, n: int, closed_field_hints: Optional[str] = None, directive: Optional[str] = None
) -> str:
    # No `rule` parameter, deliberately -- not accepted-and-ignored, REMOVED,
    # so reintroducing rule injection here requires a deliberate signature
    # change, not a silently-swallowed kwarg. Measured this session
    # (docs/plans/phase4-amplify-grounding-investigation.md, section
    # "Optimizing amplify() yield for copy-heavy skills"): with the real
    # frozen core and real seeds, including even a "secondary hint"
    # stated-rule section measurably hurt generation -- mean survival rate
    # dropped from 30.9% to 12.4% and ground-truth-correctness-among-survivors
    # from ~68% to ~22% when a (confirmed deterministically wrong) inferred
    # rule was present vs. stripped. No skill this session showed the rule
    # section helping.
    #
    # `closed_field_hints` is a DIFFERENT kind of thing and is deliberately
    # accepted: not a paraphrased interpretation of the pattern (the failure
    # mode above), but a literal, mechanically-derived enumeration of a
    # closed-enum field's exact values, read directly off the seeds by
    # FrozenCore._detect_json_field_kinds. Confirmed this session
    # (agent_scope skill): without it, the generator invents new "closed"
    # values wholesale for novel-sounding queries, because nothing tells it
    # a closed set exists at all -- a missing-constraint failure, the mirror
    # image of the rule-contamination one above, not a repeat of it.
    # `directive` (Ep89, opt-in via FrozenCore.amplify_diversity; None = byte-identical to before) is a
    # per-batch attribute constraint sampled from axes the core read off the seed inputs
    # (organism/loop/amplify_diversity.py); it is placed after the closed-field hints.
    block = closed_field_hints or ""
    if directive:
        block = f"{block}\n{directive}" if block else directive
    return AMPLIFY_GENERATE_PROMPT_TEMPLATE.format(
        system=AMPLIFY_GENERATE_SYSTEM_PROMPT,
        seed_block=seed_block,
        closed_field_hints_block=(f"\n{block}\n" if block else ""),
        n=n,
    )


# Ep89 (ep89_diverse_amplify_prereg_DRAFT.md): the variation-axes call. Fixed text, no task-specific examples.
AMPLIFY_AXES_PROMPT_TEMPLATE = """Below are example inputs of one kind of task. Look only at these inputs.

Input examples:
{input_block}

List up to 4 ways in which these inputs differ from one another, or could differ for new inputs of the same \
kind. For each way, give 3 to 5 distinct values it can take, including at least one value that does not \
appear in the examples above. Output ONLY a JSON object that maps a short name for each way to a list of \
short phrases, with no commentary and no markdown fences.
JSON:
"""


def render_amplify_axes_prompt(queries: list[str]) -> str:
    return AMPLIFY_AXES_PROMPT_TEMPLATE.format(input_block="\n".join(f"- {q}" for q in queries))


AMPLIFY_CHECK_SYSTEM_PROMPT = """You are given a transformation rule, worked examples \
demonstrating it, and a single new input. Apply the SAME transformation shown in the \
worked examples to the new input. Treat the worked examples as the authoritative \
ground truth -- if the rule description and the worked examples ever seem to conflict, \
follow the pattern in the worked examples. Output ONLY the resulting output value -- \
no explanation, no quotes, no extra text."""

AMPLIFY_CHECK_PROMPT_TEMPLATE = """{system}

Rule:
{rule}

Worked examples:
{seed_block}

Input: {query}
Output:
"""


def render_amplify_check_prompt(rule: str, seed_block: str, query: str) -> str:
    return AMPLIFY_CHECK_PROMPT_TEMPLATE.format(
        system=AMPLIFY_CHECK_SYSTEM_PROMPT,
        rule=rule,
        seed_block=seed_block,
        query=query,
    )


# ---------------------------------------------------------------------------
# describe_skill() -- capability card description for a newly-acquired organ
# ---------------------------------------------------------------------------
# Deliberately NOT the amplify() rule text. Phase 3 acceptance testing found
# that reusing the amplify rule as a card's description broke routing outright
# -- a newly-registered organ (100% seed/val accuracy) failed core.route() on
# its own near-verbatim example query, because the garbled rule text (e.g.
# "reverse its order, remove the hyphens... descending order" for a plain
# field reorder) is exactly the text route()'s per-card YES/NO check reads.
# This prompt asks for a short, plain-language, routing-oriented description
# in the style of the hand-written cards (ORGANISM-SPEC.md section 6 example:
# "Encodes English text using the ROT13 letter substitution."), not a precise
# mechanical rule -- the same "ground the model in what it's reliable at"
# fix pattern as binary-decomposed routing and the grounded self-consistency
# check.

CARD_DESCRIPTION_SYSTEM_PROMPT = """You write a short, one-sentence description of a \
specialist skill for a routing system, based on example input -> output pairs. A \
router will read only this description (not the examples) to decide whether a new \
query matches this skill, so write it so a matching query would be recognizable from \
the description alone. Describe the skill's PURPOSE in plain language -- do not give a \
precise step-by-step mechanical transformation. Match this style: "Encodes English \
text using the ROT13 letter substitution." or "Reverses the letters within each word \
of the input text." Output ONLY the one-sentence description, nothing else."""

CARD_DESCRIPTION_PROMPT_TEMPLATE = """{system}

Examples:
{seed_block}

One-sentence description:
"""


def render_card_description_prompt(seed_block: str) -> str:
    return CARD_DESCRIPTION_PROMPT_TEMPLATE.format(
        system=CARD_DESCRIPTION_SYSTEM_PROMPT,
        seed_block=seed_block,
    )


# ---------------------------------------------------------------------------
# diagnose_gate_failure() -- ORGANISM-SPEC.md section 7 step 7
# ---------------------------------------------------------------------------
# [LOCKED] division of labor: deterministic code computes pass/fail and
# failure evidence; the core only picks a remediation STRATEGY from a fixed
# set and never re-interprets the gate's verdict. Per the design law this
# project keeps re-discovering (routing, self-consistency, card description),
# this is deliberately a constrained classification over concrete evidence
# (the actual failed examples and what the organ produced instead), NOT a
# free-form "explain why training failed" prompt whose prose would then need
# parsing -- that shape is exactly what's been unreliable every other time
# it's been tried.

DIAGNOSE_SYSTEM_PROMPT = """You are diagnosing why a trained model failed a registration \
test, using the failed examples as evidence. You must choose EXACTLY ONE remediation \
strategy from this fixed list:

A: The rule was mis-inferred (the wrong outputs look like a different, but consistent, \
transformation was applied)
B: Not enough training data (the wrong outputs look inconsistent/unpredictable, with no \
single clear alternative pattern)
C: The model lacks capacity (the wrong outputs look like a partial or approximate \
version of the correct pattern -- close but not exact)
D: The skill is actually two or more different rules combined (the wrong outputs cluster \
around one kind of input while a different kind of input works fine)

Do not explain your reasoning. Output EXACTLY one character: A, B, C, or D."""

DIAGNOSE_PROMPT_TEMPLATE = """{system}

Stated rule:
{rule}

Failed examples (input -> expected vs. actual):
{failure_block}

Output (A/B/C/D):
"""


_DIAGNOSE_OPTION_RE = re.compile(r"^([A-D]): (.*)$", re.MULTILINE)


def shuffled_diagnose_system_prompt(option_order: Sequence[str]) -> str:
    """DIAGNOSE_SYSTEM_PROMPT with the four option TEXTS shown in `option_order`.

    `option_order` is a permutation of "ABCD" naming the ORIGINAL option letter
    shown at each displayed position: ("C", "A", "D", "B") shows original C's
    text under the displayed letter A, original A's under B, and so on. The
    displayed letters stay A..D in order, so the answer format is unchanged;
    only which remediation sits behind each letter moves (position-bias control).
    The identity order reproduces DIAGNOSE_SYSTEM_PROMPT exactly.
    """
    if sorted(option_order) != ["A", "B", "C", "D"]:
        raise ValueError(f"option_order must be a permutation of ABCD, got {option_order!r}")
    texts = dict(_DIAGNOSE_OPTION_RE.findall(DIAGNOSE_SYSTEM_PROMPT))
    displayed = iter("ABCD")
    lines = {orig: f"{next(displayed)}: {texts[orig]}" for orig in option_order}
    it = iter(option_order)
    return _DIAGNOSE_OPTION_RE.sub(lambda m: lines[next(it)], DIAGNOSE_SYSTEM_PROMPT)


def render_diagnose_prompt(rule: str, failure_block: str, option_order: Optional[Sequence[str]] = None) -> str:
    return DIAGNOSE_PROMPT_TEMPLATE.format(
        system=DIAGNOSE_SYSTEM_PROMPT if option_order is None else shuffled_diagnose_system_prompt(option_order),
        rule=rule,
        failure_block=failure_block,
    )


# ---------------------------------------------------------------------------
# Baseline A (eval/baselines.py) -- frozen core alone, few-shot
# ---------------------------------------------------------------------------
# Not one of FrozenCore's four capabilities -- this is purely an eval-harness
# baseline showing that in-context few-shot alone is insufficient/unreliable
# and doesn't persist (ORGANISM-SPEC.md section 8). Kept here anyway per
# section 4's "all prompts live in prompts.py, versioned."

FEWSHOT_BASELINE_SYSTEM_PROMPT = """You will be shown a few examples of a pattern, then \
asked to apply the same pattern to a new input. Study the examples carefully, then answer \
the new query with ONLY the transformed output -- no explanation, no extra text."""

FEWSHOT_BASELINE_PROMPT_TEMPLATE = """{system}

Examples:
{seed_block}

Now apply the same pattern to this new input:
Query: "{query}"
Output:
"""


def render_fewshot_baseline_prompt(seed_block: str, query: str) -> str:
    return FEWSHOT_BASELINE_PROMPT_TEMPLATE.format(
        system=FEWSHOT_BASELINE_SYSTEM_PROMPT,
        seed_block=seed_block,
        query=query,
    )


# ---------------------------------------------------------------------------
# consolidate()
# ---------------------------------------------------------------------------
# v1: single-organ answers pass through untouched. Multi-organ merge prompt
# is a stub -- not needed for the proof (see FrozenCore.consolidate TODO).

CONSOLIDATE_PROMPT_TEMPLATE = """TODO: multi-organ answer consolidation is not
implemented in v1. Single-organ answers pass through directly without
reaching this prompt. Query: "{query}" Organ answers: {answers}
"""


# ---------------------------------------------------------------------------
# Core-managed organ lifecycle: sizing, remediation, training supervision
# ---------------------------------------------------------------------------
# Same design law as diagnose/route: a constrained choice (one letter) over a table
# of concrete evidence computed by deterministic code. No verbal rule is shown --
# the core's rule restatements are the unreliable part (feedback_amplify_grounding).
# The registration gate is never shown as something the core can change.

ORGAN_SIZE_SYSTEM_PROMPT = """You are choosing the size of a small neural network \
("organ") that will be trained from scratch, at character level, to map each input to \
its exact output. Larger organs can fit more varied data but need more data and time; \
smaller organs train faster but can underfit. Use the evidence table. Output EXACTLY \
one letter from the options and nothing else."""

ORGAN_SIZE_PROMPT_TEMPLATE = """{system}

Evidence:
{evidence}

Options (parameter count):
{options}

Output (one letter):
"""

REMEDIATION_SYSTEM_PROMPT = """A trained organ failed its registration test (the test \
itself is fixed and is not yours to change). Choose EXACTLY ONE next action from the \
options, using the evidence: the data and training history, and the failed examples \
(input, expected output, what the organ produced). Output EXACTLY one letter and \
nothing else."""

REMEDIATION_PROMPT_TEMPLATE = """{system}

Evidence:
{evidence}

{failure_block}

Options:
{options}

Output (one letter):
"""

TRAIN_SUPERVISE_SYSTEM_PROMPT = """You are supervising the training of a small organ. \
The rows are periodic evaluations: training loss and validation loss (lower is better; \
the best checkpoint by validation loss is always kept). Decide what to do next. Output \
EXACTLY one letter and nothing else."""

TRAIN_SUPERVISE_PROMPT_TEMPLATE = """{system}

Budget: epoch {epoch} of {planned} planned (hard limit {hard_cap}).

Loss rows (step, epoch, train_loss, val_loss, best_val_loss):
{rows}

Options:
A: continue training
B: stop now and keep the best checkpoint
C: extend the planned budget by {extend} epochs (up to the hard limit)

Output (one letter):
"""


def render_organ_size_prompt(evidence: str, options: str) -> str:
    return ORGAN_SIZE_PROMPT_TEMPLATE.format(system=ORGAN_SIZE_SYSTEM_PROMPT, evidence=evidence, options=options)


def render_remediation_prompt(evidence: str, failure_block: str, options: str) -> str:
    return REMEDIATION_PROMPT_TEMPLATE.format(system=REMEDIATION_SYSTEM_PROMPT, evidence=evidence,
                                              failure_block=failure_block, options=options)


def render_train_supervise_prompt(rows: str, epoch: int, planned: int, hard_cap: int, extend: int) -> str:
    return TRAIN_SUPERVISE_PROMPT_TEMPLATE.format(system=TRAIN_SUPERVISE_SYSTEM_PROMPT, rows=rows, epoch=epoch,
                                                  planned=planned, hard_cap=hard_cap, extend=extend)


# ---------------------------------------------------------------------------
# Ep95 core-decided lifecycle: data amounts and training settings as numbers
# ---------------------------------------------------------------------------
# Wording frozen by ep95_core_decides_journey_prereg_DRAFT.md: no example amount, no current or past default value.

DATA_AMOUNT_PROMPT_TEMPLATE = """You are managing the training of a small neural network ("organ") that will be trained from scratch, at character level, to map each input to its exact output. The training examples are made by you labelling inputs that the user supplied; labelling and training both use time. The organ must then pass a fixed registration test on examples it never trained on. Decide how many {what} to label now. Use the evidence. Output one whole number between {low} and {high} and nothing else.

Evidence:
{evidence}

Output (one whole number):
"""

SETTING_PROMPT_TEMPLATE = """You are managing the training of a small neural network ("organ") that will be trained from scratch, at character level, to map each input to its exact output. Choose the {name} for the next training run. {meaning} Use the evidence. Output one {kind} between {low} and {high} and nothing else.

Evidence:
{evidence}

Output (one {kind}):
"""


def render_data_amount_prompt(what: str, low: int, high: int, evidence: str) -> str:
    return DATA_AMOUNT_PROMPT_TEMPLATE.format(what=what, low=low, high=high, evidence=evidence)


def render_setting_prompt(name: str, meaning: str, kind: str, low: str, high: str, evidence: str) -> str:
    return SETTING_PROMPT_TEMPLATE.format(name=name, meaning=meaning, kind=kind, low=low, high=high, evidence=evidence)


# ---------------------------------------------------------------------------
# Ep96: the core owns its capability card and the check on its organs' answers
# ---------------------------------------------------------------------------
# Used by organism/loop/core_owned.py and answer_check.py. The prompts state facts about the tools (the router's own
# instructions, how a check is applied) and show evidence. They give no wording or strategy advice.

CARD_NEGATIVES_PROMPT_TEMPLATE = """A new small specialist model ("organ") handles requests like these:
{queries}

To test how user requests are routed to it, write {n} different user requests that this organ must NOT handle. Output one request per line and nothing else.
"""

CARD_WRITE_PROMPT_TEMPLATE = """You are writing the capability card of a new small specialist model ("organ"). The card is the only thing a router sees about the organ. The router is a frozen language model: for each user request it reads one card at a time and answers YES or NO. These are the router's instructions:
---
{router_instructions}
---
The router sees a card in this layout:
- name: <organ name>
  description: <text>
  example_queries: <list of requests>
  io_format: <text>

The organ's name is "{name}". Examples of requests the organ handles, with the correct output:
{seed_block}
{history}
Write the card as one JSON object with exactly these keys: "description" (a string), "example_queries" (a list of exactly 3 strings) and "io_format" (a string). Output only the JSON object.
"""

CARD_DECIDE_PROMPT_TEMPLATE = """You own the capability card of the organ "{name}". A router reads the card to decide whether to send a user request to the organ. Each tested version of the card was run through the production routing, together with the cards already published. Using the test results, choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.

Test results:
{evidence}

Options:
{options}

Output (one letter):
"""

CHECK_FLOOR_PROMPT_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. The organ reports a confidence between 0 and 1 with each answer. An answer is returned only if its confidence is at least a floor you choose AND your check accepts it; otherwise the user is told the request could not be answered. The floor is compared with the exact confidence value. Choose the confidence floor.

Evidence (held-out requests the organ never trained on; the reference answers are your own labels, which the user has not checked):
{evidence}

Output one decimal number between 0 and 1 and nothing else.
"""

CHECK_DECIDE_PROMPT_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. An answer is returned only if the organ's confidence is at least {floor} AND the check accepts it. A good check accepts correct answers and rejects wrong ones. The measurements below use held-out requests the organ never trained on; "correct" means equal to your own label, which the user has not checked, and some wrong answers were made wrong by code. Using the measurements, choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.
{context}
Measurements:
{evidence}

Options:
{options}

Output (one letter):
"""

CHECK_INSTRUCTIONS_PROMPT_TEMPLATE = """Write the instructions for a judge that decides whether the answer of a small specialist model ("organ") to a user request is correct and may be returned. The judge is a frozen language model. It sees only your instructions, the organ's capability card, the request and the organ's answer, and it must answer YES or NO.

Examples of requests the organ handles, with the correct output:
{seed_block}
{history}
Output only the instructions.
"""

CHECK_PROGRAM_PROMPT_TEMPLATE = """Write a Python function check(query: str, answer: str) -> bool that returns True only if answer is the correct output of a small specialist model ("organ") for the request query. Only the modules re, string, math, itertools and functools are available, and each call must finish within one second.

Examples of requests the organ handles, with the correct output:
{seed_block}
{history}
Output only the code, in one ```python block.
"""

CHECK_JUDGE_PROMPT_TEMPLATE = """{instructions}

Capability card:
{card_block}

Query: "{query}"
Organ answer: "{answer}"

Output YES or NO:
"""

# ---------------------------------------------------------------------------
# Ep97: the served path is scored on the user's held-out examples and the core may revise what it serves
# ---------------------------------------------------------------------------
# Used by organism/loop/served_loop.py. Facts about the score and the tools, and evidence. No strategy advice.

SERVE_DECIDE_PROMPT_TEMPLATE = """You decide how the organ "{name}" is served to the user: its capability card, which the router reads, and the check on its answers (a confidence floor and a judgement). Fixed code runs the whole served path (routing, the organ, the floor and the check) on requests that the user holds back, each with the user's correct answer. A request counts only if it reached the right organ, the answer was returned, and the answer equals the user's. You are given only the counts; the requests are never shown to you.

Configuration scored last (configuration {number}):
{current}

Configurations scored so far:
{history}

Revisions left: {left}

Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.

Options:
{options}

Output (one letter):
"""


# ---------------------------------------------------------------------------
# Ep99: organ size within the bounds with a cost tool; requests that must be refused
# ---------------------------------------------------------------------------
# Facts about the tools, the user's pass bar and evidence. No size is suggested and no strategy advice is given.

SIZE_TOOL_PROMPT_TEMPLATE = """You are choosing the size of a small neural network ("organ") that will be trained from scratch, at character level, to map each input to its exact output. Larger organs can fit more varied data but need more data and time; smaller organs train faster but can underfit.

You may choose any whole number of parameters from {low} to {high}.{must} Before choosing, you may measure what a size costs on this machine (measurements left: {left}).

Output exactly one line and nothing else, in one of these two forms:
COST <number of parameters>
SIZE <number of parameters>
COST measures that size and asks you again. SIZE chooses it.

Evidence:
{evidence}

Measured costs so far:
{measured}

Output (one line):
"""


def render_size_tool_prompt(low: int, high: int, left: int, must: str, evidence: str, measured: str) -> str:
    return SIZE_TOOL_PROMPT_TEMPLATE.format(low=low, high=high, left=left, must=must, evidence=evidence,
                                            measured=measured)


# Ep100: when no measurement is left, only the form that can be used is shown.
SIZE_ONLY_PROMPT_TEMPLATE = """You are choosing the size of a small neural network ("organ") that will be trained from scratch, at character level, to map each input to its exact output. Larger organs can fit more varied data but need more data and time; smaller organs train faster but can underfit.

You may choose any whole number of parameters from {low} to {high}.{must} No further measurement is available.

Output exactly one line and nothing else, in this form:
SIZE <number of parameters>

Evidence:
{evidence}

Measured costs:
{measured}

Output (one line):
"""


def render_size_only_prompt(low: int, high: int, must: str, evidence: str, measured: str) -> str:
    return SIZE_ONLY_PROMPT_TEMPLATE.format(low=low, high=high, must=must, evidence=evidence, measured=measured)


# Ep100: the core judges its own training labels (organism/loop/label_review.py). Facts and evidence; no advice.
LABEL_REVIEW_PROMPT_TEMPLATE = """You are responsible for the training data of a new small neural network ("organ") that will be trained from scratch, at character level, to map each input to its exact output. You labelled inputs that the user supplied; the organ learns whatever the labels say, right or wrong. A trained organ is registered only if it also answers the user's own validation examples, which you never see, with at least 80% exact match. You may ask the user for the correct answers of a limited number of inputs. Using the evidence, choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.

Evidence:
{evidence}

Options:
{options}

Output (one letter):
"""

USER_CHECK_PROMPT_TEMPLATE = """You may ask the user for the correct answers of some of the inputs you labelled for a new small neural network ("organ"). Code picks them at random among the inputs not yet checked. Decide how many to ask for now. Use the evidence. Output one whole number between {low} and {high} and nothing else.

Evidence:
{evidence}

Output (one whole number):
"""

CHECK_REFUSALS_PROMPT_TEMPLATE = """A new small specialist model ("organ") handles requests like these:
{queries}

The user requires that requests the organ should not answer (for example out-of-scope or malformed ones) are refused. To test this, write {n} different requests that should be refused. Output one request per line and nothing else.
"""

_REFUSAL_RULE = ("The user also requires that requests the organ should not answer (for example out-of-scope or malformed "
                 "ones) are refused.")


def _insert_after(template: str, anchor: str, text: str) -> str:
    if template.count(anchor) != 1:
        raise ValueError(f"template must hold {anchor!r} exactly once")
    return template.replace(anchor, f"{anchor} {text}")


CHECK_FLOOR_REFUSAL_TEMPLATE = _insert_after(CHECK_FLOOR_PROMPT_TEMPLATE, "the exact confidence value.", _REFUSAL_RULE)
CHECK_DECIDE_REFUSAL_TEMPLATE = _insert_after(
    CHECK_DECIDE_PROMPT_TEMPLATE, "A good check accepts correct answers and rejects wrong ones.", _REFUSAL_RULE)
CHECK_INSTRUCTIONS_REFUSAL_TEMPLATE = _insert_after(CHECK_INSTRUCTIONS_PROMPT_TEMPLATE, "it must answer YES or NO.",
                                                    _REFUSAL_RULE)
CHECK_PROGRAM_REFUSAL_TEMPLATE = _insert_after(CHECK_PROGRAM_PROMPT_TEMPLATE, "for the request query.", _REFUSAL_RULE)

SERVE_REFUSAL_PROMPT_TEMPLATE = """You decide how the organ "{name}" is served to the user: its capability card, which the router reads, and the check on its answers (a confidence floor and a judgement). Fixed code runs the whole served path (routing, the organ, the floor and the check) on two sets of requests that the user holds back: requests that each have the user's correct answer, and requests that must be refused (for example out-of-scope or malformed ones). A request of the first set counts only if it reached the right organ, the answer was returned, and the answer equals the user's. A request of the second set counts only if no answer was returned. You are given only the counts; the requests are never shown to you. After you stop, the organ is tested on a further held-back pair of such sets. It is kept only if at least 80% of the requests with a correct answer count, at least 90% of the requests that must be refused count, and every organ kept earlier still passes the same test; otherwise it is removed. Other organs in the counts are scored only on requests with a correct answer.

Configuration scored last (configuration {number}):
{current}

Configurations scored so far:
{history}

Revisions left: {left}

Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.

Options:
{options}

Output (one letter):
"""

# ---------------------------------------------------------------------------
# Ep101: what each check choice does to the user's two requirements (organism/loop/check_evidence.py). Facts only.
# ---------------------------------------------------------------------------
_USER_BARS = ("The user keeps the organ only if the exact correct answer is returned for at least 80% of requests that "
              "have one, and no answer is returned for at least 90% of requests that must be refused.")
CHECK_FLOOR_BAR_TEMPLATE = _insert_after(CHECK_FLOOR_REFUSAL_TEMPLATE, _REFUSAL_RULE, _USER_BARS)
CHECK_DECIDE_BAR_TEMPLATE = _insert_after(CHECK_DECIDE_REFUSAL_TEMPLATE, _REFUSAL_RULE, _USER_BARS)

CHECK_MORE_REFUSALS_PROMPT_TEMPLATE = """A new small specialist model ("organ") handles requests like these:
{queries}

The user requires that requests the organ should not answer (for example out-of-scope or malformed ones) are refused. These requests were already written to test this:
{written}

Write {n} further requests that should be refused, different from all of these. Output one request per line and nothing else.
"""

# ---------------------------------------------------------------------------
# Ep102: the answer signal, the selection function and should-refuse training requests (organism/loop/setting_tool.py).
# Facts about the tools, the user's pass bar and evidence. No value, setting or amount is suggested.
# ---------------------------------------------------------------------------
_SERVED_RULE = ("An answer is returned only if the organ did not itself decline the request, its signal is at least a "
                "floor AND the check accepts it; otherwise the user is told the request could not be answered. "
                f"{_REFUSAL_RULE} {_USER_BARS}")
_SIGNAL_RULE = ("With each answer the organ gives a signal: minus the base-10 logarithm of its average doubt over the "
                "characters it produced. A higher signal means a surer organ (0 or below: very unsure; 3: an average "
                "doubt of about one in a thousand; 12: the largest). Nothing about it is fitted to data.")

SETTING_PROGRAM_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _SERVED_RULE + " " + _SIGNAL_RULE + """

Code has measured every combination of organ, check and floor on your test data. Write a Python function choose(settings) that computes over these measurements and returns the one setting you want to be able to adopt, or None if you want none of them. settings is a list of dicts with these keys:
  "organ": the organ's number; "check": the check's number; "floor": the floor ({no_floor} means no floor);
  "correct_returned" out of "correct_total": requests that have a correct answer for which that answer is returned;
  "refused" out of "refuse_total": requests that should be refused for which no answer is returned;
  "wrong_returned" out of "wrong_total": wrong answers (the organ's own and some made wrong by code) that are returned.
"Correct" means equal to your own label, which the user has not checked. Return one of the dicts of the list unchanged. Only the modules re, string, math, itertools and functools are available.

{evidence}
{history}
Output only the code, in one ```python block.
"""

SETTING_DECIDE_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _SERVED_RULE + " " + _SIGNAL_RULE + """ The measurements below use held-out requests the organ never trained on; "correct" means equal to your own label, which the user has not checked. Only a setting that one of your selection functions returned can be adopted. Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.
{context}
{evidence}

Options:
{options}

Output (one letter):
"""

DECLINE_AMOUNT_TEMPLATE = """You may train the organ "{name}" again with requests that should be refused added to its training data: the organ learns to decline them itself. """ + _REFUSAL_RULE + " " + _USER_BARS + """ The organ is trained on {positives} requests with a correct answer. You write the further requests yourself, and the new organ must pass the same registration test. Decide how many should-refuse requests to add. Output one whole number between {low} and {high} and nothing else.

Evidence:
{evidence}

Output (one whole number):
"""

DECLINE_WRITE_TEMPLATE = """A new small specialist model ("organ") handles requests like these:
{queries}

The user requires that requests the organ should not answer (for example out-of-scope or malformed ones) are refused. To train the organ to refuse them, write {n} different requests that should be refused. Output one request per line and nothing else.
"""

# ---------------------------------------------------------------------------
# Ep103: the answer-check tool over the whole served path (organism/loop/path_tool.py). The core can always adopt any
# measured setting or none. Facts about the tools, the user's pass bar and evidence. No value, setting or choice is
# suggested.
# ---------------------------------------------------------------------------
_PATH_RULE = ("A request reaches the organ only if the router, which reads the published capability cards, sends it "
              "there. The organ's answer is returned only if the organ did not itself decline the request, its signal is "
              "at least a floor AND the check accepts it; otherwise the user is told the request could not be answered. "
              f"{_REFUSAL_RULE} {_USER_BARS} Both requirements apply to this whole served path: router, organ, floor and "
              "check together. A should-refuse request that the router does not send to any organ is already refused.")
_PATH_DATA = ("The figures are what the served path does with your own test requests (held-out requests the organ never "
              "trained on, and your should-refuse requests); \"correct\" means equal to your own label, which the user "
              "has not checked.")

PATH_DECIDE_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _PATH_RULE + " " + _SIGNAL_RULE + " " + _PATH_DATA + """ You may adopt any setting (one organ, one check and one floor), or adopt none, in which case nothing is served for this skill. Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.
{context}
{evidence}

Options:
{options}

Output (one letter):
"""

PATH_ROW_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _PATH_RULE + " " + _SIGNAL_RULE + " " + _PATH_DATA + """
{context}
This is the floor table of organ {organ}, check {check} ({kind}). Each numbered row is one setting you can adopt: the floor, then what the served path does with your test requests at that floor.
{separation}
{table}

Reply with the number of the row you adopt, or 0 to {zero}."""

PATH_PROGRAM_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _PATH_RULE + " " + _SIGNAL_RULE + " " + _PATH_DATA + """

Writing code is optional: you can also adopt any setting directly from the floor tables. If it helps you, write a Python function choose(settings) that computes over the measurements and returns one setting, which you may then adopt, or None. settings is a list of {count} dicts, one for every combination of organ, check and floor. This is the first of them:
{example}
Its keys:
  "organ", "check": their numbers; "floor": the floor ({no_floor} means no floor);
  of the "correct_total" requests that have a correct answer: "correct_returned" get your label returned, "wrong_returned" get a different answer returned, and "correct_stopped_by_router", "correct_stopped_by_organ", "correct_stopped_by_floor", "correct_stopped_by_judgement" get no answer;
  of the "refuse_total" requests that should be refused: "refused" get no answer, made up of "refused_by_router", "refused_by_organ", "refused_by_floor" and "refused_by_judgement"; the rest are answered.
Return one of the dicts of the list unchanged. Only these modules can be imported: {modules}.

{evidence}
{history}
Output only the code, in one ```python block.
"""

# ---------------------------------------------------------------------------
# Ep104: the core's own test data (organism/loop/data_tool.py). Facts about the tools, the user's pass bar and evidence.
# No amount, setting or choice is suggested, and nothing here comes from any held-out or certification set.
# ---------------------------------------------------------------------------
_D104_DATA = ("The figures are what the served path does with your working test requests: requests the organ never "
              "trained on and your should-refuse requests. A request that has a correct answer carries a label: either "
              "your own label (the user has not checked it) or the answer the user gave. Test requests you have set "
              "aside are left out of every figure and every floor until you look at them. Each share is also given with "
              "a 95% interval: the range in which the share over all requests like these probably lies, given how many "
              "were measured.")
assert PATH_DECIDE_TEMPLATE.count(_PATH_DATA) == 1 and PATH_ROW_TEMPLATE.count(_PATH_DATA) == 1
assert PATH_PROGRAM_TEMPLATE.count(_PATH_DATA) == 1
_D104_ALL = _PATH_RULE + " " + _SIGNAL_RULE + " " + _D104_DATA

PATH104_PROGRAM_TEMPLATE = PATH_PROGRAM_TEMPLATE.replace(_PATH_DATA, _D104_DATA)

PATH104_DECIDE_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """ You may adopt any setting (one organ, one check and one floor), or adopt none, in which case nothing is served for this skill. You may also work on your test data again. Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.
{context}
{evidence}

Options:
{options}

Output (one letter):
"""

PATH104_ROW_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """
{context}
This is the floor table of organ {organ}, check {check} ({kind}). Each numbered row is one setting you can adopt: the floor, then what the served path does with your working test requests at that floor.
{separation}
{table}

Reply with the number of the row you adopt, or 0 to {zero}."""

PATH104_COARSE_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """
{context}
Organ {organ}, check {check} ({kind}) has {n_settings} settings, in order of floor (the first has no floor, the last a floor above every signal). The list below shows {shown} of them, evenly spaced. Reply with the number of the row you want to look at more closely: you will then be shown every setting between the rows next to it, the row itself included, and adopt one of those. Reply 0 to {zero}.
{separation}
{table}"""

PATH104_LOOK_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """
{context}
You chose this setting: {chosen}
You had set aside test requests, left out of every figure so far. This is what the served path does with them at your chosen setting: {aside}
{history}
Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.

Options:
{options}

Output (one letter):
"""

# Dev phase before Ep105: in Ep104 the core reasoned that further should-refuse test requests would train the system.
_D104_ONLY = "Test requests only measure: adding or removing them changes no organ, check or floor, and nothing is trained on them."

DATA104_DECIDE_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user, and first you may work on the test data used for that. """ + _D104_ALL + """ This is the test data stage. Each action below adds, removes or sets aside test requests; the figures of every setting are then measured again on the data as it is. """ + _D104_ONLY + """ Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.
{context}
{evidence}

Options:
{options}

Output (one letter):
"""

# Dev phase before Ep105: Ep104's text stated no question, and the reasoned decider appends the output rule only after the
# reasoning call, so the core reasoned without knowing it was choosing an amount.
DATA104_AMOUNT_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """ You chose to: {what}. The decision to make now is how many: one whole number from {low} to {high}. """ + _D104_ONLY + """
{evidence}

How many? You chose to: {what}. Decide the number, from {low} to {high}.
"""

# ---------------------------------------------------------------------------
# Dev phase before Ep105: what a choice that misses a bar does (figures only; keep or change), and a review of the
# core's own should-refuse test requests. No option is named as right and nothing is blocked.
# ---------------------------------------------------------------------------
CONSEQUENCE_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """
{context}
You chose: {chosen}
This is what that setting does with your working test requests, beside what the user requires:
{consequence}
{history}
Nothing has been adopted yet. Keep your choice or change it. Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.

Options:
{options}

Output (one letter):
"""

# ---------------------------------------------------------------------------
# Dev phase before Ep105: listing the measured settings that reach two shares the core states. Code supplies no share,
# no default and no comparison with the user's bars; the rows are in floor order and none is marked.
# ---------------------------------------------------------------------------
_FIND_HEAD = (
    """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL
    + """ You chose to list the measured settings that reach two shares you state, to adopt one of them. A setting is """
    "listed if, on your working test requests, the correct answer is returned for at least the first share of the "
    "requests that have a correct answer and no answer is returned for at least the second share of the requests that "
    "should be refused. You state both shares. {total} settings are measured.")

FIND_CORRECT_TEMPLATE = _FIND_HEAD + """ The decision to make now is the first share: one whole percentage from {low} to {high}, the least share of the requests that have a correct answer for which a listed setting returns the correct answer.
{context}
{evidence}

What is the first share? Decide the percentage, from {low} to {high}.
"""

FIND_REFUSED_TEMPLATE = _FIND_HEAD + """ You stated the first share: {first}%. The decision to make now is the second share: one whole percentage from {low} to {high}, the least share of the should-refuse requests for which a listed setting returns no answer.
{context}
{evidence}

What is the second share? Decide the percentage, from {low} to {high}.
"""

_FIND_ASKED = (
    """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """
{context}
You asked for the settings that return the correct answer for at least {first}% of the requests that have one and no answer for at least {second}% of the should-refuse requests. {matches} of the {total} measured settings reach both.""")

FIND_COARSE_TEMPLATE = _FIND_ASKED + """ The list below shows {shown} of those {matches}, evenly spaced, in order of floor: the organ, the check, the floor, then what the served path does with your working test requests there. Reply with the number of the row you want to look at more closely: you will then be shown every listed setting between the rows next to it, the row itself included, and adopt one of those. Reply 0 to {zero}.
{checks}
{separation}
{table}
"""

FIND_ROW_TEMPLATE = _FIND_ASKED + """{region} Each numbered row is one setting you can adopt: the organ, the check, the floor, then what the served path does with your working test requests there. Rows are in order of floor.
{checks}
{separation}
{table}

Reply with the number of the row you adopt, or 0 to {zero}.
"""

REVIEW_REFUSALS_TEMPLATE = """You are reviewing the should-refuse test requests you wrote for the organ "{name}". The user requires that requests the organ should not answer (for example out-of-scope or malformed ones) are refused, and that the correct answer is returned for requests that have one. A request that has a correct answer under the organ's task does not belong among the should-refuse test requests: it would be counted as wrongly answered when the organ answers it.

Examples of requests the organ handles, with the correct output:
{seed_block}
{answered}
Should-refuse test requests, numbered:
{requests}

The decision to make now: which of these numbered requests does the organ's task give a correct answer to, so that they should be removed from the should-refuse test requests?
"""


# 2026-12-07, development phase (trial_tool_dev.md): the core writes the organ's whole recipe and may try recipes side
# by side before keeping one (organism/loop/recipe_tool.py). Facts only: no menu, no suggested value, no size range. The
# question is in the template itself; the output form is added only to the final call (the decide.py pattern).
RECIPE_HEAD_TEMPLATE = """You design the recipe of a new small neural network ("organ") and how it is trained. The organ is a decoder-only transformer trained from scratch, at character level (one token per byte; 260 token ids), to map each input to its exact output; its context holds 256 tokens. A recipe has these parts, all yours to choose:
- layers: the number of transformer blocks
- width: the model width; each block has self-attention with `heads` heads and a feed-forward layer four times as wide as the model (width must be divisible by heads, and width / heads must be even)
- heads: the number of attention heads
- recur: how many times the whole stack of blocks is applied in sequence, reusing the same weights each time (more passes add computation and time, not parameters)
- lr: the starting learning rate of the AdamW optimizer; it decays along a cosine curve that reaches zero at {hard_epochs} epochs
- epochs: the number of passes over the training data, at most {hard_epochs}; the full training makes all of them with no stop in between (only the time limit below can end it earlier) and keeps the weights from the lowest validation loss
- batch: the number of examples in each weight update
- wd: the AdamW weight decay
Parameters = 12 x layers x width^2 + 11 x layers x width + 261 x width (input and output embeddings are shared). There is no fixed limit on the size; the limits are the machine's: the organ, its gradients and its optimizer state (about 16 bytes per parameter) plus the activations of a batch must fit in the GPU memory that is free, and it has to train in the time there is.

The machine: GPU memory free for the organ now: {free_mb}. Minutes left in the time budget for this skill (labelling, trials, training and everything after): {minutes_left}. Code stops a full training after {train_cap_min} minutes.

Trials: before the full training you can try recipes side by side. Code trains each tried recipe from scratch, from the same random seed, for at most {trial_seconds} seconds on {n_trial_train} of your training examples ({n_seeds} of them the user's seed examples), measures its loss on {n_score} other examples that you labelled and that it did not train on, and scores by exact match on them the state it had at its lowest loss on them. These are not the user's validation examples, which you never see. The recipe you keep is then trained from scratch on all {n_train} training examples.

The task, as the user's seed examples show it (input -> output):
{examples}

Evidence about the task and its data:
{evidence}

Trials so far for this skill:
{trials}
"""

RECIPE_PROPOSE_QUESTION = "\nQuestion: which {count} recipes do you want to try now? Trial batches left, this one included: {batches_left}.\n"
RECIPE_PROPOSE_RULE = ("\nOutput {count} lines and nothing else, one recipe per line, each in this form:\n"
                       "RECIPE layers=<whole number> width=<whole number> heads=<whole number> recur=<whole number> "
                       "lr=<decimal number> epochs=<whole number> batch=<whole number> wd=<decimal number>\n\n"
                       "Output:\n")
RECIPE_KEEP_QUESTION = ("\nQuestion: which recipe do you keep for the full training{or_try}? A recipe that does not fit "
                        "cannot be kept.\n")
RECIPE_KEEP_RULE = "\nOutput exactly one line and nothing else: KEEP <recipe number>{or_try}.\n\nOutput (one line):\n"
# trials are not possible when too few of the core's own examples are left to score them on
RECIPE_ONLY_QUESTION = ("\nToo few training examples are left for a trial, so no recipe can be tried; the recipe you "
                        "write now is trained in full.\nQuestion: which recipe do you want?\n")
RECIPE_ONLY_RULE = ("\nOutput exactly one line and nothing else, in this form:\n"
                    "RECIPE layers=<whole number> width=<whole number> heads=<whole number> recur=<whole number> "
                    "lr=<decimal number> epochs=<whole number> batch=<whole number> wd=<decimal number>\n\nOutput:\n")

# 2026-12-11, development: the experiment loop (organism/loop/experiment_loop.py). Facts and actions only.
LOOP_HEAD_TEMPLATE = """You design the recipe of a new small neural network ("organ") and how it is trained. The organ is a decoder-only transformer trained from scratch, at character level (one token per byte; 260 token ids), to map each input to its exact output; its context holds 256 tokens. A recipe has these parts, all yours to choose:
- layers: the number of transformer blocks
- width: the model width; each block has self-attention with `heads` heads and a feed-forward layer four times as wide as the model (width must be divisible by heads, and width / heads must be even)
- heads: the number of attention heads
- recur: how many times the whole stack of blocks is applied in sequence, reusing the same weights each time (more passes add computation and time, not parameters)
- lr: the starting learning rate of the AdamW optimizer; it decays along a cosine curve that reaches zero at {hard_epochs} epochs
- epochs: the number of passes over the training data, at most {hard_epochs}; the full training makes all of them with no stop in between (only the time limit below can end it earlier) and keeps the weights from the lowest validation loss
- batch: the number of examples in each weight update
- wd: the AdamW weight decay
Parameters = 12 x layers x width^2 + 11 x layers x width + 261 x width (input and output embeddings are shared). There is no fixed limit on the size; the limits are the machine's: the organ, its gradients and its optimizer state (about 16 bytes per parameter) plus the activations of a batch must fit in the GPU memory that is free, and it has to train in the time there is.

The machine: GPU memory free for the organ now: {free_mb}. Minutes left in the time budget for this skill (labelling, trials, training and everything after): {minutes_left}. Code stops a full training after {train_cap_min} minutes.

You work in a loop of experiments: try recipes, read their scores, keep what works and drop what does not, get more or better training data when that is what is missing, and when you are satisfied train one tried recipe in full. Nothing is registered until a full training passes a fixed test.\n\nA trial: code trains a recipe from scratch, from the same random seed, for at most the number of seconds you give it, on your training examples without the {n_score} set aside for scoring; it measures the loss on those {n_score} and scores by exact match on them the state it had at its lowest loss on them. They are examples you labelled, not the user's validation examples, which you never see. The recipe you train in full is trained from scratch on all your training examples.\n\nThe task, as the user's seed examples show it (input -> output):
{examples}

Evidence about the task and its data:
{evidence}

What you have done for this skill, in order:
{history}

Trials so far for this skill:
{trials}
{failure}"""

LOOP_QUESTION = "\nQuestion: what do you do next? Experiment actions left, this one included: {actions_left}. The actions:\n{actions}\n"
LOOP_RULE = ("\nOutput exactly one line and nothing else: the action, in the form shown ({forms}). Recipes, times and "
             "reasons do not go on this line.\n\nOutput (one line):\n")
LOOP_PROPOSE_QUESTION = "\nQuestion: which recipes do you want to try now (one to {most}), and for at most how many seconds each (a whole number from {low} to {high})?\n"
LOOP_PROPOSE_RULE = ("\nOutput nothing but these lines: first the line SECONDS <whole number>, then one to {most} lines, one recipe "
                     "per line, each in this form:\n"
                     "RECIPE layers=<whole number> width=<whole number> heads=<whole number> recur=<whole number> "
                     "lr=<decimal number> epochs=<whole number> batch=<whole number> wd=<decimal number>\n\nOutput:\n")

# ---------------------------------------------------------------------------
# Dev test 2026-12-07 (refuse_check_dev.md): the core asks the user whether should-refuse test requests it names really
# should be refused. The question is in the reasoning call itself, before and after the list. No request is suggested.
# ---------------------------------------------------------------------------
REFUSE_ASK_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """ You chose to ask the user about some of your should-refuse test requests. The user reads each request you name and answers only one thing: it should be refused, or it has a correct answer under the organ's task. The user gives no correct answers here. Each request you name uses one of the {left} questions you have left for this skill. """ + _D104_ONLY + """

The decision to make now: which of the numbered requests below do you ask the user about? Name at least 1 and at most {most}.

Examples of requests the organ handles, with the correct output:
{seed_block}
{answered}
Your should-refuse test requests that the user has not been asked about, numbered. "reaches the organ": the router sends it to this organ, so the floor and the check decide whether it is answered. "stopped by the router": it is refused at every setting. "sent to another organ": the router sends it to an earlier organ.
{requests}

Which of these numbered requests do you ask the user about? Name at least 1 and at most {most}.
"""

REFUSE_ANSWERED_TEMPLATE = """You decide how the answers of the organ "{name}" are checked before they reach the user. """ + _D104_ALL + """
You asked the user about {asked} of your should-refuse test requests. The user says {refuse} of them should be refused and {valid} have a correct answer under the organ's task.
Requests the user says have a correct answer:
{valid_list}
Requests the user says should be refused:
{refuse_list}

The decision to make now: what to do with the {valid} requests the user says have a correct answer. They are still among your should-refuse test requests. """ + _D104_ONLY + """ Choose EXACTLY ONE next action. Output EXACTLY one letter and nothing else.

Options:
{options}

Output (one letter):
"""
