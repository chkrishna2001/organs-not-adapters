"""Baselines A and B (ORGANISM-SPEC.md section 8).

A. Frozen core alone, few-shot: shows in-context learning alone is
   insufficient/unreliable and doesn't persist across turns.
B. Sequential LoRA fine-tuning of a COPY of the frozen core, evaluated on
   all prior skills after each stage: expected to show the forgetting
   sawtooth ORGANISM's frozen-core-plus-organs design avoids. This is the
   headline contrast the whole project is measured against.

Baseline B trains a completely separate model copy via peft -- it NEVER
touches the orchestrator's real FrozenCore instance, whose weights must
never change (ORGANISM-SPEC.md section 2 [LOCKED]).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from organism.core import prompts
from organism.core.frozen_core import CORE_MODEL_NAME, Example, FrozenCore
from organism.eval.skills import grade_exact_match

# CORE-DECISION(v2): fixed LoRA hyperparameters for the baseline; not part of
# ORGANISM's own design, just what makes Baseline B a fair, standard comparison.
DEFAULT_LORA_R = 8
DEFAULT_LORA_ALPHA = 16
DEFAULT_LORA_DROPOUT = 0.05
DEFAULT_LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
DEFAULT_LORA_EPOCHS = 3
DEFAULT_LORA_LR = 1e-4
DEFAULT_LORA_BATCH_SIZE = 4
DEFAULT_LORA_MAX_LEN = 256


def _render_seed_block(seeds: list[Example]) -> str:
    return "\n".join(f'Input: "{e.query}" -> Output: "{e.answer}"' for e in seeds)


@dataclass
class BaselineAResult:
    skill: str
    n: int
    correct: int
    accuracy: float


def run_baseline_a(
    core: FrozenCore,
    skill: str,
    seeds: list[Example],
    eval_pairs: list[tuple[str, str]],
    max_new_tokens: int = 64,
) -> BaselineAResult:
    """Baseline A: the same K seeds given in-context per query, no training,
    no persistence -- a fresh prompt every time."""
    seed_block = _render_seed_block(seeds)
    correct = 0
    for query, expected in eval_pairs:
        prompt = prompts.render_fewshot_baseline_prompt(seed_block, query)
        got = core.generate(prompt, temperature=0.0, max_new_tokens=max_new_tokens)
        correct += grade_exact_match(got, expected)

    n = len(eval_pairs)
    return BaselineAResult(skill=skill, n=n, correct=correct, accuracy=correct / n if n else 0.0)


# ---------------------------------------------------------------------------
# Baseline B -- sequential LoRA fine-tuning of a copy of the core
# ---------------------------------------------------------------------------


def build_lora_core(
    model_name: str = CORE_MODEL_NAME,
    device: str = "cpu",
    r: int = DEFAULT_LORA_R,
    lora_alpha: int = DEFAULT_LORA_ALPHA,
    lora_dropout: float = DEFAULT_LORA_DROPOUT,
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES,
) -> tuple[PeftModel, PreTrainedTokenizerBase]:
    """A SEPARATE copy of the frozen core with LoRA adapters attached, for
    Baseline B only. This model IS meant to be fine-tuned -- it has nothing
    to do with the orchestrator's frozen, never-modified FrozenCore."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    model.to(device)
    return model, tokenizer


def _encode_pair_for_lora(
    tokenizer: PreTrainedTokenizerBase, query: str, answer: str, max_len: int
) -> tuple[list[int], list[int]]:
    """query\\nanswer<eos>, loss masked over the query span -- same "loss only
    on the answer" principle as organs/tokenizer.py, using the real tokenizer."""
    prompt_ids = tokenizer(f"{query}\n", add_special_tokens=True)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    input_ids = prompt_ids + answer_ids + [eos_id]
    labels = [-100] * len(prompt_ids) + answer_ids + [eos_id]
    return input_ids[:max_len], labels[:max_len]


def _collate_lora_batch(
    batch: list[tuple[list[int], list[int]]], pad_id: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(lab, dtype=torch.long)
        attention_mask[i, :n] = 1
    return input_ids.to(device), attention_mask.to(device), labels.to(device)


@dataclass
class LoraTrainResult:
    skill: str
    n_train: int
    epochs: int
    steps: int
    wall_clock_seconds: float
    final_loss: float


def finetune_lora_on_skill(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    pairs: list[tuple[str, str]],
    skill: str,
    epochs: int = DEFAULT_LORA_EPOCHS,
    lr: float = DEFAULT_LORA_LR,
    batch_size: int = DEFAULT_LORA_BATCH_SIZE,
    max_len: int = DEFAULT_LORA_MAX_LEN,
    device: str = "cpu",
) -> LoraTrainResult:
    """Fine-tune `model`'s LoRA adapters on one skill's amplified data. Called
    once per skill, in sequence, by the Baseline B harness stage -- this is
    what's expected to produce the forgetting sawtooth on prior skills."""
    import time

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded = [_encode_pair_for_lora(tokenizer, q, a, max_len) for q, a in pairs]

    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr
    )

    start = time.time()
    step = 0
    final_loss = 0.0
    for _ in range(epochs):
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i : i + batch_size]
            if not batch:
                continue
            input_ids, attention_mask, labels = _collate_lora_batch(batch, pad_id, device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            final_loss = loss.item()
            step += 1

    model.eval()
    return LoraTrainResult(
        skill=skill,
        n_train=len(pairs),
        epochs=epochs,
        steps=step,
        wall_clock_seconds=time.time() - start,
        final_loss=final_loss,
    )


@dataclass
class LoraEvalResult:
    skill: str
    n: int
    correct: int
    accuracy: float


@dataclass
class BaselineBStageResult:
    skill: str
    n_train: int
    train_result: LoraTrainResult
    # {skill: held-out accuracy}, every skill fine-tuned on so far (including
    # this one), measured after this stage -- directly comparable to
    # SkillTrialResult.retention from eval/harness.py's ORGANISM condition.
    retention: dict[str, float] = field(default_factory=dict)


def run_baseline_b_sequential(
    skill_order: list[str],
    train_examples_by_skill: dict[str, list[Example]],
    held_out_sets: dict[str, list[tuple[str, str]]],
    device: str = "cpu",
    verbose: bool = True,
) -> list[BaselineBStageResult]:
    """ORGANISM-SPEC.md section 8's Baseline B: sequentially LoRA fine-tune
    ONE model copy on each skill in `skill_order`, in order, evaluating
    retention on every skill fine-tuned so far after each stage -- expected
    to show the forgetting sawtooth that motivates ORGANISM's frozen-core
    design (this is "the headline contrast the whole project is measured
    against").

    `train_examples_by_skill`/`held_out_sets` must come from the SAME
    `run_sequential_protocol` call used for the ORGANISM condition (its
    SkillTrialResult.train_examples and SequentialProtocolResult.held_out_sets)
    so both conditions train and evaluate on IDENTICAL data -- reusing a
    fresh, independent amplify() call here would let differences in sampled
    data (not the frozen-vs-finetuned design) explain any accuracy gap.

    Skills ORGANISM itself failed to register have no train_examples (empty
    list) and are silently skipped here too -- there is nothing to fine-tune
    on, and Baseline B was never meant to out-run ORGANISM's own acquisition
    step, only to contrast RETENTION behavior on skills both conditions
    actually learned.
    """
    model, tokenizer = build_lora_core(device=device)
    results: list[BaselineBStageResult] = []
    taught: list[str] = []

    for skill in skill_order:
        pairs = [(e.query, e.answer) for e in train_examples_by_skill.get(skill, [])]
        if not pairs:
            if verbose:
                print(f"  [baseline B] {skill}: skipped (no train_examples)", flush=True)
            continue

        train_result = finetune_lora_on_skill(model, tokenizer, pairs, skill, device=device)
        taught.append(skill)

        retention = {
            s: evaluate_lora_on_skill(model, tokenizer, s, held_out_sets[s], device=device).accuracy
            for s in taught
        }
        results.append(
            BaselineBStageResult(
                skill=skill, n_train=len(pairs), train_result=train_result, retention=retention
            )
        )
        if verbose:
            print(f"  [baseline B] {skill}: retention={retention}", flush=True)

    return results


@torch.no_grad()
def evaluate_lora_on_skill(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    skill: str,
    eval_pairs: list[tuple[str, str]],
    max_new_tokens: int = 64,
    device: str = "cpu",
) -> LoraEvalResult:
    """Exact-match accuracy of the (possibly-forgetting) LoRA model on fresh
    samples of `skill` -- called on every prior skill after each new LoRA
    fine-tuning stage to trace the retention/forgetting curve."""
    model.eval()
    correct = 0
    for query, expected in eval_pairs:
        prompt_ids = tokenizer(f"{query}\n", add_special_tokens=True, return_tensors="pt").to(device)
        output_ids = model.generate(
            **prompt_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_tokens = output_ids[0, prompt_ids["input_ids"].shape[1] :]
        got = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        correct += grade_exact_match(got, expected)

    n = len(eval_pairs)
    return LoraEvalResult(skill=skill, n=n, correct=correct, accuracy=correct / n if n else 0.0)
