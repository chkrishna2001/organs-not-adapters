"""Organ training loop: AdamW, cosine schedule, early stopping, checkpointing.

See ORGANISM-SPEC.md section 5. Loss is computed only on the answer span (the
tokenizer already masks the query+SEP prefix with IGNORE_INDEX).
"""

from __future__ import annotations

import random
import time
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from organism.organs.model import TinyLM
from organism.organs.tokenizer import IGNORE_INDEX, ByteTokenizer


def seed_everything(seed: int) -> None:
    """Seed every RNG this project's training path can consume: Python's
    `random`, numpy (if installed), and torch (CPU + CUDA).

    Bug this fixes: `train()` used to call `torch.manual_seed(config.seed)`
    at ITS OWN start, but callers (organism.loop.orchestrator.
    run_acquisition_loop, agent_scope_test.py, and any one-off script)
    construct the `TinyLM` model -- which draws its initial weights via
    `nn.init.normal_`, consuming the GLOBAL torch RNG -- BEFORE calling
    train() at all. That means model initialization was never actually
    controlled by `config.seed`; it depended on whatever the process's
    ambient (unseeded, OS-entropy-derived) RNG state happened to be at
    construction time, which differs across every separate process
    invocation. Confirmed via a real experiment this session: two
    "same seed=4" training runs (a loss-reweighting A/B test and an
    organ-size escalation test) both regressed accuracy by the same
    magnitude and landed on the identical number, which is what prompted
    tracing this down -- initialization was never actually fixed across
    those runs, so part of the apparent effect could have been
    uncontrolled init noise instead.

    Callers must call this BEFORE constructing the model (and before
    building any dataset/dataloader), not just before calling train() --
    see `run_acquisition_loop`'s call site for the fix. `train()` itself
    still calls this again at its own start (harmless: re-seeding with the
    same value resets the RNG stream, so the DataLoader's shuffle order
    stays exactly as deterministic as before, independent of how many
    random draws model construction consumed in between) so `train()`
    remains safe to call standalone/reproducibly even if a caller forgets.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


LR_HORIZON_EPOCHS = 150      # the cosine schedule's span when the epoch ceiling is lifted (limits.py)

@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.01
    max_epochs: int = 30
    early_stop_patience: int = 5  # evals without val-loss improvement
    val_fraction: float = 0.10
    eval_every_n_steps: int = 50
    grad_clip: float = 1.0
    seed: int = 0
    # Hard resource cap on training wall-clock time (None = no cap, the original
    # behavior). Deterministic: when hit, training stops and the best checkpoint is kept.
    max_wall_clock_seconds: Optional[float] = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with open(path) as f:
            d = yaml.safe_load(f)
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


class PairDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tokenizer: ByteTokenizer, max_len: int):
        self.encoded = []
        n_truncated = 0
        for q, a in pairs:
            full_len = len(tokenizer.encode_pair(q, a).input_ids)
            if full_len > max_len:
                n_truncated += 1
            self.encoded.append(tokenizer.encode_pair(q, a, max_len=max_len))
        if n_truncated:
            warnings.warn(
                f"{n_truncated}/{len(pairs)} training pairs exceeded context_len={max_len} "
                "and were truncated -- their answer/EOS supervision is cut off, which can "
                "prevent the model from ever learning to stop generating. Increase "
                "context_len or shorten the skill's queries/answers.",
                stacklevel=2,
            )

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int):
        return self.encoded[idx]


def make_collate_fn(pad_id: int):
    def collate(batch):
        max_len = max(len(e.input_ids) for e in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
        for i, e in enumerate(batch):
            n = len(e.input_ids)
            input_ids[i, :n] = torch.tensor(e.input_ids, dtype=torch.long)
            labels[i, :n] = torch.tensor(e.labels, dtype=torch.long)
        return input_ids, labels

    return collate


class WeightedPairDataset(Dataset):
    """Same encoding as `PairDataset`, plus a per-example scalar weight --
    kept as a fully separate class (not an optional-weights branch inside
    `PairDataset`) so every existing caller of `PairDataset`/
    `make_collate_fn` is byte-for-byte unaffected."""

    def __init__(
        self, pairs: list[tuple[str, str]], weights: list[float], tokenizer: ByteTokenizer, max_len: int
    ):
        assert len(pairs) == len(weights), "one weight per training pair is required"
        self._inner = PairDataset(pairs, tokenizer, max_len)
        self.weights = weights

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, idx: int):
        return self._inner[idx], self.weights[idx]


def make_weighted_collate_fn(pad_id: int):
    base_collate = make_collate_fn(pad_id)

    def collate(batch):
        encoded_batch = [item[0] for item in batch]
        weights = torch.tensor([item[1] for item in batch], dtype=torch.float32)
        input_ids, labels = base_collate(encoded_batch)
        return input_ids, labels, weights

    return collate


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Per-example-weighted answer-span loss. Mirrors TinyLM.forward's own
    shift convention exactly (logits[:, :-1] predicts labels[:, 1:]) since
    it's computing the identical loss, just with a per-example weighted mean
    instead of a flat mean over every token in the batch.

    Per-example loss is the mean over that example's own non-ignored
    (answer-span) tokens, THEN weighted-averaged across the batch -- so an
    example's weight scales its whole-answer contribution once, not once
    per byte of a possibly-longer-or-shorter answer.
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    per_token_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(shift_labels.shape)
    mask = (shift_labels != IGNORE_INDEX).float()
    per_example_loss = (per_token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return (per_example_loss * weights).sum() / weights.sum().clamp(min=1e-8)


@dataclass
class TrainResult:
    best_val_loss: float
    epochs_trained: int
    steps_trained: int
    wall_clock_seconds: float
    checkpoint_path: str
    num_params: int
    # Core supervision record (only filled when train() gets a `supervisor`): one entry
    # per supervisor call with the loss rows it saw and the decision it returned.
    supervisor_log: list = field(default_factory=list)
    stop_reason: str = ""
    # every validation eval's {step, epoch, train_loss, val_loss, best_val_loss} (2026-12-07, trial tool)
    loss_rows: list = field(default_factory=list)
    # where the lowest validation loss was reached (the state best.pt holds); 0 when no eval ran (2026-12-08)
    best_step: int = 0
    best_epoch: int = 0


@torch.no_grad()
def evaluate_loss(model: TinyLM, loader: DataLoader, device: str) -> float:
    model.eval()
    total_loss, total_batches = 0.0, 0
    for input_ids, labels in loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        _, loss = model(input_ids, labels)
        total_loss += loss.item()
        total_batches += 1
    model.train()
    return total_loss / max(total_batches, 1)


# Optional observer for live training progress (Phase 5 UI loss curve). Called after
# every validation eval with a plain dict; None (the default) means no call at all,
# so training behavior is identical whether or not anything is listening.
PROGRESS_HOOK: Optional[Callable[[dict], None]] = None


def train(
    model: TinyLM,
    tokenizer: ByteTokenizer,
    train_pairs: list[tuple[str, str]],
    val_pairs: list[tuple[str, str]],
    config: TrainConfig,
    checkpoint_dir: str | Path,
    device: Optional[str] = None,
    verbose: bool = False,
    train_weights: Optional[list[float]] = None,
    supervisor: Optional[Callable[[list[dict]], str]] = None,
    supervise_every_evals: int = 5,
    hard_max_epochs: Optional[int] = None,
    extend_epochs: int = 50,
    save_checkpoints: bool = True,
) -> TrainResult:
    """`train_weights`, if given (one float per `train_pairs` entry, e.g.
    from organism.loop.loss_reweighting.compute_example_weights), switches
    the TRAINING loss only to a per-example weighted mean (see
    weighted_cross_entropy) -- val loss/early-stopping/checkpointing are
    unaffected, still computed on the natural unweighted val distribution,
    so best_val_loss stays comparable to an unweighted run. Defaults to
    None, which reproduces the exact prior code path unchanged.

    `supervisor` (core-managed lifecycle): if given, the patience early stop is
    replaced by a decision callback. Every `supervise_every_evals` validation evals it
    receives all loss rows so far ({step, epoch, train_loss, val_loss, best_val_loss})
    and returns "continue", "stop" or "extend" ("extend" adds `extend_epochs` to the
    planned budget). Deterministic caps still bind: `hard_max_epochs` (default
    config.max_epochs) and config.max_wall_clock_seconds. Anything other than the
    three words is treated as "continue" and logged. The learning-rate schedule spans
    the hard cap so extending does not train at a zero learning rate.

    `save_checkpoints=False` (the trial tool's brief trainings, scored in memory) writes no checkpoint file: the
    state at the lowest validation loss is kept in memory instead and loaded back into `model` at the end, so the
    returned model is the state best.pt would hold, as with a checkpointed run (2026-12-08)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    seed_everything(config.seed)

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best.pt"

    max_len = model.config.context_len
    if train_weights is not None:
        train_ds = WeightedPairDataset(train_pairs, train_weights, tokenizer, max_len)
        train_collate = make_weighted_collate_fn(tokenizer.pad_id)
    else:
        train_ds = PairDataset(train_pairs, tokenizer, max_len)
        train_collate = make_collate_fn(tokenizer.pad_id)
    val_ds = PairDataset(val_pairs, tokenizer, max_len)
    collate = make_collate_fn(tokenizer.pad_id)

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=train_collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    hard_cap_epochs = (hard_max_epochs or config.max_epochs) if supervisor is not None else config.max_epochs
    planned_epochs = config.max_epochs if supervisor is None else min(config.max_epochs, hard_cap_epochs)
    horizon = hard_cap_epochs if hard_cap_epochs <= 300 else max(LR_HORIZON_EPOCHS, config.max_epochs)  # a lifted ceiling is no horizon
    total_steps = max(len(train_loader) * horizon, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    best_state: dict = {}

    def save_checkpoint():
        if not save_checkpoints:
            best_state.clear()
            best_state.update({k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
            return
        torch.save(
            {"model_state_dict": model.state_dict(), "config": model.config.__dict__},
            checkpoint_path,
        )

    best_val_loss = float("inf")
    best_step = best_epoch = 0
    evals_without_improvement = 0
    step = 0
    epoch = 0
    start_time = time.time()
    stop = False
    stop_reason = ""
    loss_rows: list[dict] = []
    supervisor_log: list[dict] = []

    # CORE-DECISION: training continue/stop/extend: fixed epoch budget, never extended (inventory D5)
    # (with a `supervisor`, the budget is the core's to extend, up to hard_cap_epochs)
    epoch = -1
    while epoch + 1 < planned_epochs:
        epoch += 1
        if stop:
            break
        for batch in train_loader:
            if train_weights is not None:
                input_ids, labels, weights = batch
                input_ids, labels, weights = input_ids.to(device), labels.to(device), weights.to(device)
                logits, _ = model(input_ids)
                loss = weighted_cross_entropy(logits, labels, weights)
            else:
                input_ids, labels = batch
                input_ids, labels = input_ids.to(device), labels.to(device)
                _, loss = model(input_ids, labels)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            if scheduler.last_epoch < total_steps:      # past the horizon the rate stays at its end value
                scheduler.step()
            step += 1

            if step % config.eval_every_n_steps == 0:
                val_loss = evaluate_loss(model, val_loader, device)
                if PROGRESS_HOOK is not None:
                    PROGRESS_HOOK({
                        "step": step, "total_steps": total_steps, "epoch": epoch + 1,
                        "train_loss": float(loss.item()), "val_loss": float(val_loss),
                        "best_val_loss": float(min(best_val_loss, val_loss)),
                    })
                if verbose:
                    print(
                        f"  step {step}/{total_steps} epoch {epoch + 1} "
                        f"val_loss={val_loss:.4f} best={best_val_loss:.4f}",
                        flush=True,
                    )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_step, best_epoch = step, epoch + 1
                    evals_without_improvement = 0
                    save_checkpoint()
                else:
                    evals_without_improvement += 1
                    # CORE-DECISION: training continue/stop/extend: fixed patience early stop (inventory D5)
                    if supervisor is None and evals_without_improvement >= config.early_stop_patience:
                        stop, stop_reason = True, "patience"
                        break
                loss_rows.append({"step": step, "epoch": epoch + 1, "train_loss": round(float(loss.item()), 4),
                                  "val_loss": round(float(val_loss), 4), "best_val_loss": round(float(best_val_loss), 4)})
                if (config.max_wall_clock_seconds is not None
                        and time.time() - start_time >= config.max_wall_clock_seconds):
                    stop, stop_reason = True, "wall_clock_cap"
                    break
                if supervisor is not None and len(loss_rows) % supervise_every_evals == 0:
                    decision = supervisor(list(loss_rows))
                    supervisor_log.append({"step": step, "epoch": epoch + 1, "n_rows": len(loss_rows),
                                           "decision": decision, "planned_epochs_before": planned_epochs})
                    if decision == "stop":
                        stop, stop_reason = True, "supervisor_stop"
                        break
                    if decision == "extend":
                        planned_epochs = min(planned_epochs + extend_epochs, hard_cap_epochs)

    if save_checkpoints and not checkpoint_path.exists():
        # Training data smaller than one eval window, or val loss never improved
        # from +inf -- checkpoint whatever we have so a result always exists.
        best_val_loss = evaluate_loss(model, val_loader, device)
        save_checkpoint()
    if not save_checkpoints and best_state:
        model.load_state_dict(best_state)

    return TrainResult(
        best_val_loss=best_val_loss,
        epochs_trained=epoch + 1,
        steps_trained=step,
        wall_clock_seconds=time.time() - start_time,
        checkpoint_path=str(checkpoint_path),
        num_params=model.num_params(),
        supervisor_log=supervisor_log,
        stop_reason=stop_reason or "epoch_budget",
        loss_rows=loss_rows,
        best_step=best_step,
        best_epoch=best_epoch,
    )


def load_checkpoint_model(checkpoint_path: str, device: str) -> TinyLM:
    """Reload a trained checkpoint's weights into a freshly-sized `TinyLM`
    (sized from the checkpoint's OWN saved config, `save_checkpoint`'s
    `model.config.__dict__` above -- not the caller's current config, which
    might not match) -- the sequential fine-tune pattern (FINDINGS.md's
    "Sequential (curriculum) combination is REQUIRED when combining
    multiple data interventions" standing rule, Episodes 25/32/38) needs a
    model object holding the JUST-TRAINED weights before a further `train()`
    call on an expanded pool, never a fresh random init. Mirrors
    `scripts/agent_scope_organ2m_seedmerge_sequential_seeds_0_4_gpu.py`'s
    own reload step exactly: `torch.load` -> `TinyLM(TinyLMConfig(**ckpt["config"]))`
    -> `load_state_dict`.
    """
    from organism.organs.model import TinyLMConfig

    ckpt = torch.load(checkpoint_path, map_location=device)
    model = TinyLM(TinyLMConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    return model


@torch.no_grad()
def generate_answer(
    model: TinyLM,
    tokenizer: ByteTokenizer,
    query: str,
    device: str,
    max_new_tokens: int = 256,
) -> str:
    model.eval()
    # `device` here is the caller's authoritative choice (e.g. gate-checking
    # explicitly on CPU after GPU training) -- the model must follow it, not
    # just the input tensor, or embedding lookups mismatch device (confirmed
    # via a real CUDA run: "Expected all tensors to be on the same device").
    model.to(device)
    prompt_ids = tokenizer.encode_prompt(query)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids = model.generate(
        input_ids, max_new_tokens=max_new_tokens, eos_id=tokenizer.eos_id, temperature=0.0
    )
    generated = out_ids[0, len(prompt_ids) :].tolist()
    if tokenizer.eos_id in generated:
        generated = generated[: generated.index(tokenizer.eos_id)]
    return tokenizer.decode(generated)


def exact_match_accuracy(
    model: TinyLM,
    tokenizer: ByteTokenizer,
    pairs: list[tuple[str, str]],
    device: str,
) -> float:
    correct = 0
    for query, answer in pairs:
        pred = generate_answer(model, tokenizer, query, device)
        if pred == answer:
            correct += 1
    return correct / len(pairs) if pairs else 0.0
