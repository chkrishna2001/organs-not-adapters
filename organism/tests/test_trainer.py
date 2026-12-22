from pathlib import Path

import torch

from organism.eval.skills import rot13
from organism.loop.loss_reweighting import compute_example_weights
from organism.organs.model import TinyLM, TinyLMConfig
from organism.organs.tokenizer import ByteTokenizer
from organism.organs.trainer import (
    TrainConfig,
    exact_match_accuracy,
    generate_answer,
    seed_everything,
    train,
)


def test_seed_everything_produces_bit_identical_model_init():
    # The bug this guards against: constructing TinyLM BEFORE calling
    # train() (as organism.loop.orchestrator.run_acquisition_loop and every
    # ad-hoc script does) never actually controlled initialization when
    # only train()'s internal torch.manual_seed(config.seed) existed --
    # that call happens too late, after nn.init.normal_ already consumed
    # the (unseeded) global RNG. seed_everything() must be called BEFORE
    # construction to fix this; this test is the cheap, fast check that it
    # actually works, before spending any real training time on it.
    config = TinyLMConfig.from_yaml("organism/configs/organ_1m.yaml")

    seed_everything(4)
    model_a = TinyLM(config)

    seed_everything(4)
    model_b = TinyLM(config)

    params_a = list(model_a.parameters())
    params_b = list(model_b.parameters())
    assert len(params_a) == len(params_b)
    for p_a, p_b in zip(params_a, params_b):
        assert torch.equal(p_a, p_b)


def test_seed_everything_different_seeds_produce_different_init():
    # Sanity check on the other direction: this must be a real seed, not a
    # no-op that happens to always produce the same weights regardless.
    config = TinyLMConfig.from_yaml("organism/configs/organ_1m.yaml")

    seed_everything(4)
    model_a = TinyLM(config)

    seed_everything(5)
    model_b = TinyLM(config)

    any_different = any(
        not torch.equal(p_a, p_b) for p_a, p_b in zip(model_a.parameters(), model_b.parameters())
    )
    assert any_different

_WORDS = [
    "cat", "dog", "sun", "fox", "run", "sky", "ice", "red",
    "big", "top", "wet", "fly", "sea", "map", "toy", "gym",
]


def test_train_overfits_tiny_dataset(tmp_path):
    pairs = [(f"Encode '{w}' in the cipher", rot13(w)) for w in _WORDS]
    train_pairs, val_pairs = pairs[:12], pairs[12:]

    config = TinyLMConfig.from_yaml("organism/configs/organ_1m.yaml")
    config.context_len = 32  # sequences here are short; keep the RoPE cache small
    model = TinyLM(config)
    tokenizer = ByteTokenizer()

    train_config = TrainConfig(
        batch_size=4,
        lr=3e-3,
        max_epochs=150,
        early_stop_patience=150,  # this sanity check should run to completion
        eval_every_n_steps=3,
    )

    result = train(
        model, tokenizer, train_pairs, val_pairs, train_config, checkpoint_dir=tmp_path
    )

    assert Path(result.checkpoint_path).exists()
    assert result.num_params == model.num_params()
    assert result.steps_trained > 0

    # A ~1M param model should easily memorize 12 short ROT13 examples.
    accuracy = exact_match_accuracy(model, tokenizer, train_pairs, device="cpu")
    assert accuracy >= 0.5


def test_train_weights_causally_lowers_rare_example_loss(tmp_path):
    # Direct causal test of organism.loop.loss_reweighting: 9 copies of a
    # "common" answer vs 1 "rare" answer, all in one batch every step, same
    # weight init and same shuffle seed for both runs (only train_weights
    # differs) -- the rare example's own held-out loss must end up lower
    # under weighting than without it, or the reweighting mechanism isn't
    # doing anything.
    common_pairs = [(f"assign planner task {i}", '{"agent": "planner"}') for i in range(9)]
    rare_pair = ("assign rareagent task", '{"agent": "rareagent"}')
    pairs = common_pairs + [rare_pair]
    weights = compute_example_weights(pairs)

    config = TinyLMConfig.from_yaml("organism/configs/organ_1m.yaml")
    config.context_len = 64
    tokenizer = ByteTokenizer()
    train_config = TrainConfig(
        batch_size=10,  # every example in one batch, every step
        lr=3e-3,
        max_epochs=40,
        early_stop_patience=1000,  # never early-stop mid-run
        eval_every_n_steps=1000,   # never eval mid-run either
    )

    def rare_example_loss(model) -> float:
        enc = tokenizer.encode_pair(rare_pair[0], rare_pair[1], max_len=config.context_len)
        input_ids = torch.tensor([enc.input_ids])
        labels = torch.tensor([enc.labels])
        with torch.no_grad():
            _, loss = model(input_ids, labels)
        return loss.item()

    torch.manual_seed(0)
    model_unweighted = TinyLM(config)
    train(model_unweighted, tokenizer, pairs, pairs, train_config, checkpoint_dir=tmp_path / "unweighted")
    loss_unweighted = rare_example_loss(model_unweighted)

    torch.manual_seed(0)
    model_weighted = TinyLM(config)
    train(
        model_weighted, tokenizer, pairs, pairs, train_config,
        checkpoint_dir=tmp_path / "weighted", train_weights=weights,
    )
    loss_weighted = rare_example_loss(model_weighted)

    assert loss_weighted < loss_unweighted


def test_train_weights_none_is_byte_identical_to_prior_behavior(tmp_path):
    # train_weights=None (the default) must reproduce the exact prior
    # code path -- same seed, same data, same result as calling train()
    # without the new parameter at all.
    pairs = [(f"Encode '{w}' in the cipher", rot13(w)) for w in _WORDS[:8]]

    config = TinyLMConfig.from_yaml("organism/configs/organ_1m.yaml")
    config.context_len = 32
    tokenizer = ByteTokenizer()
    train_config = TrainConfig(batch_size=4, lr=3e-3, max_epochs=5, eval_every_n_steps=2)

    torch.manual_seed(0)
    model_a = TinyLM(config)
    result_a = train(model_a, tokenizer, pairs, pairs, train_config, checkpoint_dir=tmp_path / "a")

    torch.manual_seed(0)
    model_b = TinyLM(config)
    result_b = train(
        model_b, tokenizer, pairs, pairs, train_config, checkpoint_dir=tmp_path / "b", train_weights=None,
    )

    assert result_a.steps_trained == result_b.steps_trained
    assert result_a.best_val_loss == result_b.best_val_loss
    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(p_a, p_b)
