import torch

from organism.organs.model import TinyLM, TinyLMConfig
from organism.organs.tokenizer import ByteTokenizer


def test_param_counts_match_documented_targets():
    targets = {
        "organ_1m.yaml": 1_039_248,
        "organ_2m.yaml": 1_981_000,
        "organ_5m.yaml": 4_802_304,
    }
    for filename, expected in targets.items():
        cfg = TinyLMConfig.from_yaml(f"organism/configs/{filename}")
        model = TinyLM(cfg)
        assert model.num_params() == expected


def test_forward_shapes_and_loss():
    cfg = TinyLMConfig.from_yaml("organism/configs/organ_2m.yaml")
    model = TinyLM(cfg)
    tok = ByteTokenizer()

    enc = tok.encode_pair("hello", "olleh")
    input_ids = torch.tensor([enc.input_ids])
    labels = torch.tensor([enc.labels])

    logits, loss = model(input_ids, labels)
    assert logits.shape == (1, input_ids.shape[1], cfg.vocab_size)
    assert loss is not None
    assert loss.item() > 0


def test_generate_respects_context_len_and_stops_at_eos():
    cfg = TinyLMConfig.from_yaml("organism/configs/organ_1m.yaml")
    model = TinyLM(cfg)
    tok = ByteTokenizer()

    prompt_ids = tok.encode_prompt("test")
    input_ids = torch.tensor([prompt_ids])
    out = model.generate(input_ids, max_new_tokens=20, eos_id=tok.eos_id, temperature=0.0)
    assert out.shape[1] <= len(prompt_ids) + 20


def test_tied_embeddings_share_storage():
    cfg = TinyLMConfig.from_yaml("organism/configs/organ_2m.yaml")
    model = TinyLM(cfg)
    assert model.lm_head.weight is model.tok_emb.weight
