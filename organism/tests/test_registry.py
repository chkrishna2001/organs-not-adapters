from pathlib import Path

from organism.registry.registry import CapabilityCard, Registry


def make_card(name: str = "rot13_cipher") -> dict:
    return {
        "name": name,
        "description": "Encodes English text using the ROT13 letter substitution.",
        "example_queries": ["Encode 'hello' in the cipher"],
        "io_format": "input: plain text instruction; output: encoded string only",
        "checkpoint": f"runs/organs/{name}/best.pt",
        "seed_accuracy": 1.0,
        "val_accuracy": 0.97,
    }


def test_add_get_roundtrip(tmp_path: Path):
    reg = Registry(cards_dir=tmp_path)
    reg.add(make_card())

    card = reg.get("rot13_cipher")
    assert card is not None
    assert isinstance(card, CapabilityCard)
    assert card.description.startswith("Encodes English text")
    assert card.seed_accuracy == 1.0


def test_list_empty_registry(tmp_path: Path):
    reg = Registry(cards_dir=tmp_path)
    assert reg.list() == []
    assert len(reg) == 0


def test_list_multiple(tmp_path: Path):
    reg = Registry(cards_dir=tmp_path)
    reg.add(make_card("rot13_cipher"))
    reg.add(make_card("reverse_word"))
    names = sorted(c.name for c in reg.list())
    assert names == ["reverse_word", "rot13_cipher"]
    assert len(reg) == 2


def test_add_missing_required_field_raises(tmp_path: Path):
    reg = Registry(cards_dir=tmp_path)
    bad_card = make_card()
    del bad_card["io_format"]
    try:
        reg.add(bad_card)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_match_or_new_defaults_to_spawn(tmp_path: Path):
    reg = Registry(cards_dir=tmp_path)
    reg.add(make_card())
    assert reg.match_or_new("some wildly unrelated inferred rule about breakfast") is None


def make_reverse_word_card() -> dict:
    return {
        "name": "reverse_word",
        "description": "Reverses the letters within each word of the input text.",
        "example_queries": ["Reverse the letters in 'hello world'"],
        "io_format": "input: plain text instruction; output: reversed string only",
        "checkpoint": "runs/organs/reverse_word/best.pt",
        "seed_accuracy": 1.0,
        "val_accuracy": 0.95,
    }


def test_retrieve_ranks_semantically_relevant_card_first(tmp_path: Path):
    reg = Registry(cards_dir=tmp_path)
    reg.add(make_card())
    reg.add(make_reverse_word_card())

    results = reg.retrieve("Please apply rot13 encoding to this sentence")
    assert results[0][0].name == "rot13_cipher"

    results = reg.retrieve("Please reverse the letters in each word of this sentence")
    assert results[0][0].name == "reverse_word"


def test_retrieve_top_k_limits_results(tmp_path: Path):
    reg = Registry(cards_dir=tmp_path)
    reg.add(make_card())
    reg.add(make_reverse_word_card())
    results = reg.retrieve("some query", top_k=1)
    assert len(results) == 1


def test_match_or_new_above_threshold_proposes_extend(tmp_path: Path):
    # NOTE: MiniLM cosine similarity for related-but-not-identical phrasing lands
    # well below the spec's suggested 0.85 default (an exact substring match here
    # only scores ~0.83) -- that default is explicitly meant to be tuned on real
    # eval data (ORGANISM-SPEC.md section 6), not treated as exact. This test
    # uses a threshold the data actually supports; see CORE-DECISION note in
    # registry.py.
    reg = Registry(cards_dir=tmp_path)
    reg.add(make_card())
    match = reg.match_or_new(
        "Encodes English text using the ROT13 letter substitution.", threshold=0.7
    )
    assert match == "rot13_cipher"
