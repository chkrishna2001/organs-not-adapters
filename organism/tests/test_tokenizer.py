from organism.organs.tokenizer import ByteTokenizer, IGNORE_INDEX


def test_encode_decode_roundtrip():
    tok = ByteTokenizer()
    text = "hello world 123 !@#"
    assert tok.decode(tok.encode(text)) == text


def test_encode_pair_format_and_masking():
    tok = ByteTokenizer()
    enc = tok.encode_pair("hi", "bye")

    query_ids = tok.encode("hi")
    answer_ids = tok.encode("bye")
    expected_input = [tok.bos_id] + query_ids + [tok.sep_id] + answer_ids + [tok.eos_id]
    assert enc.input_ids == expected_input

    # Everything up to and including SEP is masked; answer + EOS carry loss.
    prefix_len = 1 + len(query_ids) + 1
    assert enc.labels[:prefix_len] == [IGNORE_INDEX] * prefix_len
    assert enc.labels[prefix_len:] == answer_ids + [tok.eos_id]


def test_encode_pair_respects_max_len():
    tok = ByteTokenizer()
    enc = tok.encode_pair("a long query here", "a long answer here", max_len=6)
    assert len(enc.input_ids) == 6
    assert len(enc.labels) == 6


def test_encode_prompt_ends_with_sep():
    tok = ByteTokenizer()
    ids = tok.encode_prompt("test query")
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.sep_id


def test_pad_batch():
    tok = ByteTokenizer()
    seqs = [[1, 2, 3], [1]]
    padded = tok.pad_batch(seqs, pad_value=tok.pad_id)
    assert padded == [[1, 2, 3], [1, tok.pad_id, tok.pad_id]]


def test_vocab_size_covers_all_ids():
    tok = ByteTokenizer()
    all_ids = list(range(256)) + [tok.bos_id, tok.eos_id, tok.sep_id, tok.pad_id]
    assert max(all_ids) == tok.vocab_size - 1
    assert len(set(all_ids)) == tok.vocab_size
