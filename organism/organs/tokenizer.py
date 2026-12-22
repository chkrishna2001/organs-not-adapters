"""Shared byte-level tokenizer used by every organ.

256 raw byte tokens (ids 0-255) + 4 special tokens (BOS, EOS, SEP, PAD). Byte-level
guarantees no OOV on invented DSLs/ciphers and keeps the vocab embedding tiny (see
ORGANISM-SPEC.md section 5). Training format per sample: `BOS query SEP answer EOS`,
loss computed only on the answer span.
"""

from __future__ import annotations

from dataclasses import dataclass

VOCAB_SIZE = 260  # 256 bytes + BOS + EOS + SEP + PAD

BOS_ID = 256
EOS_ID = 257
SEP_ID = 258
PAD_ID = 259

IGNORE_INDEX = -100  # torch.nn.CrossEntropyLoss default ignore_index


@dataclass
class Encoded:
    input_ids: list[int]
    labels: list[int]  # IGNORE_INDEX everywhere except the answer span + EOS


class ByteTokenizer:
    """Stateless byte-level tokenizer. No vocabulary file, no training."""

    vocab_size = VOCAB_SIZE
    bos_id = BOS_ID
    eos_id = EOS_ID
    sep_id = SEP_ID
    pad_id = PAD_ID

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        byte_ids = [i for i in ids if 0 <= i <= 255]
        return bytes(byte_ids).decode("utf-8", errors="replace")

    def encode_pair(self, query: str, answer: str, max_len: int | None = None) -> Encoded:
        """`BOS query SEP answer EOS`, labels masked (IGNORE_INDEX) over query+SEP so
        loss is computed only on the answer span (through EOS)."""
        query_ids = self.encode(query)
        answer_ids = self.encode(answer)

        input_ids = [self.bos_id] + query_ids + [self.sep_id] + answer_ids + [self.eos_id]
        prefix_len = 1 + len(query_ids) + 1  # BOS + query + SEP
        labels = [IGNORE_INDEX] * prefix_len + answer_ids + [self.eos_id]

        if max_len is not None and len(input_ids) > max_len:
            input_ids = input_ids[:max_len]
            labels = labels[:max_len]

        return Encoded(input_ids=input_ids, labels=labels)

    def encode_prompt(self, query: str) -> list[int]:
        """`BOS query SEP` -- used at inference time to prime generation of the answer."""
        return [self.bos_id] + self.encode(query) + [self.sep_id]

    def pad_batch(
        self, sequences: list[list[int]], pad_value: int, max_len: int | None = None
    ) -> list[list[int]]:
        length = max_len or max(len(s) for s in sequences)
        return [s + [pad_value] * (length - len(s)) for s in sequences]
