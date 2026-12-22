"""Capability card store: one JSON file per trained organ, on disk, plus a
frozen-embedder vector per card for two-stage routing.

See ORGANISM-SPEC.md section 6 for the card schema, two-stage routing, and
match_or_new semantics.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from organism.registry.embedder import embed_texts

DEFAULT_CARDS_DIR = Path(__file__).parent / "cards"

REQUIRED_FIELDS = ("name", "description", "example_queries", "io_format", "checkpoint")


CARD_TEXT_KEYS = ("description", "example_queries", "io_format")  # what the router reads


@dataclass
class CapabilityCard:
    name: str
    description: str
    example_queries: list[str]
    io_format: str
    checkpoint: str
    seed_accuracy: float = 0.0
    val_accuracy: float = 0.0
    confidence_calibration: dict[str, float] = field(default_factory=dict)
    created_at: str = ""
    n_train: int = 0
    amplify_survival_rate: float = 0.0
    # Ep96, opt-in (organism/loop/core_owned.py). Neither is shown to the router or embedded.
    # answer_check: how answers of this organ are checked, chosen by the core ({} = confidence floor plus verify()).
    answer_check: dict = field(default_factory=dict)
    # routing_tests: user requests this card was tested with; later cards are tested against them.
    routing_tests: list = field(default_factory=list)

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CapabilityCard":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def embedding_text(self) -> str:
        return self.description + " " + " ".join(self.example_queries)


class Registry:
    """JSON-on-disk capability card store. Add, list, get, retrieve, match."""

    def __init__(self, cards_dir: Path | str = DEFAULT_CARDS_DIR):
        self.cards_dir = Path(cards_dir)
        self.cards_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, name: str) -> Path:
        return self.cards_dir / f"{name}.json"

    def _embedding_path_for(self, name: str) -> Path:
        return self.cards_dir / f"{name}.embedding.npy"

    def add(self, card: CapabilityCard | dict[str, Any]) -> None:
        if isinstance(card, dict):
            missing = [f for f in REQUIRED_FIELDS if f not in card]
            if missing:
                raise ValueError(f"Capability card missing required fields: {missing}")
            card = CapabilityCard.from_dict(card)
        self._path_for(card.name).write_text(json.dumps(card.to_dict(), indent=2))

        vector = embed_texts([card.embedding_text()])[0]
        np.save(self._embedding_path_for(card.name), vector)

    def get(self, name: str) -> Optional[CapabilityCard]:
        path = self._path_for(name)
        if not path.exists():
            return None
        return CapabilityCard.from_dict(json.loads(path.read_text()))

    def remove(self, name: str) -> None:
        """Withdraw a card (Ep97: the core may stop serving an organ). The organ's checkpoint is not touched."""
        self._path_for(name).unlink(missing_ok=True)
        self._embedding_path_for(name).unlink(missing_ok=True)

    # ---------------------------------------------------------- organ population (dev 2026-12-07, organ_population_dev.md)
    # A retired card leaves routing (list() and retrieve() only read cards_dir itself) but is kept, with its embedding,
    # in cards_dir/retired/; the organ's checkpoint is never touched. Checkpoint history lives in cards_dir/versions/,
    # not in the card, because the router reads cards.
    def _retired_dir(self) -> Path:
        return self.cards_dir / "retired"

    def _versions_path(self, name: str) -> Path:
        return self.cards_dir / "versions" / f"{name}.json"

    def retire(self, name: str) -> bool:
        """Unroute a serving card; False if no such serving card."""
        src = self._path_for(name)
        if not src.exists():
            return False
        dst = self._retired_dir()
        dst.mkdir(parents=True, exist_ok=True)
        src.replace(dst / src.name)
        emb = self._embedding_path_for(name)
        if emb.exists():
            emb.replace(dst / emb.name)
        return True

    def restore(self, name: str) -> bool:
        """Put a retired card back into routing; False if no such retired card or a serving card has the name."""
        src = self._retired_dir() / f"{name}.json"
        if not src.exists() or self._path_for(name).exists():
            return False
        src.replace(self._path_for(name))
        emb = self._retired_dir() / f"{name}.embedding.npy"
        if emb.exists():
            emb.replace(self._embedding_path_for(name))
        else:
            self.add(self.get(name))
        return True

    def retired(self) -> list[CapabilityCard]:
        d = self._retired_dir()
        return [CapabilityCard.from_dict(json.loads(p.read_text())) for p in sorted(d.glob("*.json"))] if d.exists() \
            else []

    def card(self, name: str) -> Optional[CapabilityCard]:
        """The card, serving or retired."""
        got = self.get(name)
        if got is None and (self._retired_dir() / f"{name}.json").exists():
            got = CapabilityCard.from_dict(json.loads((self._retired_dir() / f"{name}.json").read_text()))
        return got

    def nearest_any(self, query: str) -> tuple[Optional[str], Optional[float]]:
        """The nearest card by retrieval among serving AND retired cards (evidence only; routing never reads retired)."""
        named = [(c.name, self._embedding_path_for(c.name)) for c in self.list()]
        named += [(c.name, self._retired_dir() / f"{c.name}.embedding.npy") for c in self.retired()]
        named = [(n, p) for n, p in named if p.exists()]
        if not named:
            return None, None
        sims = np.stack([np.load(p) for _n, p in named]) @ embed_texts([query])[0]
        i = int(np.argmax(sims))
        return named[i][0], float(sims[i])

    def versions(self, name: str) -> list[dict]:
        p = self._versions_path(name)
        return json.loads(p.read_text()) if p.exists() else []

    def replace_checkpoint(self, name: str, checkpoint: str, note: str = "") -> str:
        """Point a serving card at a new checkpoint; the old one is recorded (and kept on disk). Returns the old one."""
        card = self.get(name)
        if card is None:
            raise KeyError(f"no serving card {name!r}")
        old = card.checkpoint
        self._push_version(name, {"kind": "checkpoint", "checkpoint": old, "replaced_by": checkpoint, "note": note})
        card.checkpoint = checkpoint
        self._path_for(name).write_text(json.dumps(card.to_dict(), indent=2))  # same text, same embedding
        return old

    def revert_checkpoint(self, name: str) -> Optional[str]:
        """Undo the last replace_checkpoint; returns the checkpoint now served, or None if the last change of this card
        was not a checkpoint change (or there is none)."""
        history = self.versions(name)
        card = self.get(name)
        if not history or card is None or history[-1].get("kind", "checkpoint") != "checkpoint":
            return None
        last = history.pop()
        card.checkpoint = last["checkpoint"]
        self._path_for(name).write_text(json.dumps(card.to_dict(), indent=2))
        self._versions_path(name).write_text(json.dumps(history, indent=2))
        return card.checkpoint

    def replace_card_text(self, name: str, text: dict, note: str = "") -> dict:
        """Give a serving card new routing text (description, example_queries, io_format); the old text is recorded in
        the version file and the embedding is recomputed. Returns the old text."""
        card = self.get(name)
        if card is None:
            raise KeyError(f"no serving card {name!r}")
        old = {k: getattr(card, k) for k in CARD_TEXT_KEYS}
        new = {k: text[k] for k in CARD_TEXT_KEYS}
        self._push_version(name, {"kind": "card", "card": old, "replaced_by": new, "note": note})
        for k, v in new.items():
            setattr(card, k, v)
        self.add(card)
        return old

    def revert_card_text(self, name: str) -> Optional[dict]:
        """Undo the last replace_card_text; returns the text now served, or None if the last change of this card was not
        a card text change (or there is none)."""
        history = self.versions(name)
        card = self.get(name)
        if not history or card is None or history[-1].get("kind") != "card":
            return None
        last = history.pop()
        for k, v in last["card"].items():
            setattr(card, k, v)
        self.add(card)
        self._versions_path(name).write_text(json.dumps(history, indent=2))
        return dict(last["card"])

    def _push_version(self, name: str, entry: dict) -> None:
        history = self.versions(name) + [{**entry, "at": datetime.now(timezone.utc).isoformat()}]
        self._versions_path(name).parent.mkdir(parents=True, exist_ok=True)
        self._versions_path(name).write_text(json.dumps(history, indent=2))

    def list(self) -> list[CapabilityCard]:
        return [
            CapabilityCard.from_dict(json.loads(p.read_text()))
            for p in sorted(self.cards_dir.glob("*.json"))
        ]

    def __len__(self) -> int:
        return len(list(self.cards_dir.glob("*.json")))

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> list[tuple[CapabilityCard, float]]:
        """Cosine-similarity retrieval over registered cards' embeddings, sorted
        descending. Retrieval stage of two-stage routing (ORGANISM-SPEC.md
        section 6) -- `top_k`/floor-check policy lives in the caller (orchestrator),
        not here."""
        cards = self.list()
        if not cards:
            return []
        vectors = np.stack([np.load(self._embedding_path_for(c.name)) for c in cards])
        query_vec = embed_texts([query])[0]
        sims = vectors @ query_vec
        order = np.argsort(-sims)
        if top_k is not None:
            order = order[:top_k]
        return [(cards[i], float(sims[i])) for i in order]

    # CORE-DECISION(v2): threshold is a hardcoded default (spec's suggested 0.85);
    # empirically MiniLM cosine similarity for related-but-not-identical phrasing
    # lands well below that (an exact substring match only scores ~0.83) -- this
    # needs tuning on real eval data (ORGANISM-SPEC.md section 6), and at full
    # scale the core should judge extend-vs-spawn directly rather than via a
    # fixed numeric cutoff (ORGANISM-SPEC.md section 10).
    def match_or_new(self, inferred_rule: str, threshold: float = 0.85) -> Optional[str]:
        """Decide extend-vs-spawn for a newly inferred rule against existing cards.

        Embeds `inferred_rule` and cosine-matches it against every registered
        card's embedding. Above `threshold`, returns that card's name (propose
        extending it -- retrain on old+new data, user confirms per
        ORGANISM-SPEC.md section 6); otherwise returns None (spawn new).
        """
        matches = self.retrieve(inferred_rule, top_k=1)
        if not matches:
            return None
        card, similarity = matches[0]
        return card.name if similarity >= threshold else None
