"""Caption cleaning, train-only vocabulary, and split caption loading for Task 3.

Captions are keyed by the manifest ``source_row`` so they join directly with the
integer ``image_ids`` stored in the FP16 spatial-feature caches.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

__all__ = [
    "BOS_ID",
    "EOS_ID",
    "MAX_CAPTION_LEN",
    "PAD_ID",
    "SPECIAL_TOKENS",
    "UNK_ID",
    "CaptionVocabulary",
    "SplitCaptions",
    "build_caption_vocabulary",
    "clean_caption",
    "load_caption_vocabulary",
    "load_split_captions",
    "tokenize_caption",
]

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
PAD_ID, BOS_ID, EOS_ID, UNK_ID = range(len(SPECIAL_TOKENS))
MAX_CAPTION_LEN = 36
VOCAB_SCHEMA_VERSION = 1

_PARTITIONS = ("train", "val", "test")
_HYPHENS = re.compile(r"[-‐‑‒–—―−]")
_APOSTROPHES = re.compile(r"[‘’ʼ`]")
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")


def tokenize_caption(text: str) -> tuple[str, ...]:
    """Split a caption into lowercase alphabetic words.

    Hyphenated compounds become separate words (``black-and-white`` gives
    ``black and white``), internal apostrophes are kept, and every other
    punctuation mark or digit is dropped.
    """
    if not isinstance(text, str):
        raise TypeError("caption must be a string")
    normalized = unicodedata.normalize("NFC", text).casefold()
    normalized = _APOSTROPHES.sub("'", _HYPHENS.sub(" ", normalized))
    return tuple(_WORD.findall(normalized))


def clean_caption(text: str) -> str:
    """Return the space-joined tokens of ``text``."""
    return " ".join(tokenize_caption(text))


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class SplitCaptions:
    """Cleaned captions for one prepared partition, keyed by ``source_row``."""

    partition: str
    captions: Mapping[int, tuple[str, ...]]

    def __post_init__(self) -> None:
        if self.partition not in _PARTITIONS:
            raise ValueError(f"partition must be one of {_PARTITIONS}")


@dataclass(frozen=True)
class CaptionVocabulary:
    """Token list whose index is the token ID; specials always occupy 0..3."""

    tokens: tuple[str, ...]
    min_freq: int

    def __post_init__(self) -> None:
        if not isinstance(self.tokens, tuple) or not all(isinstance(t, str) and t for t in self.tokens):
            raise ValueError("vocabulary tokens must be a tuple of non-empty strings")
        if self.tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError(f"vocabulary must start with {SPECIAL_TOKENS}")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("vocabulary tokens must be unique")
        _positive_int(self.min_freq, "min_freq")
        object.__setattr__(self, "_index", {token: index for index, token in enumerate(self.tokens)})

    def __len__(self) -> int:
        return len(self.tokens)

    def token_id(self, token: str) -> int:
        return self._index.get(token, UNK_ID)

    def encode(self, caption: str, max_len: int = MAX_CAPTION_LEN) -> list[int]:
        """Return ``<bos> words... <eos>`` IDs, truncating words to fit ``max_len``."""
        _positive_int(max_len, "max_len")
        if max_len < 3:
            raise ValueError("max_len must leave room for <bos>, one word, and <eos>")
        words = tokenize_caption(caption)[: max_len - 2]
        return [BOS_ID, *(self.token_id(word) for word in words), EOS_ID]

    def decode(self, ids: Sequence[int] | Any) -> str:
        """Return the words before the first ``<eos>``, skipping ``<pad>``/``<bos>``."""
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        words: list[str] = []
        for value in ids:
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(self.tokens):
                raise ValueError(f"token ID {value!r} is outside the vocabulary")
            if value == EOS_ID:
                break
            if value in (PAD_ID, BOS_ID):
                continue
            words.append(self.tokens[value])
        return " ".join(words)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": VOCAB_SCHEMA_VERSION, "min_freq": self.min_freq, "tokens": list(self.tokens)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CaptionVocabulary:
        if (
            not isinstance(payload, Mapping)
            or set(payload) != {"schema_version", "min_freq", "tokens"}
            or payload["schema_version"] != VOCAB_SCHEMA_VERSION
            or not isinstance(payload["tokens"], list)
        ):
            raise ValueError("Unsupported caption vocabulary schema")
        return cls(tokens=tuple(payload["tokens"]), min_freq=payload["min_freq"])

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> str:
        """Write ``vocab.json`` and return its SHA-256."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.to_json().encode("utf-8"))
        return self.sha256


def load_caption_vocabulary(path: str | Path, *, expected_sha256: str | None = None) -> CaptionVocabulary:
    """Read ``vocab.json``, optionally checking its SHA-256 first."""
    data = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Caption vocabulary SHA-256 mismatch")
    vocabulary = CaptionVocabulary.from_dict(json.loads(data.decode("utf-8")))
    if vocabulary.to_json().encode("utf-8") != data:
        raise ValueError("Caption vocabulary file is not in canonical form")
    return vocabulary


def build_caption_vocabulary(train_captions: SplitCaptions, *, min_freq: int = 2) -> CaptionVocabulary:
    """Fit the vocabulary on the train partition only.

    Words seen at least ``min_freq`` times are kept, ordered by descending
    count and then alphabetically, so rebuilding always yields the same IDs.
    """
    if not isinstance(train_captions, SplitCaptions):
        raise TypeError("train_captions must be SplitCaptions from load_split_captions")
    if train_captions.partition != "train":
        raise ValueError("Caption vocabulary must be built from the train partition only")
    _positive_int(min_freq, "min_freq")
    counts: Counter[str] = Counter()
    for captions in train_captions.captions.values():
        for caption in captions:
            counts.update(tokenize_caption(caption))
    kept = sorted((word for word, count in counts.items() if count >= min_freq), key=lambda word: (-counts[word], word))
    return CaptionVocabulary(tokens=SPECIAL_TOKENS + tuple(kept), min_freq=min_freq)


def load_split_captions(
    prepared_dir: str | Path,
    partition: str,
    *,
    source: Any | None = None,
    manifest_rows: Iterable[Mapping[str, Any]] | None = None,
) -> SplitCaptions:
    """Load cleaned captions for one prepared partition, keyed by ``source_row``.

    ``train`` and ``val`` read the official CUB train source and ``test`` reads
    the official test source. Each manifest row must match the source record's
    stable ``image_id``. Empty captions are dropped; an image left with none is
    an error.
    """
    if partition not in _PARTITIONS:
        raise ValueError(f"partition must be one of {_PARTITIONS}")
    source_split = "test" if partition == "test" else "train"
    if manifest_rows is None:
        from src.data.preparation import load_classification_manifest

        manifest_rows = load_classification_manifest(prepared_dir)
    rows = [row for row in manifest_rows if row.get("partition") == partition]
    if not rows:
        raise ValueError(f"no prepared rows in partition {partition}")
    if source is None:
        from src.data.source import load_cub_split

        source = load_cub_split(source_split)
    if source.spec.source_split != source_split:
        raise ValueError(f"partition {partition} needs the official {source_split} source")

    records = {image.source_row: (image, captions) for image, captions in source.iter_records()}
    by_row: dict[int, tuple[str, ...]] = {}
    for row in rows:
        source_row = row.get("source_row")
        if isinstance(source_row, bool) or not isinstance(source_row, int) or source_row not in records:
            raise ValueError(f"manifest source_row {source_row!r} is not in the {source_split} source")
        if row.get("source_split") != source_split:
            raise ValueError(f"manifest row {row.get('image_id')!r} is not from the {source_split} source")
        image, captions = records[source_row]
        if image.image_id != row.get("image_id"):
            raise ValueError(f"manifest identity disagrees with the source at row {source_row}")
        cleaned = tuple(text for text in (clean_caption(c.clean_caption) for c in captions) if text)
        if not cleaned:
            raise ValueError(f"image {image.image_id} has no usable captions")
        by_row[source_row] = cleaned
    return SplitCaptions(partition=partition, captions=by_row)
