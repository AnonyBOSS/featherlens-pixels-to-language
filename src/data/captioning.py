"""Caption cleaning, train-only vocabulary, split captions, and cached-feature datasets for Task 3.

Captions are keyed by the manifest ``source_row`` so they join directly with the
integer ``image_ids`` stored in the FP16 spatial-feature caches.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

import torch
from torch.utils.data import Dataset

__all__ = [
    "BOS_ID",
    "DATASET_MODES",
    "EOS_ID",
    "MAX_CAPTION_LEN",
    "PAD_ID",
    "SPECIAL_TOKENS",
    "TOKENIZER_VERSION",
    "UNK_ID",
    "CaptionFeatureDataset",
    "CaptionVocabulary",
    "SplitCaptions",
    "build_caption_vocabulary",
    "clean_caption",
    "collate_captions",
    "load_caption_vocabulary",
    "load_spatial_cache",
    "load_split_captions",
    "tokenize_caption",
    "validate_spatial_cache",
]

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
PAD_ID, BOS_ID, EOS_ID, UNK_ID = range(len(SPECIAL_TOKENS))
MAX_CAPTION_LEN = 36
VOCAB_SCHEMA_VERSION = 1
# Bump whenever ``tokenize_caption`` output changes, so checkpoints trained on
# the old word splitting are rejected instead of silently mis-encoding captions.
TOKENIZER_VERSION = 1
DATASET_MODES = ("pairs", "images")

_PARTITIONS = ("train", "val", "test")
_CACHE_KEYS = {"features", "image_ids", "split", "size", "feature_dim"}
_OUTPUT_STRIDE = 32
# ASCII hyphen plus the Unicode hyphens and dashes (en dash, em dash, minus sign, ...).
_HYPHENS = re.compile(r"[-\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
# Curly and modifier apostrophes, normalized to a plain "'".
_APOSTROPHES = re.compile(r"[\u2018\u2019\u02bc`]")
# A token is either a number or a word:
# - number: digits, optionally a decimal part ("1.5") or an ordinal suffix
#   ("2nd") that is not the start of a longer word;
# - word: a run of letters (no digits or "_"), optionally joined by internal
#   apostrophes: "bird", "bird's".
# Everything else (punctuation, symbols, spaces) separates tokens.
_TOKEN = re.compile(
    r"(?P<number>\d+(?:[.,]\d+)?)(?:(?P<ordinal>st|nd|rd|th)(?![^\W\d_]))?"
    r"|(?P<word>[^\W\d_]+(?:'[^\W\d_]+)*)"
)
_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
}


def _number_words(digits: str, *, ordinal: bool) -> tuple[str, ...]:
    """Spell out a number token, or return ``()`` to drop it.

    Whole numbers 0-99 ("2" -> "two", "25" -> "twenty five"), 100 and 1000
    are spelled out, as are ordinals 1st-10th ("2nd" -> "second"). Decimals,
    larger numbers, and other ordinals are dropped.
    """
    if not digits.isdigit():
        return ()
    number = int(digits)
    if ordinal:
        return (_ORDINALS[number],) if number in _ORDINALS else ()
    if number < len(_ONES):
        return (_ONES[number],)
    if number < 100:
        tens, ones = divmod(number, 10)
        return (_TENS[tens],) if ones == 0 else (_TENS[tens], _ONES[ones])
    if number == 100:
        return ("one", "hundred")
    if number == 1000:
        return ("one", "thousand")
    return ()


def tokenize_caption(text: str) -> tuple[str, ...]:
    """Split a caption into lowercase words.

    Hyphenated compounds become separate words (``black-and-white`` gives
    ``black and white``), internal apostrophes are kept, numbers are spelled
    out (``2 wingbars`` gives ``two wingbars``), and punctuation is dropped.
    The output is already clean, so tokenizing it again returns it unchanged.
    """
    if not isinstance(text, str):
        raise TypeError("caption must be a string")
    normalized = unicodedata.normalize("NFC", text).casefold()
    normalized = _APOSTROPHES.sub("'", _HYPHENS.sub(" ", normalized))
    tokens: list[str] = []
    for match in _TOKEN.finditer(normalized):
        if match["word"]:
            tokens.append(match["word"])
        else:
            tokens.extend(_number_words(match["number"], ordinal=match["ordinal"] is not None))
    return tuple(tokens)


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

    def __len__(self) -> int:
        return len(self.tokens)

    @cached_property
    def token_to_id(self) -> dict[str, int]:
        """Word-to-ID lookup, built once on first use."""
        return {token: index for index, token in enumerate(self.tokens)}

    def token_id(self, token: str) -> int:
        """Return the ID of ``token``, or ``<unk>`` for unseen words."""
        return self.token_to_id.get(token, UNK_ID)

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
    return CaptionVocabulary.from_dict(json.loads(data.decode("utf-8")))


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


def validate_spatial_cache(
    cache: Mapping[str, Any], *, split: str, size: int | None = None
) -> Mapping[str, Any]:
    """Check a ``SpatialFeatureCache`` from ``export_spatial_features`` and return it.

    The cache must hold FP16 ``[N, (size/32)**2, feature_dim]`` features with
    one unique integer image ID per row, for the requested split and size.
    """
    if not isinstance(cache, Mapping) or set(cache) != _CACHE_KEYS:
        raise ValueError(f"spatial cache must have exactly the keys {sorted(_CACHE_KEYS)}")
    if cache["split"] != split:
        raise ValueError(f"spatial cache is for split {cache['split']!r}, expected {split!r}")
    cache_size = cache["size"]
    if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size <= 0 or cache_size % _OUTPUT_STRIDE:
        raise ValueError(f"spatial cache size must be a positive multiple of {_OUTPUT_STRIDE}")
    if size is not None and cache_size != size:
        raise ValueError(f"spatial cache size is {cache_size}, expected {size}")
    features = cache["features"]
    dim = cache["feature_dim"]
    tokens = (cache_size // _OUTPUT_STRIDE) ** 2
    if (
        not isinstance(features, torch.Tensor)
        or features.dtype != torch.float16
        or features.ndim != 3
        or tuple(features.shape[1:]) != (tokens, dim)
    ):
        raise ValueError(f"spatial cache features must be float16 [N, {tokens}, {dim}]")
    image_ids = cache["image_ids"]
    if (
        not isinstance(image_ids, list)
        or len(image_ids) != features.shape[0]
        or any(isinstance(i, bool) or not isinstance(i, int) for i in image_ids)
    ):
        raise ValueError("spatial cache image_ids must be one integer per feature row")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("spatial cache image_ids must be unique")
    return cache


def load_spatial_cache(
    path: str | Path,
    *,
    split: str,
    size: int | None = None,
    expected_sha256: str | None = None,
) -> Mapping[str, Any]:
    """Load ``outputs/cache/spatial_{split}_{size}.pt`` without unpickling code.

    With ``expected_sha256`` the file bytes are hashed first and the same bytes
    are then deserialized, so a corrupted or swapped cache fails before use.
    """
    data = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256.lower():
        raise ValueError(f"Spatial cache SHA-256 mismatch for {Path(path).name}")
    cache = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return validate_spatial_cache(cache, split=split, size=size)


class CaptionFeatureDataset(Dataset):
    """Cached spatial tokens joined with their captions.

    ``mode="pairs"`` yields one item per (image, caption) pair with encoded
    tokens, for training and validation loss. ``mode="images"`` yields one item
    per image with every cleaned reference caption, for decoding and scoring.
    """

    def __init__(
        self,
        cache: Mapping[str, Any],
        captions: SplitCaptions,
        vocabulary: CaptionVocabulary,
        *,
        mode: str = "pairs",
        max_len: int = MAX_CAPTION_LEN,
    ) -> None:
        if not isinstance(captions, SplitCaptions):
            raise TypeError("captions must be SplitCaptions")
        if not isinstance(vocabulary, CaptionVocabulary):
            raise TypeError("vocabulary must be a CaptionVocabulary")
        if mode not in DATASET_MODES:
            raise ValueError(f"mode must be one of {DATASET_MODES}")
        validate_spatial_cache(cache, split=captions.partition)

        image_ids = list(cache["image_ids"])
        missing = sorted(set(image_ids) - set(captions.captions))
        extra = sorted(set(captions.captions) - set(image_ids))
        if missing or extra:
            raise ValueError(
                f"cache and captions disagree for {captions.partition}: "
                f"{len(missing)} cached images without captions, {len(extra)} captioned images not cached"
            )

        self.partition = captions.partition
        self.features = cache["features"]
        self.image_ids = image_ids
        self.mode = mode
        self.references = [captions.captions[image_id] for image_id in image_ids]
        self.pairs: list[tuple[int, list[int]]] = []
        if mode == "pairs":
            for row, references in enumerate(self.references):
                for caption in references:
                    self.pairs.append((row, vocabulary.encode(caption, max_len)))

    def __len__(self) -> int:
        return len(self.pairs) if self.mode == "pairs" else len(self.image_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.mode == "pairs":
            row, ids = self.pairs[index]
            return {
                "features": self.features[row],
                "tokens": torch.tensor(ids, dtype=torch.int64),
                "image_id": self.image_ids[row],
            }
        return {
            "features": self.features[index],
            "image_id": self.image_ids[index],
            "references": self.references[index],
        }


def collate_captions(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack a batch into float32 features, padded tokens, and a padding mask.

    ``pad_mask`` is ``True`` on ``<pad>`` positions, matching the frozen
    ``BaseCaptionDecoder`` contract. Image-mode batches carry ``references``
    instead of tokens.
    """
    if not batch:
        raise ValueError("cannot collate an empty caption batch")
    keys = set(batch[0])
    if any(set(item) != keys for item in batch):
        raise ValueError("caption batch items must share the same fields")
    result: dict[str, Any] = {
        "features": torch.stack([item["features"] for item in batch]).float(),
        "image_ids": torch.tensor([item["image_id"] for item in batch], dtype=torch.int64),
    }
    if "tokens" in keys:
        tokens = torch.nn.utils.rnn.pad_sequence(
            [item["tokens"] for item in batch], batch_first=True, padding_value=PAD_ID
        )
        result["tokens"] = tokens
        result["pad_mask"] = tokens.eq(PAD_ID)
    if "references" in keys:
        result["references"] = [tuple(item["references"]) for item in batch]
    return result
