"""Offline tests for Task 3 caption data and the Transformer decoder."""
import hashlib
import json

import pytest
import torch

from src.data.captioning import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SPECIAL_TOKENS,
    UNK_ID,
    CaptionVocabulary,
    SplitCaptions,
    build_caption_vocabulary,
    clean_caption,
    load_caption_vocabulary,
    load_split_captions,
    tokenize_caption,
)
from src.data.source import ImageRecord, SourceSpec, parse_captions
from src.models.contracts import DummyCaptionDecoder


class FakeSource:
    """Metadata-only stand-in for ``CubSource`` with no downloads."""

    def __init__(self, source_split, descriptions):
        self.spec = SourceSpec(f"fake/CUB_{source_split}", source_split, "rev")
        self.descriptions = descriptions

    def iter_records(self):
        for source_row, description in enumerate(self.descriptions):
            image_id = self.spec.image_id(source_row)
            image = ImageRecord(
                image_id=image_id,
                source_repo=self.spec.repo_id,
                source_revision=self.spec.revision,
                source_split=self.spec.source_split,
                source_row=source_row,
                source_id=source_row,
                file_name=f"bird_{source_row}.jpg",
                class_id=0,
                class_name="Bird",
            )
            yield image, parse_captions(description, image_id=image_id)


def manifest_rows(source, partitions):
    return [
        {
            "image_id": source.spec.image_id(row),
            "partition": partition,
            "source_row": row,
            "source_split": source.spec.source_split,
        }
        for row, partition in enumerate(partitions)
    ]


def train_captions(*captions_per_image):
    return SplitCaptions("train", {row: tuple(caps) for row, caps in enumerate(captions_per_image)})


# --- cleaning -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("This Bird has a RED crown.", "this bird has a red crown"),
        ("a black-and-white bird", "a black and white bird"),
        ("short–billed, long—tailed", "short billed long tailed"),
        ("the bird’s wings are grey", "the bird's wings are grey"),
        ("  has 2 wingbars;  and a (tiny) bill!! ", "has wingbars and a tiny bill"),
        ("--- 123 ...", ""),
    ],
)
def test_clean_caption_lowercases_splits_hyphens_and_drops_punctuation(raw, expected):
    assert clean_caption(raw) == expected
    assert tokenize_caption(raw) == tuple(expected.split())


def test_tokenize_caption_rejects_non_strings():
    with pytest.raises(TypeError):
        tokenize_caption(None)


# --- vocabulary ---------------------------------------------------------------


def test_special_ids_match_the_frozen_dummy_decoder():
    assert SPECIAL_TOKENS == ("<pad>", "<bos>", "<eos>", "<unk>")
    assert (PAD_ID, BOS_ID, EOS_ID, UNK_ID) == (0, 1, 2, 3)
    assert BOS_ID == DummyCaptionDecoder.BOS_TOKEN_ID
    assert EOS_ID == DummyCaptionDecoder.EOS_TOKEN_ID


def test_vocabulary_prunes_by_min_freq_and_orders_deterministically():
    split = train_captions(
        ["a red bird", "a blue bird"],
        ["a red-winged bird", "rare word"],
    )
    vocab = build_caption_vocabulary(split, min_freq=2)
    # a=3, bird=3, red=2 kept; blue/winged/rare/word seen once are pruned.
    assert vocab.tokens == SPECIAL_TOKENS + ("a", "bird", "red")
    assert vocab.min_freq == 2
    assert build_caption_vocabulary(split, min_freq=2) == vocab
    assert build_caption_vocabulary(split, min_freq=1).tokens[4:6] == ("a", "bird")


@pytest.mark.parametrize("partition", ["val", "test"])
def test_vocabulary_refuses_non_train_partitions(partition):
    with pytest.raises(ValueError, match="train partition only"):
        build_caption_vocabulary(SplitCaptions(partition, {0: ("a bird",)}))


def test_vocabulary_requires_split_captions_and_valid_min_freq():
    with pytest.raises(TypeError):
        build_caption_vocabulary({0: ("a bird",)})
    with pytest.raises(ValueError):
        build_caption_vocabulary(train_captions(["a bird"]), min_freq=0)


def test_vocabulary_validates_its_token_table():
    with pytest.raises(ValueError, match="start with"):
        CaptionVocabulary(tokens=("a", "b"), min_freq=1)
    with pytest.raises(ValueError, match="unique"):
        CaptionVocabulary(tokens=SPECIAL_TOKENS + ("a", "a"), min_freq=1)


def test_encode_decode_round_trip_with_unknown_words():
    vocab = CaptionVocabulary(tokens=SPECIAL_TOKENS + ("a", "red", "bird"), min_freq=1)
    ids = vocab.encode("A red-crested bird.")
    assert ids == [BOS_ID, 4, 5, UNK_ID, 6, EOS_ID]
    assert vocab.decode(ids) == "a red <unk> bird"


def test_encode_truncates_words_but_keeps_eos():
    vocab = CaptionVocabulary(tokens=SPECIAL_TOKENS + ("a",), min_freq=1)
    ids = vocab.encode(" ".join(["a"] * 50), max_len=6)
    assert ids == [BOS_ID, 4, 4, 4, 4, EOS_ID]
    with pytest.raises(ValueError):
        vocab.encode("a", max_len=2)


def test_decode_stops_at_eos_skips_padding_and_accepts_tensors():
    vocab = CaptionVocabulary(tokens=SPECIAL_TOKENS + ("a", "bird"), min_freq=1)
    ids = torch.tensor([BOS_ID, 4, PAD_ID, 5, EOS_ID, 4, 4])
    assert vocab.decode(ids) == "a bird"
    with pytest.raises(ValueError, match="outside"):
        vocab.decode([BOS_ID, 99])


def test_vocabulary_json_round_trip_and_checksum(tmp_path):
    vocab = build_caption_vocabulary(train_captions(["a red bird", "a red bird"]), min_freq=2)
    path = tmp_path / "run" / "vocab.json"
    digest = vocab.save(path)

    assert digest == hashlib.sha256(path.read_bytes()).hexdigest() == vocab.sha256
    assert load_caption_vocabulary(path, expected_sha256=digest) == vocab
    assert CaptionVocabulary.from_dict(vocab.to_dict()) == vocab

    with pytest.raises(ValueError, match="SHA-256"):
        load_caption_vocabulary(path, expected_sha256="0" * 64)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 99
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_caption_vocabulary(path)


# --- split caption loading ----------------------------------------------------


def test_load_split_captions_keys_by_source_row_and_drops_empty_lines():
    source = FakeSource("train", ["A red bird.\n\nA small-billed bird\n", "Blue wings\n", "Grey back\n"])
    rows = manifest_rows(source, ["train", "val", "train"])

    split = load_split_captions("unused", "train", source=source, manifest_rows=rows)

    assert split.partition == "train"
    assert dict(split.captions) == {0: ("a red bird", "a small billed bird"), 2: ("grey back",)}
    val = load_split_captions("unused", "val", source=source, manifest_rows=rows)
    assert dict(val.captions) == {1: ("blue wings",)}


def test_load_split_captions_reads_test_from_the_test_source():
    test_source = FakeSource("test", ["A test bird\n"])
    rows = manifest_rows(test_source, ["test"])
    assert dict(load_split_captions("unused", "test", source=test_source, manifest_rows=rows).captions) == {
        0: ("a test bird",)
    }
    train_source = FakeSource("train", ["A train bird\n"])
    with pytest.raises(ValueError, match="official test source"):
        load_split_captions("unused", "test", source=train_source, manifest_rows=rows)


def test_load_split_captions_rejects_identity_and_caption_problems():
    source = FakeSource("train", ["A bird\n", "...\n"])
    rows = manifest_rows(source, ["train", "train"])

    with pytest.raises(ValueError, match="no usable captions"):
        load_split_captions("unused", "train", source=source, manifest_rows=rows)

    mismatched = [dict(rows[0], image_id="hf:other@rev:train:0")]
    with pytest.raises(ValueError, match="identity"):
        load_split_captions("unused", "train", source=source, manifest_rows=mismatched)

    missing = [dict(rows[0], source_row=42)]
    with pytest.raises(ValueError, match="source_row"):
        load_split_captions("unused", "train", source=source, manifest_rows=missing)

    with pytest.raises(ValueError, match="no prepared rows"):
        load_split_captions("unused", "val", source=source, manifest_rows=rows)
    with pytest.raises(ValueError, match="partition"):
        load_split_captions("unused", "excluded", source=source, manifest_rows=rows)
