"""Offline tests for Task 3 caption data and the Transformer decoder."""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import random

from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader
import yaml

from src.data.captioning import (
    BOS_ID,
    EOS_ID,
    MAX_CAPTION_LEN,
    PAD_ID,
    SPECIAL_TOKENS,
    TOKENIZER_VERSION,
    UNK_ID,
    CaptionFeatureDataset,
    CaptionVocabulary,
    SplitCaptions,
    build_caption_vocabulary,
    clean_caption,
    collate_captions,
    load_caption_vocabulary,
    load_spatial_cache,
    load_split_captions,
    tokenize_caption,
    validate_spatial_cache,
)
from src import cli, cli_tasks
from src.cli_tasks import caption as caption_cli
from src.data.source import ImageRecord, SourceSpec, parse_captions
from src.data.transforms import classification_transform
from src.evaluation.caption_metrics import evaluate_captions, sentence_rouge_l
from src.models.caption_transformer import CaptionTransformerConfig, CaptionTransformerDecoder
from src.models.contracts import BaseCaptionDecoder, DummyCaptionDecoder, make_dummy_spatial_cache
from src.training import caption_trainer
from src.training.caption_trainer import (
    DECODERS,
    CaptionTrainingConfig,
    beam_search,
    build_caption_decoder,
    caption_loss,
    load_caption_checkpoint,
    read_caption_checkpoint,
    load_caption_run_config,
    save_caption_checkpoint,
    train_caption_decoder,
)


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
        ("short\u2013billed, long\u2014tailed", "short billed long tailed"),
        ("the bird\u2019s wings are grey", "the bird's wings are grey"),
        ("  has 2 wingbars;  and a (tiny) bill!! ", "has two wingbars and a tiny bill"),
        ("--- 123 ...", ""),
    ],
)
def test_clean_caption_lowercases_splits_hyphens_and_drops_punctuation(raw, expected):
    assert clean_caption(raw) == expected
    assert tokenize_caption(raw) == tuple(expected.split())


def test_tokenize_caption_rejects_non_strings():
    with pytest.raises(TypeError):
        tokenize_caption(None)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0 eyes", "zero eyes"),
        ("2 wingbars", "two wingbars"),
        ("has 3-4 spots", "has three four spots"),
        ("about 12 cm", "about twelve cm"),
        ("20 feathers", "twenty feathers"),
        ("25 cm long", "twenty five cm long"),
        ("about 40 percent", "about forty percent"),
        ("07 toes", "seven toes"),
        ("100 or 1000", "one hundred or one thousand"),
        ("the 2nd and 3rd primaries", "the second and third primaries"),
        ("3cm wide", "three cm wide"),
        ("2stripes", "two stripes"),
        ("1.5 inches", "inches"),
        ("12345 birds", "birds"),
        ("the 21st bird", "the bird"),
    ],
)
def test_numbers_are_spelled_out_or_dropped(raw, expected):
    assert clean_caption(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["A red-winged bird.", "has 2 wingbars", "the 2nd and 3rd", "the bird\u2019s 07 toes", "1.5 inches", "--- 123"],
)
def test_cleaning_is_idempotent(raw):
    # Stored references are cleaned once; scoring tokenizes them again and must get the same words.
    assert tokenize_caption(clean_caption(raw)) == tokenize_caption(raw)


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


# --- spatial caches -------------------------------------------------------------


VOCAB = CaptionVocabulary(tokens=SPECIAL_TOKENS + ("a", "red", "bird", "small"), min_freq=1)


def cache_captions(cache, partition="val"):
    """Two captions per cached image, with different lengths."""
    return SplitCaptions(
        partition,
        {image_id: ("a red bird", "a small red bird " + "bird " * image_id) for image_id in cache["image_ids"]},
    )


def test_validate_spatial_cache_accepts_the_frozen_dummy_layout():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    assert validate_spatial_cache(cache, split="val", size=224) is cache
    wide = make_dummy_spatial_cache(num_images=2, size=448, split="train")
    assert validate_spatial_cache(wide, split="train")["features"].shape == (2, 196, 768)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(split="train"), "split"),
        (lambda c: c.update(size=448), "size"),
        (lambda c: c.update(features=c["features"].float()), "float16"),
        (lambda c: c.update(features=c["features"][:, :10]), "float16"),
        (lambda c: c.update(image_ids=c["image_ids"][:-1]), "one integer"),
        (lambda c: c.update(image_ids=[1, 1, 2]), "unique"),
        (lambda c: c.update(image_ids=["1", "2", "3"]), "one integer"),
        (lambda c: c.pop("feature_dim"), "keys"),
    ],
)
def test_validate_spatial_cache_rejects_mismatches(change, message):
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    change(cache)
    with pytest.raises(ValueError, match=message):
        validate_spatial_cache(cache, split="val", size=224)


def test_load_spatial_cache_round_trips_a_saved_export(tmp_path):
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="test")
    path = tmp_path / "spatial_test_224.pt"
    torch.save(cache, path)
    loaded = load_spatial_cache(path, split="test", size=224)
    assert loaded["image_ids"] == [1, 2, 3]
    assert torch.equal(loaded["features"], cache["features"])
    with pytest.raises(ValueError, match="split"):
        load_spatial_cache(path, split="val")


def test_load_spatial_cache_verifies_the_published_checksum(tmp_path):
    cache = make_dummy_spatial_cache(num_images=2, size=224, split="val")
    path = tmp_path / "spatial_val_224.pt"
    torch.save(cache, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    assert load_spatial_cache(path, split="val", expected_sha256=digest)["image_ids"] == [1, 2]
    assert load_spatial_cache(path, split="val", expected_sha256=digest.upper())["image_ids"] == [1, 2]
    with pytest.raises(ValueError, match="SHA-256 mismatch for spatial_val_224.pt"):
        load_spatial_cache(path, split="val", expected_sha256="0" * 64)


# --- dataset and collate ----------------------------------------------------------


def test_pairs_dataset_yields_one_item_per_caption():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    dataset = CaptionFeatureDataset(cache, cache_captions(cache), VOCAB, mode="pairs")

    assert len(dataset) == 6 and dataset.partition == "val"
    item = dataset[1]
    assert item["image_id"] == 1
    assert torch.equal(item["features"], cache["features"][0])
    assert item["tokens"].dtype == torch.int64
    assert item["tokens"].tolist() == VOCAB.encode("a small red bird bird")
    assert dataset[2]["image_id"] == 2


def test_images_dataset_yields_one_item_per_image_with_all_references():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    captions = cache_captions(cache)
    dataset = CaptionFeatureDataset(cache, captions, VOCAB, mode="images")

    assert len(dataset) == 3
    assert dataset[2]["image_id"] == 3
    assert dataset[2]["references"] == captions.captions[3]
    assert "tokens" not in dataset[2]


def test_dataset_respects_max_len():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    dataset = CaptionFeatureDataset(cache, cache_captions(cache), VOCAB, max_len=5)
    assert max(len(dataset[i]["tokens"]) for i in range(len(dataset))) == 5


def test_references_for_scoring_are_never_unk_mapped_or_truncated():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    long_caption = " ".join(["a red bird with a plumed crest"] * 7)  # 49 words; with/plumed/crest not in VOCAB
    captions = SplitCaptions("val", {
        1: (clean_caption(long_caption),),
        2: (clean_caption("A Cerulean-Warbler!"),),
        3: (clean_caption("a red bird"),),
    })
    images = CaptionFeatureDataset(cache, captions, VOCAB, mode="images", max_len=36)
    pairs = CaptionFeatureDataset(cache, captions, VOCAB, mode="pairs", max_len=36)

    # Scoring side: exactly tokenize_caption's words, all 49 kept, unknown words kept as words.
    assert images[0]["references"] == (clean_caption(long_caption),)
    assert len(images[0]["references"][0].split()) == 49
    assert images[1]["references"] == ("a cerulean warbler",)
    assert all("<unk>" not in reference for item in images for reference in item["references"])
    # Training side: the same captions are <unk>-mapped and truncated to max_len.
    assert len(pairs[0]["tokens"]) == 36
    assert UNK_ID in pairs[0]["tokens"].tolist()
    assert pairs[1]["tokens"].tolist() == [BOS_ID, 4, UNK_ID, UNK_ID, EOS_ID]


def test_dataset_rejects_mismatched_caches_and_captions():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    with pytest.raises(ValueError, match="split"):
        CaptionFeatureDataset(cache, cache_captions(cache, partition="train"), VOCAB)
    with pytest.raises(ValueError, match="1 cached images without captions"):
        CaptionFeatureDataset(cache, SplitCaptions("val", {1: ("a bird",), 2: ("a bird",)}), VOCAB)
    extra = SplitCaptions("val", {i: ("a bird",) for i in (1, 2, 3, 4)})
    with pytest.raises(ValueError, match="1 captioned images not cached"):
        CaptionFeatureDataset(cache, extra, VOCAB)
    with pytest.raises(ValueError, match="mode"):
        CaptionFeatureDataset(cache, cache_captions(cache), VOCAB, mode="random")


def test_collate_pads_tokens_and_marks_padding():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    dataset = CaptionFeatureDataset(cache, cache_captions(cache), VOCAB)
    batch = collate_captions([dataset[0], dataset[5]])

    assert batch["features"].dtype == torch.float32
    assert batch["features"].shape == (2, 49, 768)
    assert batch["image_ids"].tolist() == [1, 3]
    short, long = dataset[0]["tokens"], dataset[5]["tokens"]
    assert batch["tokens"].shape == (2, len(long))
    assert batch["tokens"][0, : len(short)].tolist() == short.tolist()
    assert batch["tokens"][0, len(short) :].eq(PAD_ID).all()
    assert batch["pad_mask"].dtype == torch.bool
    assert batch["pad_mask"].tolist() == batch["tokens"].eq(PAD_ID).tolist()
    assert not batch["pad_mask"][1].any()


def test_collate_images_mode_and_bad_batches():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    images = CaptionFeatureDataset(cache, cache_captions(cache), VOCAB, mode="images")
    pairs = CaptionFeatureDataset(cache, cache_captions(cache), VOCAB, mode="pairs")

    batch = collate_captions([images[0], images[1]])
    assert set(batch) == {"features", "image_ids", "references"}
    assert batch["references"][1] == images[1]["references"]
    with pytest.raises(ValueError, match="empty"):
        collate_captions([])
    with pytest.raises(ValueError, match="same fields"):
        collate_captions([images[0], pairs[0]])


def test_loader_batches_feed_the_frozen_decoder_interface():
    cache = make_dummy_spatial_cache(num_images=3, size=224, split="val")
    dataset = CaptionFeatureDataset(cache, cache_captions(cache), VOCAB)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_captions)
    decoder = DummyCaptionDecoder(vocab_size=len(VOCAB))

    batch = next(iter(loader))
    logits = decoder(batch["features"], batch["tokens"], batch["pad_mask"])
    assert logits.shape == (*batch["tokens"].shape, len(VOCAB))


# --- Transformer decoder ----------------------------------------------------------


def small_decoder(**overrides):
    torch.manual_seed(0)
    options = dict(vocab_size=40, d_model=32, nhead=4, num_layers=2, dim_feedforward=64, dropout=0.0)
    options.update(overrides)
    return CaptionTransformerDecoder(CaptionTransformerConfig(**options)).eval()


def caption_tokens(batch=2, length=8, vocab_size=40, seed=1):
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(4, vocab_size, (batch, length), generator=generator)
    tokens[:, 0] = BOS_ID
    return tokens


def spatial_feats(batch=2, tokens=49, dtype=torch.float16, seed=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, tokens, 768, generator=generator).to(dtype)


def test_default_config_matches_the_milestone_plan():
    config = CaptionTransformerConfig(vocab_size=2000)
    assert (config.feature_dim, config.d_model, config.nhead, config.num_layers) == (768, 256, 8, 3)
    assert (config.dim_feedforward, config.dropout, config.max_len) == (1024, 0.25, 36)
    assert config.tie_embeddings is True
    assert CaptionTransformerConfig(**config.to_dict()) == config


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"d_model": 30, "nhead": 4}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"num_layers": 0}, ValueError),
        ({"max_len": 1}, ValueError),
        ({"vocab_size": True}, ValueError),
        ({"tie_embeddings": "yes"}, TypeError),
    ],
)
def test_config_rejects_invalid_hyperparameters(overrides, error):
    options = dict(vocab_size=40)
    options.update(overrides)
    with pytest.raises(error):
        CaptionTransformerConfig(**options)


def test_decoder_satisfies_the_frozen_interface_and_returns_float_logits():
    decoder = small_decoder()
    assert isinstance(decoder, BaseCaptionDecoder)
    tokens = caption_tokens()
    logits = decoder(spatial_feats(), tokens, tokens.eq(PAD_ID))
    assert logits.shape == (2, 8, 40)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_decoder_is_causal():
    decoder = small_decoder()
    feats, tokens = spatial_feats(), caption_tokens()
    changed = tokens.clone()
    changed[:, 5:] = 7
    assert torch.allclose(decoder(feats, tokens)[:, :5], decoder(feats, changed)[:, :5], atol=1e-5)
    assert not torch.allclose(decoder(feats, tokens)[:, 5:], decoder(feats, changed)[:, 5:])


def test_padding_does_not_change_real_positions():
    decoder = small_decoder()
    feats, tokens = spatial_feats(), caption_tokens()
    padded = tokens.clone()
    padded[0, 5:] = PAD_ID
    logits = decoder(feats, padded, padded.eq(PAD_ID))
    alone = decoder(feats[:1], tokens[:1, :5])
    assert torch.allclose(logits[0, :5], alone[0], atol=1e-5)


def test_layer_norm_runs_before_projection():
    decoder = small_decoder()
    feats, tokens = spatial_feats(dtype=torch.float32), caption_tokens()
    # LayerNorm(768) removes per-token scale, so raw un-normalized caches are safe.
    assert torch.allclose(decoder(feats, tokens), decoder(feats * 7.5, tokens), atol=1e-4)


def test_grid_positions_matter_and_both_cache_sizes_work():
    decoder = small_decoder()
    feats, tokens = spatial_feats(dtype=torch.float32), caption_tokens()
    shuffled = feats[:, torch.randperm(49, generator=torch.Generator().manual_seed(3))]
    assert not torch.allclose(decoder(feats, tokens), decoder(shuffled, tokens), atol=1e-4)
    assert decoder(spatial_feats(tokens=196), tokens).shape == (2, 8, 40)


def test_grid_token_r_times_side_plus_c_gets_row_r_and_col_c():
    decoder = small_decoder()
    feats = torch.randn(1, 49, 768)
    projected = decoder.feature_projection(decoder.feature_norm(feats))
    position = decoder.encode_memory(feats) - projected
    expected = decoder.row_embedding.weight[2] + decoder.col_embedding.weight[5]
    assert torch.allclose(position[0, 2 * 7 + 5], expected, atol=1e-6)


@pytest.mark.parametrize(
    ("feats", "tokens", "pad_mask", "message"),
    [
        (spatial_feats(tokens=48), caption_tokens(), None, "square grid"),
        (spatial_feats(tokens=225), caption_tokens(), None, "square grid"),
        (torch.randn(2, 49, 512), caption_tokens(), None, "768"),
        (spatial_feats(), caption_tokens(length=37), None, "max_len"),
        (spatial_feats(), caption_tokens().int(), None, "int64"),
        (spatial_feats(batch=3), caption_tokens(), None, "batch"),
        (spatial_feats(), caption_tokens(), torch.zeros(2, 8), "pad_mask"),
    ],
)
def test_decoder_rejects_bad_inputs(feats, tokens, pad_mask, message):
    with pytest.raises(ValueError, match=message):
        small_decoder()(feats, tokens, pad_mask)


def test_tied_embeddings_share_weights_and_padding_row_starts_at_zero():
    tied = small_decoder()
    assert tied.output_projection.weight is tied.token_embedding.weight
    assert tied.token_embedding.weight[PAD_ID].abs().sum() == 0
    untied = small_decoder(tie_embeddings=False)
    assert untied.output_projection.weight is not untied.token_embedding.weight
    assert sum(p.numel() for p in untied.parameters()) == sum(p.numel() for p in tied.parameters()) + 40 * 32


def test_every_parameter_receives_gradients():
    decoder = small_decoder(dropout=0.25).train()
    tokens = caption_tokens()
    logits = decoder(spatial_feats(), tokens, tokens.eq(PAD_ID))
    torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 40), tokens[:, 1:].reshape(-1)).backward()
    missing = [name for name, p in decoder.named_parameters() if p.grad is None]
    assert missing == []


def test_eval_mode_is_deterministic():
    decoder = small_decoder(dropout=0.25)
    feats, tokens = spatial_feats(), caption_tokens()
    assert torch.equal(decoder(feats, tokens), decoder(feats, tokens))


# --- shared greedy and beam search ----------------------------------------------


class MarkovDecoder(torch.nn.Module):
    """Fake decoder whose next-token probabilities depend only on the last token."""

    def __init__(self, transitions, vocab_size=8):
        super().__init__()
        table = torch.full((vocab_size, vocab_size), 1e-6)
        for previous, options in transitions.items():
            for token, probability in options.items():
                table[previous, token] = probability
        self.register_buffer("log_table", table.log())

    def forward(self, feats, tokens, pad_mask=None):
        return self.log_table[tokens]


def one_image(batch=1):
    return torch.zeros(batch, 49, 768)


def greedy_reference(decoder, feats, max_len):
    """Plain argmax loop with the same rules: no <pad>/<bos>, no empty caption, <eos> at max_len."""
    tokens = torch.tensor([[BOS_ID]])
    for step in range(max_len - 1):
        log_probs = decoder(feats, tokens)[:, -1]
        log_probs[:, [PAD_ID, BOS_ID]] = float("-inf")
        if step == 0:
            log_probs[:, EOS_ID] = float("-inf")
        next_token = EOS_ID if step == max_len - 2 else int(log_probs.argmax())
        tokens = torch.cat([tokens, torch.tensor([[next_token]])], dim=1)
        if next_token == EOS_ID:
            break
    return tokens


def test_beam_size_one_without_ngram_block_is_plain_argmax():
    # no_repeat_ngram=0 turns the block off, so k=1 must match a plain argmax loop.
    decoder = small_decoder()
    feats = spatial_feats(batch=1)
    expected = greedy_reference(decoder, feats, max_len=12)
    assert torch.equal(beam_search(decoder, feats, beam_size=1, max_len=12, no_repeat_ngram=0), expected)


def test_beam_search_finds_a_more_likely_caption_than_greedy():
    # Greedy takes 4 (0.55) then <eos> (0.40): 0.22. Beam keeps 5 (0.45) then <eos> (0.90): 0.405.
    decoder = MarkovDecoder({
        BOS_ID: {4: 0.55, 5: 0.45},
        4: {EOS_ID: 0.40, 5: 0.30, 4: 0.30},
        5: {EOS_ID: 0.90, 4: 0.05, 5: 0.05},
    })
    assert beam_search(decoder, one_image(), beam_size=1).tolist() == [[BOS_ID, 4, EOS_ID]]
    assert beam_search(decoder, one_image(), beam_size=2).tolist() == [[BOS_ID, 5, EOS_ID]]


def test_length_penalty_trades_probability_for_length():
    # Short: <bos> 5 <eos>, log p = -0.52 over 2 tokens. Long: <bos> 4 6 7 <eos>, log p = -0.95 over 4.
    decoder = MarkovDecoder({
        BOS_ID: {5: 0.60, 4: 0.3999},
        5: {EOS_ID: 0.99},
        4: {6: 0.99},
        6: {7: 0.99},
        7: {EOS_ID: 0.99},
    })
    assert beam_search(decoder, one_image(), beam_size=2, length_penalty=0.0).tolist() == [[BOS_ID, 5, EOS_ID]]
    assert beam_search(decoder, one_image(), beam_size=2, length_penalty=2.0).tolist() == [[BOS_ID, 4, 6, 7, EOS_ID]]


def test_finished_beams_do_not_hold_live_slots():
    # k=2. After step 1 the short caption <bos> 4 <eos> (0.40) has finished. The old
    # search kept it in the beam, so only 5 6 (0.306) stayed live and 5 7 (0.294) was
    # pruned. With a separate finished pool both stay live, and with
    # length_penalty=1 5 7 <eos> (log 0.291 / 3) beats 4 <eos> (log 0.40 / 2).
    decoder = MarkovDecoder({
        BOS_ID: {4: 0.40, 5: 0.60},
        4: {EOS_ID: 0.99},
        5: {6: 0.51, 7: 0.49},
        6: {6: 0.01},  # a dead end: every next token is unlikely
        7: {EOS_ID: 0.99},
    })
    assert beam_search(decoder, one_image(), beam_size=2, length_penalty=1.0).tolist() == [[BOS_ID, 5, 7, EOS_ID]]
    # Without a length penalty the short caption is still the most likely one.
    assert beam_search(decoder, one_image(), beam_size=2, length_penalty=0.0).tolist() == [[BOS_ID, 4, EOS_ID]]


def test_no_repeat_ngram_blocks_loops():
    # The model wants to loop 4 5 4 5 ... forever.
    decoder = MarkovDecoder({BOS_ID: {4: 0.9}, 4: {5: 0.9}, 5: {4: 0.9}})
    looping = beam_search(decoder, one_image(), beam_size=1, max_len=10, no_repeat_ngram=0)[0].tolist()
    assert looping == [BOS_ID, 4, 5, 4, 5, 4, 5, 4, 5, EOS_ID]

    for beam_size in (1, 3):  # the default k=1 also applies the 3-gram block
        guarded = beam_search(decoder, one_image(), beam_size=beam_size, max_len=10)[0].tolist()
        trigrams = [tuple(guarded[i:i + 3]) for i in range(len(guarded) - 2)]
        assert guarded != looping
        assert len(trigrams) == len(set(trigrams))


def test_captions_are_never_empty_and_always_close_at_max_len():
    wants_empty = MarkovDecoder({BOS_ID: {EOS_ID: 0.99, 4: 0.01}, 4: {EOS_ID: 0.99}})
    assert beam_search(wants_empty, one_image(), beam_size=3).tolist() == [[BOS_ID, 4, EOS_ID]]

    never_stops = MarkovDecoder({BOS_ID: {4: 0.99}, 4: {4: 0.99}})
    output = beam_search(never_stops, one_image(), beam_size=2, max_len=7, no_repeat_ngram=0)
    assert output.tolist() == [[BOS_ID, 4, 4, 4, 4, 4, EOS_ID]]


def test_batched_output_format_matches_decoding_each_image_alone():
    decoder = small_decoder()
    feats = spatial_feats(batch=3, dtype=torch.float32)
    batched = beam_search(decoder, feats, beam_size=3, max_len=10)

    assert batched.dtype == torch.int64 and batched.shape[0] == 3 and batched.shape[1] <= 10
    for row in range(3):
        alone = beam_search(decoder, feats[row:row + 1], beam_size=3, max_len=10)[0]
        tokens = batched[row].tolist()
        assert tokens[: len(alone)] == alone.tolist()
        assert tokens[0] == BOS_ID and tokens.count(EOS_ID) == 1
        assert all(token == PAD_ID for token in tokens[tokens.index(EOS_ID) + 1:])


def test_transformer_generate_uses_the_shared_beam_search():
    decoder = small_decoder()
    feats = spatial_feats(batch=2)
    expected = beam_search(decoder, feats, beam_size=3, max_len=decoder.config.max_len)
    assert torch.equal(decoder.generate(feats, beam_size=3), expected)
    assert torch.equal(decoder.generate(feats, beam_size=1, max_len=8), beam_search(decoder, feats, max_len=8))


def test_beam_search_drives_the_frozen_dummy_decoder():
    decoder = DummyCaptionDecoder(vocab_size=12).eval()
    output = beam_search(decoder, spatial_feats(batch=2, dtype=torch.float32), beam_size=2, max_len=6)
    assert output.shape[0] == 2 and output[:, 0].eq(BOS_ID).all()


class MaskRequiringDecoder(MarkovDecoder):
    """A decoder whose forward has no pad_mask default and records what it receives."""

    def __init__(self):
        super().__init__({BOS_ID: {4: 0.9}, 4: {EOS_ID: 0.9}})
        self.masks = []

    def forward(self, feats, tokens, pad_mask):
        self.masks.append(pad_mask)
        return super().forward(feats, tokens, pad_mask)


def test_beam_search_passes_an_explicit_pad_mask():
    decoder = MaskRequiringDecoder()
    assert beam_search(decoder, one_image(batch=2), beam_size=2).tolist() == [[BOS_ID, 4, EOS_ID]] * 2
    # Step s sees all 2 images x 2 beams with s + 1 tokens each.
    assert [tuple(mask.shape) for mask in decoder.masks] == [(4, step + 1) for step in range(len(decoder.masks))]
    assert all(mask.dtype == torch.bool and not mask.any() for mask in decoder.masks)


def test_beam_search_decodes_in_eval_mode_and_restores_the_mode():
    decoder = small_decoder(dropout=0.25)
    feats = spatial_feats(batch=2)
    expected = beam_search(decoder, feats, beam_size=3)
    assert decoder.training is False

    decoder.train()
    assert torch.equal(beam_search(decoder, feats, beam_size=3), expected)  # dropout was off
    assert decoder.training is True
    assert all(module.training for module in decoder.modules())


def test_beam_search_restores_the_mode_when_decoding_fails():
    class Broken(torch.nn.Module):
        def forward(self, feats, tokens, pad_mask=None):
            assert not self.training
            raise RuntimeError("decoder failed")

    decoder = Broken().train()
    with pytest.raises(RuntimeError, match="decoder failed"):
        beam_search(decoder, one_image())
    assert decoder.training is True


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"beam_size": 0}, "beam_size"),
        ({"beam_size": True}, "beam_size"),
        ({"max_len": 2}, "max_len"),
        ({"length_penalty": -1.0}, "length_penalty"),
        ({"no_repeat_ngram": -1}, "no_repeat_ngram"),
    ],
)
def test_beam_search_rejects_invalid_options(options, message):
    with pytest.raises(ValueError, match=message):
        beam_search(small_decoder(), spatial_feats(batch=1), **options)
    with pytest.raises(ValueError, match="feats"):
        beam_search(small_decoder(), torch.zeros(49, 768))


# --- loss, decoder factory, training config ------------------------------------------


@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
def test_caption_loss_shifts_targets_and_ignores_padding(label_smoothing):
    decoder = small_decoder()
    feats = spatial_feats(batch=2)
    short = torch.tensor([BOS_ID, 5, 6, EOS_ID])
    long = torch.tensor([BOS_ID, 7, 8, 9, 10, EOS_ID])
    tokens = torch.stack([torch.cat([short, torch.full((2,), PAD_ID)]), long])

    loss, count = caption_loss(decoder, {"features": feats, "tokens": tokens}, label_smoothing=label_smoothing)

    # Each caption scored alone, with no padding at all, gives the same total.
    expected = sum(
        torch.nn.functional.cross_entropy(
            decoder(feats[row:row + 1], caption[None, :-1])[0], caption[1:],
            label_smoothing=label_smoothing, reduction="sum",
        )
        for row, caption in enumerate((short, long))
    )
    assert count == 3 + 5  # words plus <eos>; <bos> and <pad> are never targets
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-4)


def test_caption_loss_works_with_the_frozen_dummy_decoder_and_rejects_short_tokens():
    decoder = DummyCaptionDecoder(vocab_size=len(VOCAB))
    feats = spatial_feats(batch=2, dtype=torch.float32)  # collate_captions hands decoders float32
    batch = {"features": feats, "tokens": torch.tensor([[BOS_ID, 4, EOS_ID], [BOS_ID, EOS_ID, PAD_ID]])}
    loss, count = caption_loss(decoder, batch)
    assert loss.ndim == 0 and torch.isfinite(loss) and count == 3
    with pytest.raises(ValueError, match="T >= 2"):
        caption_loss(decoder, {"features": feats[:1], "tokens": torch.tensor([[BOS_ID]])})


def test_decoder_factory_builds_registered_decoders_and_explains_missing_ones(monkeypatch):
    assert DECODERS == {
        "transformer": ("src.models.caption_transformer", "CaptionTransformerDecoder", "CaptionTransformerConfig"),
        "lstm": ("src.models.caption_rnn", "CaptionLSTMDecoder", "CaptionLSTMConfig"),
    }
    config = small_decoder().config
    decoder = build_caption_decoder("transformer", config.to_dict())
    assert isinstance(decoder, CaptionTransformerDecoder) and decoder.config == config

    with pytest.raises(ValueError, match="decoder must be one of"):
        build_caption_decoder("gru", {})
    with pytest.raises(TypeError, match="mapping"):
        build_caption_decoder("transformer", config)
    monkeypatch.setitem(DECODERS, "missing", ("src.models.no_such_decoder", "Decoder", "Config"))
    with pytest.raises(ValueError, match="does not exist yet"):
        build_caption_decoder("missing", {})


def test_training_config_defaults_round_trip():
    config = CaptionTrainingConfig()
    assert (config.epochs, config.batch_size, config.learning_rate, config.patience) == (30, 128, 3e-4, 5)
    assert CaptionTrainingConfig(**config.to_dict()) == config
    assert CaptionTrainingConfig(patience=None, grad_clip=None).patience is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": True}, "batch_size"),
        ({"learning_rate": "3e-4"}, "learning_rate"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"warmup_epochs": float("nan")}, "warmup_epochs"),
        ({"label_smoothing": 1.0}, "label_smoothing"),
        ({"grad_clip": 0.0}, "grad_clip"),
        ({"patience": 0}, "patience"),
        ({"amp": 1}, "amp"),
        ({"num_workers": -1}, "num_workers"),
        ({"seed": 2**32}, "seed"),
    ],
)
def test_training_config_rejects_invalid_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        CaptionTrainingConfig(**overrides)


# --- checkpoints ---------------------------------------------------------------------


HISTORY = [{"epoch": 1, "train_loss": 3.0, "val_loss": 2.5}, {"epoch": 2, "train_loss": 2.0, "val_loss": 2.25}]


def saved_checkpoint(tmp_path, **overrides):
    options = dict(
        decoder_name="transformer",
        decoder=small_decoder(vocab_size=len(VOCAB)),
        vocabulary=VOCAB,
        training_config=CaptionTrainingConfig(epochs=2),
        history=HISTORY,
    )
    options.update(overrides)
    path = tmp_path / "run" / "best.pt"
    return path, save_caption_checkpoint(path, **options), options["decoder"]


def test_checkpoint_round_trip_rebuilds_the_same_decoder(tmp_path):
    path, digest, decoder = saved_checkpoint(tmp_path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.with_name("best.pt.sha256").read_text(encoding="ascii") == digest + "\n"
    assert sorted(p.name for p in path.parent.iterdir()) == ["best.pt", "best.pt.sha256"]  # no temp files left

    loaded, vocabulary, payload = load_caption_checkpoint(path, expected_sha256=digest)
    assert type(loaded) is CaptionTransformerDecoder and not loaded.training
    assert loaded.config == decoder.config and vocabulary == VOCAB
    assert payload["epoch"] == 2 and payload["history"] == HISTORY and payload["training_state"] is None
    assert payload["decoder"] == {"name": "transformer", "config": decoder.config.to_dict()}
    assert payload["training_config"] == CaptionTrainingConfig(epochs=2).to_dict()
    assert loaded.output_projection.weight is loaded.token_embedding.weight  # tying survives reload
    feats, tokens = spatial_feats(batch=2), caption_tokens(vocab_size=len(VOCAB))
    torch.testing.assert_close(loaded(feats, tokens), decoder(feats, tokens))


def test_checkpoint_saved_before_run_settings_existed_still_loads(tmp_path):
    path, _, decoder = saved_checkpoint(tmp_path)
    strip_run_config(path)
    loaded, vocabulary, payload = load_caption_checkpoint(path)
    assert payload["run_config"] is None and loaded.config == decoder.config and vocabulary == VOCAB


def strip_run_config(path):
    """Rewrite a checkpoint as the first trainer version saved it, without ``run_config``."""
    payload = torch.load(path, weights_only=True)
    del payload["run_config"]
    torch.save(payload, path)
    path.with_name(path.name + ".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest(), encoding="ascii")


def resume_parts(decoder):
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))
    scaler = torch.amp.GradScaler("cpu", init_scale=128.0)
    return optimizer, scheduler, scaler


def test_checkpoint_resume_slot_restores_optimizer_scheduler_scaler_and_rng(tmp_path):
    decoder = small_decoder(vocab_size=len(VOCAB))
    optimizer, scheduler, scaler = resume_parts(decoder)
    batch = {"features": spatial_feats(batch=2), "tokens": caption_tokens(vocab_size=len(VOCAB))}
    for _ in range(3):
        optimizer.zero_grad()
        scaler.scale(caption_loss(decoder, batch)[0]).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
    loader_generator = torch.Generator().manual_seed(7)
    state = {
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "rng_state": {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": loader_generator.get_state(),
        },
        "epochs_without_improvement": 1,
    }

    path, _, _ = saved_checkpoint(tmp_path, decoder=decoder, training_state=state)
    restored = read_caption_checkpoint(path)["training_state"]  # torch.load(weights_only=True)

    resumed, _, _ = load_caption_checkpoint(path)
    new_optimizer, new_scheduler, new_scaler = resume_parts(resumed)
    new_optimizer.load_state_dict(restored["optimizer_state"])
    new_scheduler.load_state_dict(restored["scheduler_state"])
    new_scaler.load_state_dict(restored["scaler_state"])
    assert new_scheduler.get_last_lr() == scheduler.get_last_lr() and new_scheduler.last_epoch == 3
    assert new_scaler.state_dict() == scaler.state_dict()
    assert new_optimizer.state_dict()["state"][0]["step"] == optimizer.state_dict()["state"][0]["step"]
    torch.testing.assert_close(
        new_optimizer.state_dict()["state"][0]["exp_avg"], optimizer.state_dict()["state"][0]["exp_avg"]
    )

    rng = restored["rng_state"]
    assert rng["python"] == state["rng_state"]["python"]
    assert torch.equal(rng["torch_cpu"], state["rng_state"]["torch_cpu"])
    expected_draw = torch.randint(0, 1000, (5,), generator=loader_generator)
    replay = torch.Generator()
    replay.set_state(rng["loader"])
    assert torch.equal(torch.randint(0, 1000, (5,), generator=replay), expected_draw)
    assert restored["epochs_without_improvement"] == 1


def test_checkpoint_from_another_tokenizer_version_is_rejected(tmp_path, monkeypatch):
    path, _, _ = saved_checkpoint(tmp_path)
    assert read_caption_checkpoint(path)["tokenizer_version"] == TOKENIZER_VERSION

    # Simulate a later change to tokenize_caption: the old checkpoint must not load.
    monkeypatch.setattr(caption_trainer, "TOKENIZER_VERSION", TOKENIZER_VERSION + 1)
    with pytest.raises(ValueError, match="tokenizer_version"):
        load_caption_checkpoint(path)


def test_checkpoint_reading_fails_closed_on_tampering(tmp_path):
    path, digest, _ = saved_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="expected value"):
        read_caption_checkpoint(path, expected_sha256="0" * 64)

    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="sidecar"):
        read_caption_checkpoint(path)
    path.with_name("best.pt.sha256").unlink()
    with pytest.raises(ValueError, match="sidecar missing"):
        read_caption_checkpoint(path)
    with pytest.raises(FileNotFoundError):
        read_caption_checkpoint(tmp_path / "missing.pt")


def test_checkpoint_rejects_weights_that_do_not_fit_the_saved_config(tmp_path):
    path, _, _ = saved_checkpoint(tmp_path)
    payload = read_caption_checkpoint(path)
    payload["decoder"]["config"]["num_layers"] = 1
    torch.save(payload, path)
    path.with_name("best.pt.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest(), encoding="ascii")
    with pytest.raises(ValueError, match="do not fit"):
        load_caption_checkpoint(path)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"decoder_name": "gru"}, ValueError, "decoder must be one of"),
        ({"decoder": DummyCaptionDecoder(vocab_size=len(VOCAB))}, ValueError, "CaptionTransformerDecoder"),
        ({"decoder": small_decoder(vocab_size=40)}, ValueError, "vocab_size"),
        ({"vocabulary": VOCAB.to_dict()}, TypeError, "vocabulary"),
        ({"training_config": {}}, TypeError, "training_config"),
        ({"history": []}, ValueError, "history"),
        ({"history": [HISTORY[1]]}, ValueError, "history"),
        ({"training_state": [1]}, ValueError, "training state"),
    ],
)
def test_checkpoint_save_rejects_inconsistent_inputs(tmp_path, overrides, error, message):
    with pytest.raises(error, match=message):
        saved_checkpoint(tmp_path, **overrides)
    assert not (tmp_path / "run").exists()


# --- training loop -------------------------------------------------------------------


def tiny_data(train_images=6, val_images=3):
    torch.manual_seed(5)  # the frozen dummy cache draws features from the global RNG
    train_cache = make_dummy_spatial_cache(num_images=train_images, size=224, split="train")
    val_cache = make_dummy_spatial_cache(num_images=val_images, size=224, split="val")
    return (
        CaptionFeatureDataset(train_cache, cache_captions(train_cache, "train"), VOCAB),
        CaptionFeatureDataset(val_cache, cache_captions(val_cache, "val"), VOCAB),
    )


def train_tiny(run_dir, config=None, **overrides):
    train_data, val_data = tiny_data()
    options = dict(
        decoder_name="transformer",
        train_data=train_data,
        val_data=val_data,
        vocabulary=VOCAB,
        config=config or CaptionTrainingConfig(
            epochs=4, batch_size=4, learning_rate=3e-3, warmup_epochs=0.5, patience=None, num_workers=0
        ),
        run_dir=run_dir,
        tracking="json",
    )
    options.update(overrides)
    decoder = options.pop("decoder", None)
    if decoder is None:
        decoder = small_decoder(vocab_size=len(VOCAB), dropout=0.1)
    return train_caption_decoder(decoder, **options)


class StopAfter(Exception):
    pass


def stop_after(epoch):
    def callback(row):
        if row["epoch"] == epoch:
            raise StopAfter
    return callback


def losses(history):
    return [(row["epoch"], row["train_loss"], row["val_loss"], row["learning_rate"]) for row in history]


def test_training_lowers_the_loss_and_writes_the_run_files(tmp_path):
    seen = []
    summary = train_tiny(tmp_path, on_epoch=seen.append)

    history = summary["history"]
    assert [row["epoch"] for row in history] == [1, 2, 3, 4] and seen == history
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[-1]["learning_rate"] == pytest.approx(0.0, abs=1e-12)  # cosine decays to zero
    assert summary["stop_reason"] == "completed" and summary["epochs_completed"] == 4
    best = min(history, key=lambda row: row["val_loss"])
    assert (summary["best_epoch"], summary["best_val_loss"]) == (best["epoch"], best["val_loss"])
    tracking = summary.pop("tracking")
    assert json.loads((tmp_path / "history.json").read_text(encoding="utf-8")) == summary
    assert tracking["mode"] == "json" and tracking["status"] == "disabled" and tracking["run_id"] is None
    assert not (tmp_path / "mlruns").exists()

    assert summary["best_sha256"] == hashlib.sha256((tmp_path / "best.pt").read_bytes()).hexdigest()
    decoder, vocabulary, payload = load_caption_checkpoint(tmp_path / "best.pt", expected_sha256=summary["best_sha256"])
    assert vocabulary == VOCAB and payload["epoch"] == best["epoch"] and payload["training_state"] is None
    last = read_caption_checkpoint(tmp_path / "last.pt")
    assert last["epoch"] == 4 and last["training_state"]["stop_reason"] == "completed"
    assert last["training_state"]["scaler_state"] == {}  # AMP is CUDA-only


def test_warmup_then_cosine_learning_rate():
    factor = caption_trainer._warmup_cosine(total_steps=10, warmup_steps=2)
    assert [factor(step) for step in (0, 1, 2)] == [0.5, 1.0, 1.0]
    assert factor(6) == pytest.approx(0.5) and factor(10) == pytest.approx(0.0)
    assert caption_trainer._warmup_cosine(total_steps=4, warmup_steps=0)(0) == 1.0


def test_resumed_run_matches_an_uninterrupted_run(tmp_path):
    full = train_tiny(tmp_path / "full")

    with pytest.raises(StopAfter):
        train_tiny(tmp_path / "split", on_epoch=stop_after(2))
    assert read_caption_checkpoint(tmp_path / "split" / "last.pt")["epoch"] == 2
    torch.manual_seed(123)  # disturb the global RNG; resume must restore it
    resumed = train_tiny(tmp_path / "split", resume=True, decoder=small_decoder(vocab_size=len(VOCAB), dropout=0.1))

    assert losses(resumed["history"]) == losses(full["history"])
    assert resumed["best_epoch"] == full["best_epoch"]
    full_state = read_caption_checkpoint(tmp_path / "full" / "last.pt")["model_state"]
    resumed_state = read_caption_checkpoint(tmp_path / "split" / "last.pt")["model_state"]
    assert all(torch.equal(full_state[name], resumed_state[name]) for name in full_state)


def test_resume_refuses_a_different_run_and_fresh_runs_refuse_to_overwrite(tmp_path):
    with pytest.raises(StopAfter):
        train_tiny(tmp_path, on_epoch=stop_after(1))

    with pytest.raises(FileExistsError, match="resume=True"):
        train_tiny(tmp_path)
    changed = CaptionTrainingConfig(epochs=4, batch_size=4, learning_rate=1e-3, warmup_epochs=0.5,
                                    patience=None, num_workers=0)
    with pytest.raises(ValueError, match="training config differs"):
        train_tiny(tmp_path, config=changed, resume=True)
    with pytest.raises(ValueError, match="decoder name or config differs"):
        train_tiny(tmp_path, resume=True, decoder=small_decoder(vocab_size=len(VOCAB), num_layers=1))
    with pytest.raises(FileNotFoundError, match="cannot resume"):
        train_tiny(tmp_path / "empty", resume=True)


def test_early_stopping_keeps_the_best_epoch_and_a_finished_run_resumes_as_done(tmp_path, monkeypatch):
    val_losses = iter([2.0, 1.0, 1.5, 1.6, 1.7, 1.8])
    monkeypatch.setattr(caption_trainer, "_validation_loss", lambda *args: next(val_losses))
    config = CaptionTrainingConfig(epochs=6, batch_size=4, patience=2, num_workers=0)

    summary = train_tiny(tmp_path, config=config)
    assert summary["stop_reason"] == "early_stopping" and summary["epochs_completed"] == 4
    assert (summary["best_epoch"], summary["best_val_loss"]) == (2, 1.0)
    assert read_caption_checkpoint(tmp_path / "best.pt")["epoch"] == 2

    again = train_tiny(tmp_path, config=config, resume=True)  # nothing left to do
    assert again == summary


def test_training_stops_on_a_non_finite_loss(tmp_path, monkeypatch):
    monkeypatch.setattr(caption_trainer, "_validation_loss", lambda *args: float("nan"))
    with pytest.raises(FloatingPointError, match="non-finite"):
        train_tiny(tmp_path)


def test_amp_request_falls_back_to_fp32_on_cpu(tmp_path):
    config = CaptionTrainingConfig(epochs=1, batch_size=4, amp=True, num_workers=0)
    summary = train_tiny(tmp_path, config=config)
    assert summary["stop_reason"] == "completed" and math.isfinite(summary["history"][0]["train_loss"])


def test_trainer_rejects_wrong_data_and_decoders(tmp_path):
    train_data, val_data = tiny_data()
    images = CaptionFeatureDataset(
        make_dummy_spatial_cache(num_images=3, size=224, split="val"),
        cache_captions(make_dummy_spatial_cache(num_images=3, size=224, split="val")), VOCAB, mode="images",
    )
    with pytest.raises(ValueError, match="'val' partition"):
        train_tiny(tmp_path, train_data=val_data)
    with pytest.raises(ValueError, match="'train' partition"):
        train_tiny(tmp_path, val_data=train_data)
    with pytest.raises(ValueError, match="mode='pairs'"):
        train_tiny(tmp_path, val_data=images)
    with pytest.raises(ValueError, match="CaptionTransformerDecoder"):
        train_tiny(tmp_path, decoder=DummyCaptionDecoder(vocab_size=len(VOCAB)))
    with pytest.raises(ValueError, match="vocab_size"):
        train_tiny(tmp_path, decoder=small_decoder(vocab_size=40))
    with pytest.raises(TypeError, match="CaptionTrainingConfig"):
        train_tiny(tmp_path, config={"epochs": 1})
    with pytest.raises(ValueError, match="tracking must be one of"):
        train_tiny(tmp_path, tracking="wandb")
    assert not any(tmp_path.iterdir())  # nothing is written before the inputs are checked


# --- MLflow tracking -----------------------------------------------------------------


def mlflow_run(run_dir):
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=(run_dir / "mlruns").resolve().as_uri())
    tracking = json.loads((run_dir / "tracking.json").read_text(encoding="utf-8"))
    return client, client.get_run(tracking["run_id"]), tracking


def epochs_logged(client, run_id, key):
    return [(point.step, point.value) for point in sorted(client.get_metric_history(run_id, key), key=lambda p: p.step)]


def test_mlflow_logs_params_epoch_metrics_tags_and_history(tmp_path):
    summary = train_tiny(tmp_path, tracking="mlflow")

    client, run, tracking = mlflow_run(tmp_path)
    assert summary["tracking"] == tracking and tracking["status"] == "finished" and tracking["errors"] == []
    assert client.get_experiment(run.info.experiment_id).name == "featherlens-t3-caption"
    assert run.info.status == "FINISHED"
    params = run.data.params
    assert params["decoder"] == "transformer" and params["decoder.d_model"] == "32"
    assert params["training.learning_rate"] == "0.003" and params["training.patience"] == "None"
    assert params["vocabulary_sha256"] == VOCAB.sha256 and params["tokenizer_version"] == str(TOKENIZER_VERSION)
    assert (params["train_images"], params["train_captions"], params["val_images"]) == ("6", "12", "3")
    for key in ("train_loss", "val_loss", "learning_rate", "seconds"):
        assert epochs_logged(client, run.info.run_id, key) == [(row["epoch"], row[key]) for row in summary["history"]]
    tags = run.data.tags
    assert tags["best_epoch"] == str(summary["best_epoch"]) and tags["best_sha256"] == summary["best_sha256"]
    assert tags["stop_reason"] == "completed" and tags["device"] == "cpu" and tags["amp_active"] == "False"
    assert [artifact.path for artifact in client.list_artifacts(run.info.run_id)] == ["history.json"]


def test_mlflow_resume_continues_the_same_run_without_duplicate_points(tmp_path):
    with pytest.raises(StopAfter):
        train_tiny(tmp_path, tracking="mlflow", on_epoch=stop_after(2))
    client, run, tracking = mlflow_run(tmp_path)
    assert run.info.status == "FAILED" and tracking["status"] == "failed"
    assert [step for step, _ in epochs_logged(client, run.info.run_id, "val_loss")] == [1, 2]

    with pytest.raises(ValueError, match="tracked with 'mlflow', not 'json'"):
        train_tiny(tmp_path, tracking="json", resume=True)
    summary = train_tiny(tmp_path, tracking="mlflow", resume=True)

    client, resumed, _ = mlflow_run(tmp_path)
    assert resumed.info.run_id == run.info.run_id and resumed.info.status == "FINISHED"
    assert summary["tracking"]["run_id"] == run.info.run_id
    assert epochs_logged(client, run.info.run_id, "val_loss") == [
        (row["epoch"], row["val_loss"]) for row in summary["history"]
    ]  # epochs 1-4, each exactly once
    assert len(client.search_runs([run.info.experiment_id])) == 1


def test_a_tracking_failure_is_recorded_but_never_stops_training(tmp_path, monkeypatch):
    from mlflow.tracking import MlflowClient

    def broken(*args, **kwargs):
        raise ConnectionError("disk full")

    monkeypatch.setattr(MlflowClient, "log_metric", broken)
    with pytest.warns(UserWarning, match="MLflow tracking stopped .*disk full.*training continues"):
        summary = train_tiny(tmp_path, tracking="mlflow")

    assert summary["stop_reason"] == "completed" and summary["epochs_completed"] == 4
    assert summary["tracking"]["status"] == "error"
    assert summary["tracking"]["errors"] == ["ConnectionError: disk full"]
    _, run, _ = mlflow_run(tmp_path)
    assert run.info.status == "FAILED"
    assert read_caption_checkpoint(tmp_path / "last.pt")["epoch"] == 4


# --- config file ---------------------------------------------------------------------


TRANSFORMER_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "caption_transformer.yaml"
PUBLISHED_CACHE_SHA256 = {
    "train": "4b827a2c59c9926ffb103f6cd0d4b85e356ec26158a574fc7f730e5b1aa90592",
    "val": "c74b0483bda3c6c4f0e381cf5eb296718fec3b766be6df0a035ea0c536844c36",
    "test": "4627ef49ec3b163a2ee8ae5ad88700d8c96c08a9bb16ffc15033fc96989ec2c6",
}


def test_transformer_config_file_matches_the_plan_and_builds_the_decoder():
    config = load_caption_run_config(TRANSFORMER_CONFIG)

    # The file spells out the code defaults, which follow the milestone plan.
    assert config.decoder == "transformer" and config.training == CaptionTrainingConfig()
    decoder = build_caption_decoder(config.decoder, config.decoder_config(vocab_size=1976))
    assert isinstance(decoder, CaptionTransformerDecoder)
    assert decoder.config == CaptionTransformerConfig(vocab_size=1976)

    assert (config.prepared_dir, config.output_dir) == ("preparation", "outputs/cap_transf")
    assert (config.image_size, config.min_freq, config.max_len) == (224, 2, MAX_CAPTION_LEN)
    assert config.cache_sha256 == PUBLISHED_CACHE_SHA256
    assert config.cache_path("val") == Path("outputs/cache/spatial_val_224.pt")
    assert config.decoding_options() == {"beam_size": 3, "max_len": 36, "length_penalty": 0.7, "no_repeat_ngram": 3}


def write_config(tmp_path, change):
    raw = yaml.safe_load(TRANSFORMER_CONFIG.read_text(encoding="utf-8"))
    change(raw)
    path = tmp_path / "caption.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(task="colorization"), "task: caption"),
        (lambda c: c.pop("decoding"), "exactly the sections"),
        (lambda c: c.update(extra=1), "exactly the sections"),
        (lambda c: c["data"].update(min_frequency=2), r"unknown keys \['min_frequency'\]"),
        (lambda c: c["data"].pop("max_len"), r"missing keys \['max_len'\]"),
        (lambda c: c["data"].update(image_size=100), "image_size"),
        (lambda c: c["data"].update(min_freq=0), "min_freq"),
        (lambda c: c["data"].update(max_len=2), "max_len"),
        (lambda c: c["data"]["cache_sha256"].update(val="ABC"), "cache_sha256"),
        (lambda c: c["data"]["cache_sha256"].pop("test"), "cache_sha256"),
        (lambda c: c["data"].update(cache_dir=""), "cache_dir"),
        (lambda c: c["model"].update(decoder="gru"), "decoder must be one of"),
        (lambda c: c["model"].update(vocab_size=2000), "must not set vocab_size"),
        (lambda c: c["model"].update(nhead=7), "model: d_model must be divisible by nhead"),
        (lambda c: c["model"].update(n_head=8), r"'model' has missing keys \[\] and unknown keys \['n_head'\]"),
        (lambda c: c["model"].pop("dropout"), r"'model' has missing keys \['dropout'\]"),
        (lambda c: c["training"].update(epoch=30), r"'training' has missing keys \[\] and unknown keys \['epoch'\]"),
        (lambda c: c["training"].pop("weight_decay"), r"'training' has missing keys \['weight_decay'\]"),
        (lambda c: c["training"].pop("warmup_epochs"), r"'training' has missing keys \['warmup_epochs'\]"),
        (lambda c: c["training"].pop("grad_clip"), r"'training' has missing keys \['grad_clip'\]"),
        (lambda c: c["training"].update(patience=0), "training: patience"),
        (lambda c: c["decoding"].update(beam_size=0), "beam_size"),
        (lambda c: c["decoding"].update(length_penalty=-1), "length_penalty"),
        (lambda c: c.update(output_dir=None), "output_dir"),
    ],
)
def test_config_file_rejects_typos_and_bad_values(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_caption_run_config(write_config(tmp_path, change))


def test_config_file_writes_out_every_setting_and_null_is_an_explicit_choice(tmp_path):
    raw = yaml.safe_load(TRANSFORMER_CONFIG.read_text(encoding="utf-8"))
    assert set(raw["training"]) == set(CaptionTrainingConfig().to_dict())
    model_fields = set(CaptionTransformerConfig(vocab_size=10).to_dict()) - {"vocab_size", "max_len"}
    assert set(raw["model"]) == model_fields | {"decoder"}
    assert (raw["training"]["weight_decay"], raw["training"]["warmup_epochs"], raw["training"]["grad_clip"]) == (
        0.01, 1.0, 1.0
    )

    config = load_caption_run_config(write_config(tmp_path, lambda c: c["training"].update(grad_clip=None)))
    assert config.training.grad_clip is None  # written as null: clipping off on purpose


def test_config_file_rejects_exponent_numbers_that_yaml_reads_as_text(tmp_path):
    text = TRANSFORMER_CONFIG.read_text(encoding="utf-8")
    assert "learning_rate: 0.0003" in text
    path = tmp_path / "caption.yaml"
    path.write_text(text.replace("learning_rate: 0.0003", "learning_rate: 3e-4"), encoding="utf-8")
    with pytest.raises(ValueError, match="training: learning_rate must be a finite number"):
        load_caption_run_config(path)


# --- CLI handler ---------------------------------------------------------------------


@pytest.fixture
def caption_env(tmp_path, monkeypatch):
    """Tiny on-disk caches, a small-model YAML and a caption source that downloads nothing."""
    torch.manual_seed(5)
    caches = {
        partition: make_dummy_spatial_cache(num_images=count, size=224, split=partition)
        for partition, count in (("train", 6), ("val", 3), ("test", 2))
    }
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for partition, cache in caches.items():
        torch.save(cache, cache_dir / f"spatial_{partition}_224.pt")

    def change(raw):
        raw["data"].update(cache_dir=str(cache_dir), cache_sha256={"train": None, "val": None, "test": None})
        raw["model"].update(d_model=32, nhead=4, num_layers=2, dim_feedforward=64, dropout=0.1)
        raw["training"].update(epochs=2, batch_size=4, learning_rate=0.003, warmup_epochs=0.5, num_workers=0)
        raw["output_dir"] = str(tmp_path / "run")

    config = write_config(tmp_path, change)
    loaded = []

    def fake_captions(prepared_dir, partition):
        loaded.append((Path(prepared_dir), partition))
        raw = cache_captions(caches[partition], partition)  # cleaned like the real loader does
        return SplitCaptions(partition, {key: tuple(map(clean_caption, texts)) for key, texts in raw.captions.items()})

    monkeypatch.setattr(caption_cli, "load_split_captions", fake_captions)
    cli_tasks.register_task("caption", caption_cli.CaptionTask(), overwrite=True)
    return argparse.Namespace(config=config, run=tmp_path / "run", cache_dir=cache_dir, loaded=loaded, tmp=tmp_path)


def run_cli(capsys, *argv):
    code = cli.main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    return code, captured.out.strip().splitlines(), captured.err


def train_cli(env, capsys, *extra):
    return run_cli(capsys, "train", "--task", "caption", "--config", env.config,
                   "--tracking", "json", "--device", "cpu", *extra)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_caption_module_registers_its_task(monkeypatch):
    monkeypatch.setattr(cli_tasks, "_REGISTRY", {})
    module = importlib.reload(caption_cli)
    assert cli_tasks.list_tasks() == ["caption"]
    assert type(cli_tasks.get_task("caption")).__name__ == "CaptionTask" and module.CaptionTask.name == "caption"


def test_cli_trains_a_caption_model_from_the_yaml(caption_env, capsys):
    code, out, err = train_cli(caption_env, capsys)

    assert code == 0, err
    assert [line.split(":")[0] for line in out[:-1]] == ["epoch 1", "epoch 2"]
    summary = json.loads(out[-1])
    assert summary["stop_reason"] == "completed" and summary["epochs_completed"] == 2
    assert sorted(path.name for path in caption_env.run.glob("*.pt")) == ["best.pt", "last.pt"]
    assert caption_env.loaded == [(Path("preparation"), "train"), (Path("preparation"), "val")]

    decoder, vocabulary, payload = load_caption_checkpoint(caption_env.run / "best.pt")
    assert payload["decoder"]["config"]["d_model"] == 32 and decoder.config.vocab_size == len(vocabulary)
    assert load_caption_vocabulary(caption_env.run / "vocab.json", expected_sha256=payload["vocabulary_sha256"]) == vocabulary
    run_config = payload["run_config"]
    assert run_config["cache_dir"] == str(caption_env.cache_dir) and run_config["beam_size"] == 3
    assert run_config["training"] == payload["training_config"]


def test_caption_analysis_sweep_and_baselines_run_on_a_trained_checkpoint(caption_env, capsys, monkeypatch):
    from src.evaluation import caption_analysis

    monkeypatch.setattr(caption_analysis, "load_split_captions", caption_cli.load_split_captions)
    train_cli(caption_env, capsys)
    out_dir = caption_env.tmp / "analysis"
    assert caption_analysis.main(["sweep", "--checkpoint", str(caption_env.run / "best.pt"), "--partition", "val",
                                  "--beam-sizes", "1", "2", "--length-penalties", "0.0", "1.0",
                                  "--device", "cpu", "--output-dir", str(out_dir)]) == 0
    sweep = json.loads((out_dir / "sweep_val.json").read_text(encoding="utf-8"))
    assert [(row["beam_size"], row["length_penalty"]) for row in sweep["rows"]] == [(1, 0.0), (1, 1.0), (2, 0.0), (2, 1.0)]
    assert all("unique_caption_pct" in row for row in sweep["rows"])
    assert len(read_jsonl(out_dir / "sweep_val_beam2_lp1_predictions.jsonl")) == 3

    assert caption_analysis.main(["baselines", "--config", str(caption_env.config), "--partitions", "val", "test",
                                  "--allow-official-test", "--output-dir", str(out_dir)]) == 0
    baselines = json.loads((out_dir / "baselines_metrics.json").read_text(encoding="utf-8"))
    assert set(baselines["results"]) == {"val", "test"}
    assert set(baselines["results"]["test"]) == {"constant_most_frequent", "constant_best_on_val", "nearest_neighbour"}
    assert len(read_jsonl(out_dir / "nn_test_predictions.jsonl")) == 2


def test_cli_training_is_reproducible_and_resumes_instead_of_overwriting(caption_env, capsys):
    _, first, _ = train_cli(caption_env, capsys)
    _, again, _ = train_cli(caption_env, capsys, "--run-dir", caption_env.tmp / "again")
    assert losses(json.loads(first[-1])["history"]) == losses(json.loads(again[-1])["history"])

    code, _, err = train_cli(caption_env, capsys)
    assert code == 1 and "resume" in err
    code, out, _ = train_cli(caption_env, capsys, "--resume")
    assert code == 0 and json.loads(out[-1])["epochs_completed"] == 2  # already finished


def test_cli_evaluates_a_caption_checkpoint(caption_env, capsys):
    train_cli(caption_env, capsys)
    best = caption_env.run / "best.pt"
    output_dir = caption_env.tmp / "eval"

    code, out, err = run_cli(capsys, "evaluate", "--task", "caption", "--checkpoint", best,
                             "--partition", "val", "--beam-size", "2", "--output-dir", output_dir)
    assert code == 0, err
    summary = json.loads(out[-1])
    assert summary["split"] == "val" and summary["num_images"] == 3 and math.isfinite(summary["loss"])
    assert summary["decoding"] == {"beam_size": 2, "max_len": 36, "length_penalty": 0.7, "no_repeat_ngram": 3}
    assert summary["checkpoint_sha256"] == hashlib.sha256(best.read_bytes()).hexdigest()

    metrics = json.loads((output_dir / "captions_val_beam2_metrics.json").read_text(encoding="utf-8"))
    rows = read_jsonl(output_dir / "captions_val_beam2_predictions.jsonl")
    assert [row["source_row"] for row in rows] == [1, 2, 3]
    assert all(isinstance(row["hypothesis"], str) and row["hypothesis"] for row in rows)
    assert rows[0]["references"] == ["a red bird", "a small red bird bird"]
    assert (rows[0]["partition"], rows[0]["beam_size"], rows[0]["length_penalty"]) == ("val", 2, 0.7)
    assert rows[0]["rouge_l"] == sentence_rouge_l(rows[0]["hypothesis"], rows[0]["references"])["rouge_l"]
    expected = evaluate_captions([row["hypothesis"] for row in rows], [row["references"] for row in rows])
    assert {key: metrics[key] for key in expected} == expected and {"bleu_1", "bleu_4", "rouge_l"} <= set(expected)
    assert set(summary) - set(metrics) == {"metrics_path", "predictions_path"}
    assert all(summary[key] == value for key, value in metrics.items())

    code, out, _ = run_cli(capsys, "evaluate", "--task", "caption", "--checkpoint", best, "--partition", "val")
    assert code == 0 and json.loads(out[-1])["decoding"]["beam_size"] == 3  # from the YAML
    assert (caption_env.run / "captions_val_beam3_metrics.json").is_file()  # saved beside the checkpoint


def test_cli_length_penalty_overrides_the_saved_setting(caption_env, capsys):
    train_cli(caption_env, capsys)
    best = caption_env.run / "best.pt"
    output_dir = caption_env.tmp / "eval"

    code, out, err = run_cli(capsys, "evaluate", "--task", "caption", "--checkpoint", best, "--partition", "val",
                             "--beam-size", "2", "--length-penalty", "0.0", "--output-dir", output_dir)
    assert code == 0, err
    assert json.loads(out[-1])["decoding"]["length_penalty"] == 0.0
    rows = read_jsonl(output_dir / "captions_val_beam2_lp0_predictions.jsonl")
    assert {row["length_penalty"] for row in rows} == {0.0}
    assert not (output_dir / "captions_val_beam2_metrics.json").exists()  # the saved-setting file is not overwritten

    assert caption_cli._decoding_options({"beam_size": 3, "max_len": 36, "length_penalty": 0.7,
                                          "no_repeat_ngram": 3}, None)["length_penalty"] == 0.7
    with pytest.raises(ValueError, match="--length-penalty"):
        caption_cli._decoding_options({"beam_size": 3, "max_len": 36, "length_penalty": 0.7,
                                       "no_repeat_ngram": 3}, None, -0.5)


def test_cli_caption_evaluation_opens_test_only_with_explicit_opt_in(caption_env, capsys):
    train_cli(caption_env, capsys)
    best = caption_env.run / "best.pt"

    code, _, err = run_cli(capsys, "evaluate", "--task", "caption", "--checkpoint", best, "--partition", "test")
    assert code == 1 and "--allow-official-test" in err
    with pytest.raises(ValueError, match="--allow-official-test"):
        caption_cli.CaptionTask().evaluate(argparse.Namespace(split="test", allow_official_test=False))

    code, out, err = run_cli(capsys, "evaluate", "--task", "caption", "--checkpoint", best,
                             "--partition", "test", "--allow-official-test")
    assert code == 0, err
    assert json.loads(out[-1])["split"] == "test" and json.loads(out[-1])["num_images"] == 2


def test_cli_predict_captions_a_new_image_like_evaluation_does(caption_env, capsys, monkeypatch):
    train_cli(caption_env, capsys)
    best = caption_env.run / "best.pt"
    run_cli(capsys, "evaluate", "--task", "caption", "--checkpoint", best, "--partition", "val", "--beam-size", "2")
    evaluated = read_jsonl(caption_env.run / "captions_val_beam2_predictions.jsonl")

    image_path = caption_env.tmp / "bird.png"
    image = Image.new("RGB", (90, 50), (200, 30, 30))  # not square, so the fit padding matters
    image.save(image_path)
    encoder_path = caption_env.tmp / "tiny.pt"
    encoder_path.touch()
    monkeypatch.setattr(caption_cli, "ENCODER_CHECKPOINT", encoder_path)
    cached = torch.load(caption_env.cache_dir / "spatial_val_224.pt", weights_only=True)["features"]
    calls = []

    class FakeBackbone:
        """Stands in for tiny.pt: returns the first cached val image's features."""

        def __init__(self, checkpoint_path, *, device, expected_sha256):
            calls.append((checkpoint_path, expected_sha256))

        def forward_spatial_tokens(self, pixels):
            calls.append(pixels)
            return cached[:1].float()

    monkeypatch.setattr(caption_cli, "ConvNeXtBackbone", FakeBackbone)
    code, out, err = run_cli(capsys, "predict", "--task", "caption", "--checkpoint", best,
                             "--image", image_path, "--beam-size", "2", "--device", "cpu")

    assert code == 0, err
    result = json.loads(out[-1])
    assert result["caption"] == evaluated[0]["hypothesis"] and result["decoder"] == "transformer"
    assert result["decoding"] == {"beam_size": 2, "max_len": 36, "length_penalty": 0.7, "no_repeat_ngram": 3}
    assert calls[0] == (encoder_path, caption_cli.ENCODER_SHA256)
    expected = classification_transform(training=False, image_size=224, geometry="fit")(image)
    assert torch.equal(calls[1], expected.unsqueeze(0))  # the preprocessing the caches were exported with


def test_cli_predict_accepts_only_the_pinned_encoder(caption_env, capsys, monkeypatch):
    train_cli(caption_env, capsys)
    image_path = caption_env.tmp / "bird.png"
    Image.new("RGB", (64, 64)).save(image_path)
    encoder_path = caption_env.tmp / "encoder" / "tiny.pt"
    monkeypatch.setattr(caption_cli, "ENCODER_CHECKPOINT", encoder_path)
    command = ("predict", "--task", "caption", "--checkpoint", caption_env.run / "best.pt",
               "--image", image_path, "--device", "cpu")

    code, _, err = run_cli(capsys, *command)
    assert code == 1 and "put tiny.pt and tiny.pt.sha256 in" in err

    encoder_path.parent.mkdir()
    encoder_path.write_bytes(b"another encoder")  # intact, but not the one behind the caches
    digest = hashlib.sha256(b"another encoder").hexdigest()
    encoder_path.with_name("tiny.pt.sha256").write_text(digest, encoding="ascii")
    code, _, err = run_cli(capsys, *command)
    assert code == 1 and "SHA256 integrity mismatch" in err


def test_cli_caption_errors_are_reported_not_raised(caption_env, capsys, tmp_path):
    raw = yaml.safe_load(caption_env.config.read_text(encoding="utf-8"))
    raw["data"]["cache_sha256"]["train"] = "0" * 64
    bad_hash = tmp_path / "bad_hash.yaml"
    bad_hash.write_text(yaml.safe_dump(raw), encoding="utf-8")
    code, _, err = run_cli(capsys, "train", "--task", "caption", "--config", bad_hash, "--tracking", "json")
    assert code == 1 and "SHA-256" in err

    code, _, err = train_cli(caption_env, capsys, "--initial-checkpoint", "weights.pt")
    assert code == 1 and "--resume" in err
    code, _, err = run_cli(capsys, "predict", "--task", "caption", "--image", "bird.jpg")
    assert code == 1 and "--checkpoint" in err
    code, _, err = run_cli(capsys, "predict", "--task", "caption", "--checkpoint", "best.pt",
                           "--image", "bird.jpg", "--output", "caption.png")
    assert code == 1 and "--output" in err


def test_cli_evaluates_a_checkpoint_without_run_settings_using_the_decoder_yaml(caption_env, capsys, monkeypatch):
    train_cli(caption_env, capsys)
    best = caption_env.run / "best.pt"
    command = ("evaluate", "--task", "caption", "--checkpoint", best, "--partition", "val")
    _, out, _ = run_cli(capsys, *command)
    expected = json.loads(out[-1])

    strip_run_config(best)
    config_dir = caption_env.tmp / "configs"
    config_dir.mkdir()
    (config_dir / "caption_transformer.yaml").write_bytes(caption_env.config.read_bytes())
    monkeypatch.setattr(caption_cli, "CONFIG_DIR", config_dir)
    code, out, err = run_cli(capsys, *command)

    assert code == 0, err
    assert "no run settings" in err and "caption_transformer.yaml" in err
    result = json.loads(out[-1])
    assert result.pop("checkpoint_sha256") != expected.pop("checkpoint_sha256")
    assert result == expected


def test_decoder_yamls_share_the_settings_used_for_old_checkpoints():
    """The LSTM variants differ in model and training only, so either YAML fits a checkpoint of both."""
    configs = [load_caption_run_config(TRANSFORMER_CONFIG.parent / f"caption_{name}.yaml").to_dict()
               for name in ("transformer", "lstm", "lstm_tuned")]
    for config in configs:
        for key in ("decoder", "model", "training", "output_dir"):
            del config[key]
    assert configs[0] == configs[1] == configs[2]
