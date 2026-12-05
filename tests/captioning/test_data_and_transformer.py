"""Offline tests for Task 3 caption data and the Transformer decoder."""
import hashlib
import json

import pytest
import torch
from torch.utils.data import DataLoader

from src.data.captioning import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SPECIAL_TOKENS,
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
from src.data.source import ImageRecord, SourceSpec, parse_captions
from src.models.caption_transformer import CaptionTransformerConfig, CaptionTransformerDecoder
from src.models.contracts import BaseCaptionDecoder, DummyCaptionDecoder, make_dummy_spatial_cache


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

    assert len(dataset) == 6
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
