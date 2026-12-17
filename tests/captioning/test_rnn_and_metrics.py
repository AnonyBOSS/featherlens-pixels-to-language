"""Offline tests for Task 3 caption metrics (Stage 1; RNN model tests in Stage 2)."""
from __future__ import annotations

import math
import time

import pytest
import torch

from src.evaluation.caption_metrics import (
    bleu_scores,
    caption_diversity,
    evaluate_captions,
    rouge_l,
    sentence_rouge_l,
)


# --- BLEU -------------------------------------------------------------------------


def test_bleu_perfect_match_is_one():
    scores = bleu_scores(
        ["a small red bird sits on a branch"],
        [["a small red bird sits on a branch", "another bird caption"]],
    )
    assert set(scores) == {
        "bleu_1",
        "bleu_2",
        "bleu_3",
        "bleu_4",
        "brevity_penalty",
        "length_ratio",
    }
    for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "brevity_penalty", "length_ratio"):
        assert scores[key] == pytest.approx(1.0)


def test_bleu_matches_hand_calculated_partial_match():
    # hyp: "the red bird sits on the branch" (7 tokens)
    # ref: "the red bird sits on a branch"   (7 tokens)
    # c1=6/7 ("the" clipped from 2 to 1), c2=4/6, c3=3/5, c4=2/4, c=r=7 -> bp=1.0
    scores = bleu_scores(
        ["the red bird sits on the branch"],
        [["the red bird sits on a branch"]],
    )
    p1, p2, p3, p4 = 6 / 7, 4 / 6, 3 / 5, 2 / 4
    assert scores["length_ratio"] == pytest.approx(1.0)
    assert scores["brevity_penalty"] == pytest.approx(1.0)
    assert scores["bleu_1"] == pytest.approx(p1)
    assert scores["bleu_2"] == pytest.approx((p1 * p2) ** (1 / 2))
    assert scores["bleu_3"] == pytest.approx((p1 * p2 * p3) ** (1 / 3))
    assert scores["bleu_4"] == pytest.approx((p1 * p2 * p3 * p4) ** (1 / 4))


def test_bleu_clips_repeated_ngrams_and_applies_brevity_penalty():
    # hyp: "the the the the" (c=4), ref: "the cat is on the mat" (r=6, "the" appears twice)
    # c1=2, t1=4, c2=c3=c4=0; bp = exp(1 - 6/4) = exp(-0.5)
    scores = bleu_scores(
        ["the the the the"],
        [["the cat is on the mat"]],
        smooth_epsilon=0.1,
    )
    bp = math.exp(1.0 - 6 / 4)
    p1 = 2 / 4
    p2, p3, p4 = 0.1 / 3, 0.1 / 2, 0.1 / 1
    assert scores["length_ratio"] == pytest.approx(4 / 6)
    assert scores["brevity_penalty"] == pytest.approx(bp)
    assert scores["bleu_1"] == pytest.approx(bp * p1)
    assert scores["bleu_2"] == pytest.approx(bp * math.exp((math.log(p1) + math.log(p2)) / 2))
    assert scores["bleu_3"] == pytest.approx(bp * math.exp((math.log(p1) + math.log(p2) + math.log(p3)) / 3))
    assert scores["bleu_4"] == pytest.approx(bp * math.exp((math.log(p1) + math.log(p2) + math.log(p3) + math.log(p4)) / 4))


def test_bleu_brevity_penalty_is_one_when_longer_than_ref_and_tiebreaks_shorter():
    # hyp length 4; refs have lengths 3 and 5 -> equidistant (diff=1), tie-break picks r=3.
    scores = bleu_scores(
        ["a b c d"],
        [["a b c", "a b c d e"]],
    )
    assert scores["length_ratio"] == pytest.approx(4 / 3)
    assert scores["brevity_penalty"] == pytest.approx(1.0)


def test_bleu_multi_reference_clipping_across_ten_references():
    # Target 4-gram "a red bird sits" is split across references (never summed across refs):
    # ref0 has "a red" + "bird", ref1 has "red bird sits", ref2 has "a red bird sits",
    # refs 3..9 are distractors. Repeated "red" in hyp ("red red a bird sits") is clipped
    # to the single-reference max count of "red" (2 in ref3, not 10 across all refs).
    refs = [
        "a red feather and bird",
        "one red bird sits here",
        "a red bird sits quietly",
        "red and red wings only",
        "brown sparrow on wood",
        "yellow belly and black tail",
        "small beak with grey crown",
        "white throat and dark eye",
        "long tail with dark spots",
        "grey wings and pale breast",
    ]
    hyp = "red red a red bird sits"  # 6 tokens: red appears 3 times; max in any single ref is 2
    scores = bleu_scores([hyp], [refs])
    # c1: "red" clipped to 2 (from ref3), "a"(1), "bird"(1), "sits"(1) -> 5 / 6
    # bigrams in hyp: (red,red)[0], (red,a)[0], (a,red)[1 in ref0/ref2], (red,bird)[1], (bird,sits)[1] -> 3 / 5
    # trigrams in hyp: (red,red,a)[0], (red,a,red)[0], (a,red,bird)[1 in ref2], (red,bird,sits)[1] -> 2 / 4
    # 4-grams in hyp: (red,red,a,red)[0], (red,a,red,bird)[0], (a,red,bird,sits)[1 in ref2] -> 1 / 3
    # Closest ref length to hyp(6): 5 (refs of len 4 and 5 -> diff 2 vs 1 -> picks 5), bp=1.0
    p1, p2, p3, p4 = 5 / 6, 3 / 5, 2 / 4, 1 / 3
    assert scores["length_ratio"] == pytest.approx(6 / 5)
    assert scores["brevity_penalty"] == pytest.approx(1.0)
    assert scores["bleu_1"] == pytest.approx(p1)
    assert scores["bleu_4"] == pytest.approx((p1 * p2 * p3 * p4) ** 0.25)


def test_bleu_smoothing_and_zero_edge_cases():
    # 1) c_4 == 0 with c_1 > 0 -> smoothed BLEU-4 > 0 and scales with smooth_epsilon
    low = bleu_scores(["a b c d"], [["a e f g"]], smooth_epsilon=0.05)
    high = bleu_scores(["a b c d"], [["a e f g"]], smooth_epsilon=0.5)
    assert 0.0 < low["bleu_4"] < high["bleu_4"]

    # 2) Zero unigram overlap -> all BLEU scores are 0.0, length stats still valid
    disjoint = bleu_scores(["alpha beta"], [["gamma delta epsilon"]])
    assert (disjoint["bleu_1"], disjoint["bleu_2"], disjoint["bleu_3"], disjoint["bleu_4"]) == (0.0, 0.0, 0.0, 0.0)
    assert disjoint["length_ratio"] == pytest.approx(2 / 3)
    assert disjoint["brevity_penalty"] == pytest.approx(math.exp(1.0 - 3 / 2))

    # 3) Short hypothesis (< 4 tokens, so t_4 == 0) -> bleu_1..3 > 0, bleu_4 == 0.0
    short = bleu_scores(["a red bird"], [["a red bird"]])
    assert short["bleu_1"] == pytest.approx(1.0)
    assert short["bleu_2"] == pytest.approx(1.0)
    assert short["bleu_3"] == pytest.approx(1.0)
    assert short["bleu_4"] == 0.0

    # 4) Empty hypothesis (c == 0) -> all 0.0
    empty_hyp = bleu_scores(["--- 123 ..."], [["a red bird"]])
    assert all(value == 0.0 for value in empty_hyp.values())

    # 5) Empty references (r == 0) -> no ZeroDivisionError
    empty_ref_pos = bleu_scores(["a red bird"], [["---"]])
    assert empty_ref_pos["length_ratio"] == 0.0
    assert empty_ref_pos["brevity_penalty"] == 1.0
    assert (empty_ref_pos["bleu_1"], empty_ref_pos["bleu_4"]) == (0.0, 0.0)

    empty_both = bleu_scores([""], [[""]])
    assert all(value == 0.0 for value in empty_both.values())


# --- ROUGE-L ----------------------------------------------------------------------


def test_rouge_l_matches_hand_calculated_lcs_and_beta():
    # hyp: "a x b y c" (5 tokens), ref: "a b c z" (4 tokens) -> LCS "a b c" (len 3)
    # prec = 3/5 = 0.6, rec = 3/4 = 0.75
    s1 = sentence_rouge_l("a x b y c", ["a b c z"], beta=1.0)
    assert s1["rouge_l_precision"] == pytest.approx(0.6)
    assert s1["rouge_l_recall"] == pytest.approx(0.75)
    assert s1["rouge_l"] == pytest.approx(2 * 0.6 * 0.75 / (0.6 + 0.75))

    # Reversed order: LCS length is 1, not 3
    reversed_order = sentence_rouge_l("c b a", ["a b c"])
    assert reversed_order["rouge_l"] == pytest.approx(1 / 3)

    # Custom beta=2.0 weights recall higher: (1 + 4) * P * R / (4 * P + R) = 2.25 / 3.15 = 5/7
    s2 = sentence_rouge_l("a x b y c", ["a b c z"], beta=2.0)
    assert s2["rouge_l"] == pytest.approx(5 / 7)


def test_rouge_l_multi_reference_max_selection_and_corpus_average():
    # Image 1: ref1 gives LCS=3/3 (F1=1.0), ref0 gives F1=0.5 -> picks ref1 (1.0)
    # Image 2: empty hyp -> 0.0
    corpus = rouge_l(
        ["a b c", "---"],
        [["a x y", "a b c"], ["a b c"]],
    )
    assert corpus["rouge_l"] == pytest.approx(0.5)
    assert corpus["rouge_l_precision"] == pytest.approx(0.5)
    assert corpus["rouge_l_recall"] == pytest.approx(0.5)

    # Multi-ref tie-break on F1 prefers higher recall
    # hyp="a b" (2). ref0="a b c d" (4): LCS=2, P=1.0, R=0.5, F1=2/3.
    # ref1="a" (1): LCS=1, P=0.5, R=1.0, F1=2/3 -> tie on F1, max (f1, recall, precision) picks ref1 (R=1.0)
    tied = sentence_rouge_l("a b", ["a b c d", "a"], beta=1.0)
    assert tied["rouge_l"] == pytest.approx(2 / 3)
    assert tied["rouge_l_recall"] == pytest.approx(1.0)
    assert tied["rouge_l_precision"] == pytest.approx(0.5)


# --- Tokenizer parity & combined evaluate_captions --------------------------------


def test_metrics_share_caption_tokenizer_normalization():
    raw_hyp = "A Red-Winged bird with 2 wingbars!!"
    clean_ref = "a red winged bird with two wingbars"

    b = bleu_scores([raw_hyp], [[clean_ref]])
    r = rouge_l([raw_hyp], [[clean_ref]])
    for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "brevity_penalty", "length_ratio"):
        assert b[key] == pytest.approx(1.0)
    for key in ("rouge_l", "rouge_l_precision", "rouge_l_recall"):
        assert r[key] == pytest.approx(1.0)


def test_evaluate_captions_combines_metrics_and_length_stats():
    hyps = ["a red bird sits on a branch", "blue wings"]
    refs = [
        ["a red bird sits on a branch", "small bird"],
        ["blue wings and white tail"],
    ]
    report = evaluate_captions(hyps, refs)
    expected_keys = {
        "bleu_1",
        "bleu_2",
        "bleu_3",
        "bleu_4",
        "brevity_penalty",
        "length_ratio",
        "rouge_l",
        "rouge_l_precision",
        "rouge_l_recall",
        "num_samples",
        "avg_hyp_len",
        "unique_captions",
        "unique_caption_pct",
        "vocab_used",
    }
    assert set(report) == expected_keys
    assert report["num_samples"] == 2.0
    assert report["avg_hyp_len"] == pytest.approx((7 + 2) / 2)
    assert report["bleu_4"] == pytest.approx(bleu_scores(hyps, refs)["bleu_4"])
    assert report["rouge_l"] == pytest.approx(rouge_l(hyps, refs)["rouge_l"])
    assert (report["unique_captions"], report["unique_caption_pct"], report["vocab_used"]) == (2.0, 100.0, 8.0)


def test_caption_diversity_counts_distinct_captions_and_words():
    hyps = [
        "A bird with a white belly.",
        "a bird with a white belly",  # same caption after tokenization
        "a bird with a red crown",
        "a bird with a white belly",
    ]
    stats = caption_diversity(hyps)
    assert stats["unique_captions"] == 2.0
    assert stats["unique_caption_pct"] == pytest.approx(50.0)
    assert stats["vocab_used"] == 7.0  # a bird with white belly red crown
    assert stats == {key: evaluate_captions(hyps, [["a bird"]] * 4)[key] for key in stats}
    with pytest.raises(ValueError):
        caption_diversity([])
    with pytest.raises(TypeError):
        caption_diversity("a bird")


# --- Validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hyps", "refs", "kwargs", "error"),
    [
        ("a red bird", [["a red bird"]], {}, TypeError),
        (b"a red bird", [["a red bird"]], {}, TypeError),
        (["a red bird"], "a red bird", {}, TypeError),
        (["a red bird"], ["a red bird"], {}, TypeError),
        ([], [], {}, ValueError),
        (["a"], [["a"], ["b"]], {}, ValueError),
        (["a"], [[]], {}, ValueError),
        ([123], [["a"]], {}, TypeError),
        (["a"], [[123]], {}, TypeError),
        (["a"], [["a"]], {"smooth_epsilon": 0.0}, ValueError),
        (["a"], [["a"]], {"smooth_epsilon": -0.1}, ValueError),
        (["a"], [["a"]], {"smooth_epsilon": float("nan")}, ValueError),
        (["a"], [["a"]], {"smooth_epsilon": True}, TypeError),
        (["a"], [["a"]], {"beta": 0.0}, ValueError),
        (["a"], [["a"]], {"beta": float("inf")}, ValueError),
        (["a"], [["a"]], {"beta": False}, TypeError),
    ],
)
def test_caption_metrics_reject_invalid_inputs(hyps, refs, kwargs, error):
    if "beta" in kwargs:
        with pytest.raises(error):
            rouge_l(hyps, refs, **kwargs)
    elif "smooth_epsilon" in kwargs:
        with pytest.raises(error):
            bleu_scores(hyps, refs, **kwargs)
    else:
        with pytest.raises(error):
            evaluate_captions(hyps, refs)


@pytest.mark.parametrize(
    ("hyp", "refs", "kwargs", "error"),
    [
        (123, ["a"], {}, TypeError),
        ("a", "abc", {}, TypeError),
        ("a", [], {}, ValueError),
        ("a", [None], {}, TypeError),
        ("a", ["a"], {"beta": -1.0}, ValueError),
        ("a", ["a"], {"beta": True}, TypeError),
    ],
)
def test_sentence_rouge_l_rejects_invalid_inputs(hyp, refs, kwargs, error):
    with pytest.raises(error):
        sentence_rouge_l(hyp, refs, **kwargs)


# --- Performance sanity -----------------------------------------------------------


def test_evaluate_captions_200_images_by_10_refs_runs_under_one_second():
    hyps = [
        f"a small brown and white bird with a short beak number {i % 20}"
        for i in range(200)
    ]
    refs = [
        [
            f"a small bird with brown wings white belly and dark beak {j}"
            for j in range(10)
        ]
        for _ in range(200)
    ]
    started = time.perf_counter()
    report = evaluate_captions(hyps, refs)
    elapsed = time.perf_counter() - started

    assert report["num_samples"] == 200.0
    assert elapsed < 1.0


# --- Stage 2: CaptionLSTMDecoder, configs/caption_lstm.yaml, and trainer smoke test ---


def _small_rnn(**overrides) -> "CaptionLSTMDecoder":
    from src.models.caption_rnn import CaptionLSTMConfig, CaptionLSTMDecoder

    torch.manual_seed(0)
    options = dict(
        vocab_size=40,
        feature_dim=768,
        d_model=32,
        hidden_size=48,
        attention_dim=24,
        dropout=0.0,
        max_len=16,
        cell_type="lstm",
        tie_embeddings=True,
    )
    options.update(overrides)
    return CaptionLSTMDecoder(CaptionLSTMConfig(**options)).eval()


def _rnn_feats(batch: int = 2, tokens: int = 49, dtype=torch.float16, seed: int = 2):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, tokens, 768, generator=generator).to(dtype)


def _rnn_tokens(batch: int = 2, length: int = 8, vocab_size: int = 40, seed: int = 1):
    from src.data.captioning import BOS_ID

    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(4, vocab_size, (batch, length), generator=generator)
    tokens[:, 0] = BOS_ID
    return tokens


def test_lstm_config_defaults_round_trip_and_validation():
    from src.data.captioning import MAX_CAPTION_LEN
    from src.models.caption_rnn import CaptionLSTMConfig, CaptionLSTMDecoder

    config = CaptionLSTMConfig(vocab_size=2000)
    assert (config.feature_dim, config.d_model, config.hidden_size, config.attention_dim) == (768, 256, 512, 256)
    assert (config.dropout, config.max_len, config.cell_type, config.tie_embeddings) == (
        0.3,
        MAX_CAPTION_LEN,
        "lstm",
        True,
    )
    assert CaptionLSTMConfig(**config.to_dict()) == config
    assert CaptionLSTMConfig(vocab_size=40, cell_type="gru").cell_type == "gru"

    with pytest.raises(TypeError):
        CaptionLSTMDecoder({"vocab_size": 40})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"vocab_size": 3}, ValueError),
        ({"vocab_size": True}, ValueError),
        ({"feature_dim": 0}, ValueError),
        ({"d_model": True}, ValueError),
        ({"hidden_size": -1}, ValueError),
        ({"attention_dim": 0}, ValueError),
        ({"max_len": 1}, ValueError),
        ({"max_len": False}, ValueError),
        ({"dropout": -0.1}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"dropout": float("nan")}, ValueError),
        ({"dropout": True}, ValueError),
        ({"cell_type": "rnn"}, ValueError),
        ({"tie_embeddings": "yes"}, TypeError),
    ],
)
def test_lstm_config_rejects_invalid_hyperparameters(overrides, error):
    from src.models.caption_rnn import CaptionLSTMConfig

    options = dict(vocab_size=40)
    options.update(overrides)
    with pytest.raises(error):
        CaptionLSTMConfig(**options)


def test_lstm_yaml_config_loads_and_builds_decoder():
    from pathlib import Path
    from src.data.captioning import MAX_CAPTION_LEN
    from src.models.caption_rnn import CaptionLSTMConfig, CaptionLSTMDecoder
    from src.training.caption_trainer import (
        CaptionTrainingConfig,
        build_caption_decoder,
        load_caption_run_config,
    )

    config_path = Path(__file__).resolve().parents[2] / "configs" / "caption_lstm.yaml"
    run_cfg = load_caption_run_config(config_path)

    assert run_cfg.decoder == "lstm"
    assert run_cfg.output_dir == "outputs/cap_lstm"
    assert (run_cfg.prepared_dir, run_cfg.image_size, run_cfg.min_freq, run_cfg.max_len) == (
        "preparation",
        224,
        2,
        MAX_CAPTION_LEN,
    )
    assert run_cfg.decoding_options() == {
        "beam_size": 3,
        "max_len": MAX_CAPTION_LEN,
        "length_penalty": 0.7,
        "no_repeat_ngram": 3,
    }
    assert run_cfg.training == CaptionTrainingConfig(learning_rate=0.0005)

    decoder = build_caption_decoder(run_cfg.decoder, run_cfg.decoder_config(vocab_size=1976))
    assert isinstance(decoder, CaptionLSTMDecoder)
    assert decoder.config == CaptionLSTMConfig(vocab_size=1976)


def test_lstm_tuned_yaml_config_loads_and_builds_decoder():
    from pathlib import Path
    from src.data.captioning import MAX_CAPTION_LEN
    from src.models.caption_rnn import CaptionLSTMConfig, CaptionLSTMDecoder
    from src.training.caption_trainer import (
        CaptionTrainingConfig,
        build_caption_decoder,
        load_caption_run_config,
    )

    config_path = Path(__file__).resolve().parents[2] / "configs" / "caption_lstm_tuned.yaml"
    run_cfg = load_caption_run_config(config_path)

    assert run_cfg.decoder == "lstm"
    assert run_cfg.output_dir == "outputs/cap_lstm_tuned"
    assert run_cfg.max_len == MAX_CAPTION_LEN
    assert run_cfg.prepared_dir == "preparation"
    assert run_cfg.image_size == 224
    assert run_cfg.min_freq == 2
    assert run_cfg.decoding_options() == {
        "max_len": MAX_CAPTION_LEN,
        "beam_size": 3,
        "length_penalty": 0.7,
        "no_repeat_ngram": 3,
    }
    assert run_cfg.training == CaptionTrainingConfig(
        learning_rate=0.0002,
        weight_decay=0.05,
        label_smoothing=0.05,
        patience=6,
    )
    assert run_cfg.training.learning_rate == 0.0002
    assert run_cfg.training.weight_decay == 0.05
    assert run_cfg.training.label_smoothing == 0.05
    assert run_cfg.training.patience == 6

    decoder = build_caption_decoder(run_cfg.decoder, run_cfg.decoder_config(vocab_size=1976))
    assert isinstance(decoder, CaptionLSTMDecoder)
    assert decoder.config == CaptionLSTMConfig(
        vocab_size=1976,
        d_model=384,
        hidden_size=512,
        attention_dim=384,
        dropout=0.5,
        cell_type="lstm",
        tie_embeddings=True,
    )
    assert decoder.config.cell_type == "lstm"
    assert decoder.config.d_model == 384
    assert decoder.config.attention_dim == 384
    assert decoder.config.hidden_size == 512
    assert decoder.config.dropout == 0.5


@pytest.mark.parametrize("cell_type", ["lstm", "gru"])
def test_lstm_decoder_contract_forward_and_attention_normalization(cell_type):
    from src.data.captioning import PAD_ID
    from src.models.contracts import BaseCaptionDecoder

    decoder = _small_rnn(cell_type=cell_type)
    assert isinstance(decoder, BaseCaptionDecoder)

    feats = _rnn_feats(dtype=torch.float16)
    tokens = _rnn_tokens()
    pad_mask = tokens.eq(PAD_ID)

    logits, attn = decoder.forward_with_attention(feats, tokens, pad_mask)
    assert logits.shape == (2, 8, 40)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    assert attn.shape == (2, 8, 49)
    assert attn.dtype == torch.float32
    assert torch.isfinite(attn).all()
    assert (attn >= 0.0).all()
    torch.testing.assert_close(attn.sum(dim=-1), torch.ones(2, 8), atol=1e-5, rtol=1e-5)

    assert torch.equal(decoder(feats, tokens, pad_mask), logits)


def test_lstm_weight_tying_and_feature_layernorm():
    from src.data.captioning import PAD_ID

    tied = _small_rnn(tie_embeddings=True)
    assert tied.output_head.weight is tied.token_embedding.weight
    assert tied.token_embedding.weight[PAD_ID].abs().sum() == 0

    untied = _small_rnn(tie_embeddings=False)
    assert untied.output_head.weight is not untied.token_embedding.weight
    assert sum(p.numel() for p in untied.parameters()) == sum(p.numel() for p in tied.parameters()) + 40 * 32

    # LayerNorm(768) runs before feature_projection, absorbing uniform positive scale
    feats = _rnn_feats(dtype=torch.float32)
    tokens = _rnn_tokens()
    torch.testing.assert_close(tied(feats, tokens), tied(feats * 7.5, tokens), atol=1e-4, rtol=1e-4)


def test_lstm_decoder_is_causal_and_freezes_state_on_padding():
    from src.data.captioning import PAD_ID

    decoder = _small_rnn()
    feats = _rnn_feats()
    tokens = _rnn_tokens(length=8)
    changed = tokens.clone()
    changed[:, 5:] = 7

    logits_a, attn_a = decoder.forward_with_attention(feats, tokens)
    logits_b, attn_b = decoder.forward_with_attention(feats, changed)
    torch.testing.assert_close(logits_a[:, :5], logits_b[:, :5], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(attn_a[:, :5], attn_b[:, :5], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(logits_a[:, 5:], logits_b[:, 5:])

    # Verify pad_mask prevents state corruption on padded positions
    padded = tokens.clone()
    padded[0, 5:] = PAD_ID
    logits_padded = decoder(feats, padded, padded.eq(PAD_ID))
    alone = decoder(feats[:1], tokens[:1, :5])
    torch.testing.assert_close(logits_padded[0, :5], alone[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("feats", "tokens", "pad_mask", "error"),
    [
        ("bad", _rnn_tokens(), None, TypeError),
        (_rnn_feats(), "bad", None, TypeError),
        (torch.randn(2, 49, 512), _rnn_tokens(), None, ValueError),
        (torch.randn(2, 0, 768), _rnn_tokens(), None, ValueError),
        (_rnn_feats(batch=3), _rnn_tokens(batch=2), None, ValueError),
        (_rnn_feats(), _rnn_tokens().float(), None, ValueError),
        (_rnn_feats(), torch.tensor([[1, 40], [1, 4]], dtype=torch.int64), None, ValueError),
        (_rnn_feats(), torch.tensor([[1, -1], [1, 4]], dtype=torch.int64), None, ValueError),
        (_rnn_feats(), _rnn_tokens(), torch.zeros(2, 8), ValueError),
    ],
)
def test_lstm_decoder_rejects_bad_inputs(feats, tokens, pad_mask, error):
    decoder = _small_rnn()
    with pytest.raises(error):
        decoder(feats, tokens, pad_mask)


@pytest.mark.parametrize("cell_type", ["lstm", "gru"])
def test_lstm_decoder_receives_finite_nonzero_gradients(cell_type):
    decoder = _small_rnn(cell_type=cell_type, dropout=0.25).train()
    feats = _rnn_feats(dtype=torch.float32)
    tokens = _rnn_tokens()

    logits, attn = decoder.forward_with_attention(feats, tokens, tokens.eq(0))
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 40), tokens[:, 1:].reshape(-1)
    ) + 0.01 * attn.pow(2).sum()
    loss.backward()

    for name, param in decoder.named_parameters():
        assert param.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"
        assert float(param.grad.abs().sum()) > 0.0, f"zero gradient for {name}"


def test_lstm_generate_and_generate_with_attention():
    from src.data.captioning import BOS_ID, EOS_ID, PAD_ID
    from src.training.caption_trainer import beam_search

    decoder = _small_rnn(dropout=0.25).train()
    feats = _rnn_feats(batch=2, dtype=torch.float32)

    greedy = decoder.generate(feats, beam_size=1)
    expected_greedy = beam_search(decoder, feats, beam_size=1, max_len=decoder.config.max_len)
    assert torch.equal(greedy, expected_greedy)
    assert decoder.training is True

    beam = decoder.generate(feats, beam_size=3, no_repeat_ngram=3)
    expected_beam = beam_search(
        decoder, feats, beam_size=3, max_len=decoder.config.max_len, no_repeat_ngram=3
    )
    assert torch.equal(beam, expected_beam)
    assert (beam[:, 0] == BOS_ID).all()
    for row in beam.tolist():
        assert EOS_ID in row
        eos_pos = row.index(EOS_ID)
        assert eos_pos >= 2
        assert all(tok == PAD_ID for tok in row[eos_pos + 1 :])

    ids, attn = decoder.generate_with_attention(feats, beam_size=3, no_repeat_ngram=3)
    assert torch.equal(ids, beam)
    assert attn.shape == (2, ids.shape[1] - 1, 49)
    assert attn.dtype == torch.float32
    assert torch.isfinite(attn).all()
    assert (attn >= 0.0).all()
    torch.testing.assert_close(attn.sum(dim=-1), torch.ones(2, ids.shape[1] - 1), atol=1e-5, rtol=1e-5)
    assert decoder.training is True


def test_lstm_end_to_end_one_epoch_trainer_and_checkpoint_reload(tmp_path):
    from src.data.captioning import (
        SPECIAL_TOKENS,
        CaptionFeatureDataset,
        CaptionVocabulary,
        SplitCaptions,
    )
    from src.models.caption_rnn import CaptionLSTMDecoder
    from src.models.contracts import make_dummy_spatial_cache
    from src.training.caption_trainer import (
        CaptionTrainingConfig,
        load_caption_checkpoint,
        train_caption_decoder,
    )

    vocab = CaptionVocabulary(
        tokens=SPECIAL_TOKENS + ("a", "red", "bird", "small", "wing"), min_freq=1
    )
    torch.manual_seed(11)
    train_cache = make_dummy_spatial_cache(num_images=4, size=224, split="train")
    val_cache = make_dummy_spatial_cache(num_images=2, size=224, split="val")
    train_captions = SplitCaptions(
        "train",
        {img_id: ("a red bird", "a small red bird") for img_id in train_cache["image_ids"]},
    )
    val_captions = SplitCaptions(
        "val",
        {img_id: ("a red bird", "small wing") for img_id in val_cache["image_ids"]},
    )
    train_data = CaptionFeatureDataset(train_cache, train_captions, vocab, mode="pairs")
    val_data = CaptionFeatureDataset(val_cache, val_captions, vocab, mode="pairs")

    decoder = _small_rnn(vocab_size=len(vocab), dropout=0.1)
    train_cfg = CaptionTrainingConfig(
        epochs=1,
        batch_size=4,
        learning_rate=0.001,
        warmup_epochs=0.0,
        patience=None,
        amp=False,
        num_workers=0,
        seed=42,
    )

    summary = train_caption_decoder(
        decoder,
        decoder_name="lstm",
        train_data=train_data,
        val_data=val_data,
        vocabulary=vocab,
        config=train_cfg,
        run_dir=tmp_path,
        device="cpu",
        tracking="json",
    )
    assert summary["decoder"] == "lstm"
    assert summary["epochs_completed"] == 1
    assert summary["best_epoch"] == 1
    assert math.isfinite(summary["best_val_loss"])

    reloaded, reloaded_vocab, payload = load_caption_checkpoint(
        tmp_path / "best.pt", expected_sha256=summary["best_sha256"]
    )
    assert type(reloaded) is CaptionLSTMDecoder
    assert not reloaded.training
    assert reloaded.config == decoder.config
    assert reloaded_vocab == vocab
    assert payload["decoder"] == {"name": "lstm", "config": decoder.config.to_dict()}

    decoder.eval()
    feats = _rnn_feats(batch=2)
    tokens = _rnn_tokens(batch=2, vocab_size=len(vocab))
    torch.testing.assert_close(reloaded(feats, tokens), decoder(feats, tokens))


# --- Stage 4A: Zero-shot BLIP benchmark --------------------------------------------


def test_blip_benchmark_config_defaults_round_trip_and_validation():
    from src.evaluation.caption_benchmark import BlipBenchmarkConfig

    cfg = BlipBenchmarkConfig()
    assert cfg.model_id == "Salesforce/blip-image-captioning-base"
    assert (cfg.batch_size, cfg.max_new_tokens, cfg.num_beams, cfg.device, cfg.max_samples) == (
        16,
        36,
        3,
        "auto",
        None,
    )
    assert BlipBenchmarkConfig(**cfg.to_dict()) == cfg
    assert cfg.resolve_device().type in {"cpu", "cuda"}
    assert BlipBenchmarkConfig(device="cpu").resolve_device().type == "cpu"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model_id": ""}, "model_id"),
        ({"model_id": "   "}, "model_id"),
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"num_beams": -1}, "num_beams"),
        ({"device": ""}, "device"),
        ({"device": "not_a_device_xyz"}, "invalid device"),
        ({"max_samples": 0}, "max_samples"),
        ({"max_samples": False}, "max_samples"),
    ],
)
def test_blip_benchmark_config_rejects_invalid_values(overrides, message):
    from src.evaluation.caption_benchmark import BlipBenchmarkConfig

    with pytest.raises(ValueError, match=message):
        BlipBenchmarkConfig(**overrides)


def test_importing_caption_benchmark_does_not_import_transformers(monkeypatch):
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "transformers", None)
    module = importlib.import_module("src.evaluation.caption_benchmark")
    importlib.reload(module)
    assert hasattr(module, "run_blip_benchmark")


def test_blip_generator_raises_helpful_import_error_when_transformers_missing(monkeypatch):
    import sys
    from src.evaluation.caption_benchmark import BlipBenchmarkConfig, BlipCaptionGenerator

    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="requirements-benchmarks.txt"):
        BlipCaptionGenerator(BlipBenchmarkConfig(device="cpu"))


def _make_png_bytes(color=(120, 180, 220)) -> bytes:
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeBenchmarkSource:
    """Offline stand-in for CubSource supporting both iter_records() and dataset[row]."""

    def __init__(self, source_split: str, descriptions: list[str], png_bytes: bytes):
        from src.data.source import ImageRecord, SourceSpec, parse_captions

        self.spec = SourceSpec(f"fake/CUB_{source_split}", source_split, "rev")
        self.descriptions = descriptions
        self._records = []
        self.dataset = []
        for source_row, description in enumerate(descriptions):
            image_id = self.spec.image_id(source_row)
            record = ImageRecord(
                image_id=image_id,
                source_repo=self.spec.repo_id,
                source_revision=self.spec.revision,
                source_split=self.spec.source_split,
                source_row=source_row,
                source_id=source_row,
                file_name=f"{source_split}_{source_row}.png",
                class_id=0,
                class_name="Bird",
            )
            self._records.append((record, parse_captions(description, image_id=image_id)))
            self.dataset.append(
                {
                    "image": {"bytes": png_bytes},
                    "id": source_row,
                    "file_name": record.file_name,
                    "label": 0,
                    "description": description,
                }
            )

    def iter_records(self):
        return iter(self._records)


class _FakeBatchGenerator:
    def __init__(self, outputs: list[str]):
        self.outputs = outputs
        self.batch_sizes: list[int] = []
        self.offset = 0

    def generate_batch(self, images):
        self.batch_sizes.append(len(images))
        chunk = self.outputs[self.offset : self.offset + len(images)]
        self.offset += len(images)
        return chunk


def test_blip_official_test_guard_blocks_before_touching_data_or_generator():
    from src.evaluation.caption_benchmark import BlipBenchmarkConfig, run_blip_benchmark

    class _FailIfCalledGenerator:
        def generate_batch(self, images):
            raise AssertionError("generator must not be called")

    with pytest.raises(ValueError, match="--allow-official-test"):
        run_blip_benchmark(
            "missing_prepared_dir",
            partition="test",
            config=BlipBenchmarkConfig(device="cpu"),
            allow_official_test=False,
            generator=_FailIfCalledGenerator(),
        )


def test_blip_alignment_checks_and_partition_isolation():
    from src.evaluation.caption_benchmark import BlipBenchmarkConfig, run_blip_benchmark

    png = _make_png_bytes()
    train_source = _FakeBenchmarkSource(
        "train",
        ["a red bird\n" * 10, "a blue bird\n" * 10, "a green bird\n" * 10],
        png,
    )
    test_source = _FakeBenchmarkSource(
        "test",
        ["a yellow test bird\n" * 10, "a black test bird\n" * 10],
        png,
    )
    manifest = [
        {
            "image_id": train_source.spec.image_id(0),
            "partition": "train",
            "source_row": 0,
            "source_split": "train",
        },
        {
            "image_id": train_source.spec.image_id(1),
            "partition": "val",
            "source_row": 1,
            "source_split": "train",
        },
        {
            "image_id": test_source.spec.image_id(0),
            "partition": "test",
            "source_row": 0,
            "source_split": "test",
        },
    ]

    # Identity mismatch raises ValueError
    bad_id = [dict(manifest[1], image_id="hf:wrong@rev:train:1")]
    with pytest.raises(ValueError, match="identity"):
        run_blip_benchmark(
            "unused",
            partition="val",
            config=BlipBenchmarkConfig(device="cpu"),
            generator=_FakeBatchGenerator(["a blue bird"]),
            source=train_source,
            manifest_rows=bad_id,
        )

    # source_split mismatch raises ValueError
    bad_split = [dict(manifest[1], source_split="test")]
    with pytest.raises(ValueError, match="from the train source"):
        run_blip_benchmark(
            "unused",
            partition="val",
            config=BlipBenchmarkConfig(device="cpu"),
            generator=_FakeBatchGenerator(["a blue bird"]),
            source=train_source,
            manifest_rows=bad_split,
        )

    # Overlapping source_row=0 across train and test selects only requested partition
    val_gen = _FakeBatchGenerator(["a blue bird"])
    val_report = run_blip_benchmark(
        "unused",
        partition="val",
        config=BlipBenchmarkConfig(device="cpu"),
        generator=val_gen,
        source=train_source,
        manifest_rows=manifest,
    )
    assert val_report["num_samples"] == 1
    assert val_report["metrics"]["rouge_l"] == pytest.approx(1.0)

    test_gen = _FakeBatchGenerator(["a yellow test bird"])
    test_report = run_blip_benchmark(
        "unused",
        partition="test",
        config=BlipBenchmarkConfig(device="cpu"),
        allow_official_test=True,
        generator=test_gen,
        source=test_source,
        manifest_rows=manifest,
    )
    assert test_report["num_samples"] == 1
    assert test_report["metrics"]["bleu_4"] == pytest.approx(1.0)


def test_blip_benchmark_end_to_end_outputs_and_max_samples(tmp_path):
    import json
    from src.evaluation.caption_benchmark import BlipBenchmarkConfig, run_blip_benchmark
    from src.evaluation.caption_metrics import evaluate_captions

    png = _make_png_bytes()
    source = _FakeBenchmarkSource(
        "train",
        [
            "a small red bird sits on a branch\n" * 10,
            "a blue bird with white belly\n" * 10,
            "a yellow warbler on a twig\n" * 10,
        ],
        png,
    )
    manifest = [
        {
            "image_id": source.spec.image_id(row),
            "partition": "val",
            "source_row": row,
            "source_split": "train",
        }
        for row in range(3)
    ]

    # Cap at 2 samples with batch_size=1 to verify batching and max_samples
    hyps = ["A small red bird sits on a branch!", "a green frog"]
    gen = _FakeBatchGenerator(hyps)
    cfg = BlipBenchmarkConfig(batch_size=1, max_samples=2, device="cpu")
    out_dir = tmp_path / "blip_val"

    report = run_blip_benchmark(
        "unused",
        partition="val",
        output_dir=out_dir,
        config=cfg,
        generator=gen,
        source=source,
        manifest_rows=manifest,
    )
    assert gen.batch_sizes == [1, 1]
    assert report["num_samples"] == 2
    assert report["partition"] == "val"
    assert report["model_id"] == "Salesforce/blip-image-captioning-base"
    assert report["config"]["max_samples"] == 2

    expected_metrics = evaluate_captions(
        hyps,
        [
            ("a small red bird sits on a branch",) * 10,
            ("a blue bird with white belly",) * 10,
        ],
    )
    assert report["metrics"] == pytest.approx(expected_metrics)

    metrics_file = out_dir / "blip_val_metrics.json"
    preds_file = out_dir / "blip_val_predictions.jsonl"
    assert metrics_file.is_file() and preds_file.is_file()

    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved_metrics["num_samples"] == 2
    assert saved_metrics["metrics"]["bleu_4"] == pytest.approx(expected_metrics["bleu_4"])

    pred_lines = [
        json.loads(line)
        for line in preds_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(pred_lines) == 2
    expected_keys = {
        "source_row",
        "image_id",
        "partition",
        "hypothesis",
        "cleaned_hypothesis",
        "references",
        "rouge_l",
    }
    assert set(pred_lines[0]) == expected_keys
    assert pred_lines[0]["source_row"] == 0
    assert pred_lines[0]["cleaned_hypothesis"] == "a small red bird sits on a branch"
    assert len(pred_lines[0]["references"]) == 10
    assert pred_lines[0]["rouge_l"] == pytest.approx(1.0)
    assert pred_lines[1]["rouge_l"] == pytest.approx(2 / 9)


def test_blip_caption_generator_wrapper_handles_processor_and_model():
    from PIL import Image
    from src.evaluation.caption_benchmark import BlipBenchmarkConfig, BlipCaptionGenerator

    class _FakeProcessor:
        def __init__(self):
            self.seen_modes = []

        def __call__(self, images, return_tensors):
            assert return_tensors == "pt"
            self.seen_modes = [img.mode for img in images]
            return {"pixel_values": torch.zeros(len(images), 3, 16, 16)}

        def batch_decode(self, output_ids, skip_special_tokens):
            assert skip_special_tokens is True
            return [" a red bird " for _ in range(output_ids.shape[0])]

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_kwargs = None

        def generate(self, **kwargs):
            self.seen_kwargs = kwargs
            return torch.ones(kwargs["pixel_values"].shape[0], 4, dtype=torch.int64)

    proc = _FakeProcessor()
    model = _FakeModel()
    gen = BlipCaptionGenerator(
        BlipBenchmarkConfig(max_new_tokens=20, num_beams=5, device="cpu"),
        processor=proc,
        model=model,
    )
    rgba = Image.new("RGBA", (8, 8), (255, 0, 0, 128))
    try:
        out = gen.generate_batch([rgba])
    finally:
        rgba.close()
    assert out == ["a red bird"]
    assert proc.seen_modes == ["RGB"]
    assert model.seen_kwargs["max_new_tokens"] == 20
    assert model.seen_kwargs["num_beams"] == 5


# --- Stage 4B: Caption visualization & explainability plots ----------------------


def _assert_valid_png(path) -> None:
    from PIL import Image

    assert path.is_file()
    assert path.stat().st_size > 0
    with Image.open(path) as img:
        assert img.format == "PNG"
        assert img.mode in {"RGB", "RGBA"}
        assert img.size[0] > 0 and img.size[1] > 0


def test_plot_caption_training_curves_renders_png_and_validates(tmp_path):
    from src.visualization.caption_plots import plot_caption_training_curves

    histories = {
        "Transformer": [
            {"epoch": 1, "train_loss": 4.2, "val_loss": 3.8},
            {"epoch": 2, "train_loss": 3.3, "val_loss": 3.1},
            {"epoch": 3, "train_loss": 2.9, "val_loss": 3.2},
        ],
        "LSTM + Bahdanau": [
            {"epoch": 1, "train_loss": 4.5, "val_loss": 4.0},
            {"epoch": 2, "train_loss": 3.6, "val_loss": 3.4},
            {"epoch": 3, "train_loss": 3.1, "val_loss": 3.25},
        ],
    }
    out = plot_caption_training_curves(histories, tmp_path / "nested" / "curves.png")
    _assert_valid_png(out)

    with pytest.raises(ValueError):
        plot_caption_training_curves({}, tmp_path / "empty.png")
    with pytest.raises(ValueError):
        plot_caption_training_curves({"M": []}, tmp_path / "empty_list.png")
    with pytest.raises(ValueError, match="missing 'val_loss'"):
        plot_caption_training_curves(
            {"M": [{"epoch": 1, "train_loss": 1.0}]}, tmp_path / "missing.png"
        )
    with pytest.raises(ValueError, match="finite"):
        plot_caption_training_curves(
            {"M": [{"epoch": 1, "train_loss": float("nan"), "val_loss": 1.0}]},
            tmp_path / "nan.png",
        )


def test_plot_caption_metric_comparison_renders_png_and_validates(tmp_path):
    from src.visualization.caption_plots import plot_caption_metric_comparison

    results = {
        "Transformer": {"bleu_1": 0.72, "bleu_4": 0.31, "rouge_l": 0.54},
        "LSTM + Bahdanau": {"bleu_1": 0.69, "bleu_4": 0.28, "rouge_l": 0.51},
        "Zero-Shot BLIP": {"bleu_1": 0.45, "bleu_4": 0.12, "rouge_l": 0.38},
    }
    out = plot_caption_metric_comparison(results, tmp_path / "metrics.png")
    _assert_valid_png(out)

    with pytest.raises(ValueError):
        plot_caption_metric_comparison({}, tmp_path / "empty.png")
    with pytest.raises(ValueError):
        plot_caption_metric_comparison(results, tmp_path / "empty_metrics.png", metrics=[])
    with pytest.raises(ValueError, match="missing metric 'bleu_4'"):
        plot_caption_metric_comparison({"A": {"bleu_1": 0.5}}, tmp_path / "missing.png")
    with pytest.raises(ValueError, match="finite"):
        plot_caption_metric_comparison(
            {"A": {"bleu_1": float("nan"), "bleu_4": 0.1, "rouge_l": 0.2}},
            tmp_path / "nan.png",
        )


def test_plot_attention_grid_renders_7x7_and_handles_constant_weights(tmp_path):
    import numpy as np
    from PIL import Image
    from src.visualization.caption_plots import plot_attention_grid

    img = Image.new("RGB", (320, 200), (80, 140, 200))
    try:
        tokens = ["a", "red", "bird", "sits", "<eos>"]
        attn = np.full((5, 49), 1.0 / 49.0, dtype=np.float32)  # constant/uniform map
        attn[1, 24] = 0.4  # non-uniform step
        out = plot_attention_grid(
            img,
            tokens,
            attn,
            tmp_path / "attn_grid.png",
            title="Attention Overlay",
        )
        _assert_valid_png(out)

        # Reject non-square L=50
        with pytest.raises(ValueError, match="perfect square"):
            plot_attention_grid(
                img, tokens, np.ones((5, 50)), tmp_path / "bad_square.png"
            )
        # Reject len(tokens) != T
        with pytest.raises(ValueError, match="len\\(tokens\\)"):
            plot_attention_grid(
                img, tokens[:-1], attn, tmp_path / "bad_len.png"
            )
    finally:
        img.close()


def test_lstm_generate_with_attention_integrates_directly_with_plot_attention_grid(
    tmp_path,
):
    from PIL import Image
    from src.data.captioning import SPECIAL_TOKENS, CaptionVocabulary
    from src.visualization.caption_plots import plot_attention_grid

    vocab = CaptionVocabulary(
        tokens=SPECIAL_TOKENS + ("a", "red", "bird", "with", "wings"), min_freq=1
    )
    decoder = _small_rnn(vocab_size=len(vocab))
    feats = _rnn_feats(batch=1, tokens=49, dtype=torch.float32)
    ids, attn_weights = decoder.generate_with_attention(feats, beam_size=1)

    predicted_tokens = [vocab.tokens[int(tok)] for tok in ids[0, 1:].tolist()]
    assert len(predicted_tokens) == attn_weights.shape[1]

    img = Image.new("RGB", (240, 180), (40, 90, 160))
    try:
        out = plot_attention_grid(
            img,
            predicted_tokens,
            attn_weights[0],
            tmp_path / "lstm_explainability.png",
        )
        _assert_valid_png(out)
    finally:
        img.close()


def test_plot_qualitative_panel_renders_three_rows_and_validates(tmp_path):
    from PIL import Image
    from src.visualization.caption_plots import plot_qualitative_panel

    images = [
        Image.new("RGB", (300, 220), (180, 40, 40)),
        Image.new("RGB", (220, 300), (40, 120, 180)),
        Image.new("RGB", (250, 250), (200, 180, 50)),
    ]
    try:
        samples = [
            {
                "image": images[0],
                "label": "Best (ROUGE-L=0.72)",
                "references": [
                    "a bright red bird with black wings perched on a branch",
                    "this small bird has a red breast and dark tail",
                ],
                "predictions": {
                    "Transformer": "a bright red bird with black wings",
                    "LSTM+Attn": "a red bird perched on a branch",
                    "BLIP": "a small red bird sitting on a tree branch",
                },
            },
            {
                "image": images[1],
                "label": "Median (ROUGE-L=0.45)",
                "references": ["a blue bird with a white throat and short beak"],
                "predictions": {
                    "Transformer": "a blue bird with dark wings",
                    "LSTM+Attn": "a small blue bird on a branch",
                },
            },
            {
                "image": images[2],
                "label": "Color Hallucination (ROUGE-L=0.21)",
                "references": ["a yellow warbler with olive back and dark eyes"],
                "predictions": {
                    "Transformer": "a brown sparrow sitting on a twig",
                    "LSTM+Attn": "a white bird with black wings",
                },
            },
        ]
        out = plot_qualitative_panel(samples, tmp_path / "qualitative.png")
        _assert_valid_png(out)

        with pytest.raises(ValueError):
            plot_qualitative_panel([], tmp_path / "empty.png")
        with pytest.raises(TypeError):
            plot_qualitative_panel(
                [{"image": "not_pil", "label": "X", "references": ["r"], "predictions": {"M": "p"}}],
                tmp_path / "bad_img.png",
            )
        with pytest.raises(ValueError, match="references"):
            plot_qualitative_panel(
                [{"image": images[0], "label": "X", "references": [], "predictions": {"M": "p"}}],
                tmp_path / "empty_refs.png",
            )
    finally:
        for img in images:
            img.close()


def test_select_qualitative_indices_deterministic_and_disjoint():
    from src.visualization.caption_plots import select_qualitative_indices

    scores = [0.10, 0.95, 0.45, 0.50, 0.20, 0.85, 0.55, 0.30]
    selected = select_qualitative_indices(scores, num_best=2, num_median=2, num_worst=2)
    assert selected["best"] == [1, 5]
    assert selected["worst"] == [0, 4]
    assert len(selected["median"]) == 2
    all_chosen = selected["best"] + selected["median"] + selected["worst"]
    assert len(all_chosen) == len(set(all_chosen)) == 6
    assert set(selected["median"]).issubset({2, 3, 6, 7})

    # Small dataset edge case: len(scores) < num_best + num_median + num_worst
    small = select_qualitative_indices([0.2, 0.9, 0.5], num_best=2, num_median=2, num_worst=2)
    assert small["best"] == [1, 2]
    assert small["worst"] == [0]
    assert small["median"] == []

    with pytest.raises(ValueError):
        select_qualitative_indices([])
    with pytest.raises(ValueError, match="finite"):
        select_qualitative_indices([0.5, float("nan")])
