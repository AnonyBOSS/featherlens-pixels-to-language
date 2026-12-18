"""Offline end-to-end checks for the GUI service with randomly initialized real architectures.

The weights are random, so the predictions are meaningless; these tests check
that every task loads its real checkpoint format and returns well-formed output.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.captioning import SPECIAL_TOKENS, CaptionVocabulary
from src.gui.service import FeatherLensService, GuiModelPaths, ModelUnavailable
from src.models.colorization import ConvNeXtColorizer
from src.models.pretrained import ModelConfig, create_pretrained_model
from src.models.scratch import ScratchConfig, create_scratch_model
from src.training.caption_trainer import CaptionTrainingConfig, build_caption_decoder, save_caption_checkpoint
from src.training.colorization_trainer import ColorizationTrainConfig

NAMES = [f"Bird {index}" for index in range(200)]
MANIFEST = "a" * 64
PREPROCESSING = {"image_size": 64, "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}
SETTINGS = {"cuda_precision": "float32", "cpu_precision": "float32", "microbatch_size": 1, "head_device": "model"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_component(path: Path, preprocessing=PREPROCESSING) -> str:
    torch.manual_seed(0)
    config = ModelConfig("convnext_tiny", fine_tuning="full")
    model = create_pretrained_model(config, load_weights=False, progress=False)
    torch.save({"schema_version": 1, "model_state": model.state_dict(), "model_config": asdict(config),
                "class_names": NAMES, "manifest_sha256": MANIFEST, "preprocessing": preprocessing,
                "provenance": {"source_sha256": "b" * 64}}, path)
    digest = _sha(path)
    path.with_name(path.name + ".sha256").write_text(digest + "\n")
    return digest


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("gui")
    classifier = root / "classifier"
    classifier.mkdir()
    digest = _write_component(classifier / "tiny.pt")
    bundle = {"schema_version": 1, "models": {"tiny": {"path": "tiny.pt", "sha256": digest, "settings": SETTINGS}},
              "class_names": NAMES, "manifest_sha256": MANIFEST, "preprocessing": {"tiny": PREPROCESSING},
              "aggregation": "equal_probability_mean"}
    bundle_path = classifier / "bundle.json"
    bundle_path.write_text(json.dumps(bundle))
    bundle_path.with_name("bundle.json.sha256").write_text(_sha(bundle_path))

    scratch_path = root / "scratch.pt"
    config = ScratchConfig()
    torch.save({"model_state_dict": create_scratch_model(config).state_dict(), "model_config": config},
               scratch_path)

    color_path = root / "color.pt"
    colorizer = ConvNeXtColorizer(load_weights=False, freeze_backbone=True)
    torch.save({"epoch": 1, "model_state_dict": colorizer.state_dict(),
                "config": asdict(ColorizationTrainConfig())}, color_path)

    vocabulary = CaptionVocabulary(SPECIAL_TOKENS + ("a", "small", "bird", "with", "red", "wings"), min_freq=1)
    decoder = build_caption_decoder("lstm", {"vocab_size": len(vocabulary), "d_model": 32, "hidden_size": 32,
                                             "attention_dim": 32, "max_len": 12})
    caption_path = root / "caption.pt"
    run_config = {"image_size": 64, "beam_size": 2, "max_len": 12, "length_penalty": 0.7, "no_repeat_ngram": 3}
    save_caption_checkpoint(caption_path, decoder_name="lstm", decoder=decoder, vocabulary=vocabulary,
                            training_config=CaptionTrainingConfig(), history=[{"epoch": 1}], run_config=run_config)

    rng = np.random.default_rng(0)
    color_image = root / "bird.png"
    Image.fromarray(rng.integers(0, 255, (48, 80, 3), dtype=np.uint8)).save(color_image)
    gray_image = root / "gray.png"
    Image.fromarray(rng.integers(0, 255, (60, 40), dtype=np.uint8)).convert("RGB").save(gray_image)

    paths = GuiModelPaths(bundle=bundle_path, scratch_checkpoint=scratch_path, color_checkpoint=color_path,
                          caption_checkpoint=caption_path, encoder_checkpoint=classifier / "tiny.pt",
                          encoder_sha256=digest, device="cpu")
    return {"paths": paths, "color": color_image, "gray": gray_image}


def test_status_and_choices(artifacts):
    service = FeatherLensService(artifacts["paths"])
    assert set(service.status().values()) == {"ready"}
    assert service.classifier_choices() == ["ensemble", "scratch"]


@pytest.mark.parametrize("model", ["ensemble", "scratch"])
def test_classify_and_gradcam(artifacts, model):
    service = FeatherLensService(artifacts["paths"])
    prediction = service.classify(artifacts["color"], model=model, top_k=5)
    assert len(prediction["top_k"]) == 5
    assert prediction["top_k"][0]["class_name"] == prediction["class_name"]
    assert abs(sum(row["probability"] for row in prediction["top_k"])) <= 1.0 + 1e-6

    overlay, info = service.gradcam(artifacts["color"], model=model)
    assert overlay.size == (80, 48)  # drawn on the native image, padding removed
    assert info["explained_class"] in NAMES


def test_colorize_scores_color_input_only(artifacts):
    service = FeatherLensService(artifacts["paths"])
    result = service.colorize(artifacts["color"])
    assert result["colorized"].size == result["original"].size == result["grayscale"].size
    assert result["colorized"].size[0] > result["colorized"].size[1]  # padding cropped, landscape kept
    assert result["metrics"]["psnr_db"] > 0

    gray = service.colorize(artifacts["gray"])
    assert gray["metrics"] is None


def test_caption(artifacts):
    service = FeatherLensService(artifacts["paths"])
    result = service.caption(artifacts["color"], beam_size=1)
    assert isinstance(result["caption"], str)
    assert result["decoder"] == "lstm"
    assert result["decoding"]["beam_size"] == 1


def test_missing_checkpoint_is_reported_per_task(artifacts, tmp_path):
    paths = GuiModelPaths(bundle=None, color_checkpoint=tmp_path / "absent.pt", caption_checkpoint=None,
                          encoder_checkpoint=None, prepared_dir=Path("preparation"))
    service = FeatherLensService(paths)
    assert service.status()["Colorization"].startswith("missing")
    with pytest.raises(ModelUnavailable):
        service.colorize(artifacts["color"])
    with pytest.raises(ModelUnavailable):
        service.caption(artifacts["color"])
    assert len(service.class_names()) == 200  # read from preparation/preparation.json


def test_app_builds_without_launching(artifacts):
    pytest.importorskip("gradio")
    from src.gui.app import build_app

    app = build_app(FeatherLensService(artifacts["paths"]))
    assert app is not None


def test_status_reports_missing_sha256_sidecar(artifacts, tmp_path):
    caption_no_sidecar = tmp_path / "caption_no_sha.pt"
    caption_no_sidecar.write_bytes(artifacts["paths"].caption_checkpoint.read_bytes())
    tiny_no_sidecar = tmp_path / "tiny_no_sha.pt"
    tiny_no_sidecar.write_bytes(artifacts["paths"].encoder_checkpoint.read_bytes())
    bundle_no_sidecar = tmp_path / "bundle_no_sha.json"
    bundle_no_sidecar.write_text("{}", encoding="utf-8")

    service = FeatherLensService(
        GuiModelPaths(
            bundle=bundle_no_sidecar,
            scratch_checkpoint=None,
            color_checkpoint=artifacts["paths"].color_checkpoint,
            caption_checkpoint=caption_no_sidecar,
            encoder_checkpoint=tiny_no_sidecar,
        )
    )
    statuses = service.status()
    assert statuses["Classification (ensemble)"] == "missing sidecar: bundle_no_sha.json.sha256"
    assert statuses["Captioning decoder"] == "missing sidecar: caption_no_sha.pt.sha256"
    assert statuses["Captioning encoder (tiny.pt)"] == "missing sidecar: tiny_no_sha.pt.sha256"
    assert statuses["Colorization"] == "ready"


def test_caption_length_penalty_override_and_run_config_none_fallback(artifacts, tmp_path, monkeypatch):
    from src.gui import service as gui_service

    service = FeatherLensService(artifacts["paths"])
    default_res = service.caption(artifacts["color"], beam_size=2)
    override_res = service.caption(artifacts["color"], beam_size=2, length_penalty=0.0)
    assert default_res["decoding"]["length_penalty"] == 0.7
    assert override_res["decoding"]["length_penalty"] == 0.0

    # Strip run_config cleanly to simulate a legacy checkpoint without run_config.
    stripped = tmp_path / "legacy_caption.pt"
    payload = torch.load(artifacts["paths"].caption_checkpoint, map_location="cpu", weights_only=True)
    payload["run_config"] = None
    torch.save(payload, stripped)
    stripped.with_name(stripped.name + ".sha256").write_text(_sha(stripped) + "\n", encoding="ascii")

    monkeypatch.setattr(gui_service, "CONFIG_DIR", Path("configs"))
    legacy_paths = GuiModelPaths(
        bundle=artifacts["paths"].bundle,
        color_checkpoint=artifacts["paths"].color_checkpoint,
        caption_checkpoint=stripped,
        encoder_checkpoint=artifacts["paths"].encoder_checkpoint,
        encoder_sha256=artifacts["paths"].encoder_sha256,
        device="cpu",
    )
    legacy_service = FeatherLensService(legacy_paths)
    legacy_res = legacy_service.caption(artifacts["color"])
    assert legacy_res["decoding"]["beam_size"] == 3
    assert legacy_res["decoding"]["length_penalty"] == 0.7
    assert legacy_res["decoding"]["max_len"] == 12


def test_concurrent_lazy_loading_is_thread_safe(artifacts, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from src.models import backbone as backbone_mod
    from src.training import caption_trainer

    # Fresh service pointing at the same valid artifacts so lazy loading actually runs.
    service = FeatherLensService(artifacts["paths"])
    load_calls = {"caption": 0, "encoder": 0}
    orig_load_cap = caption_trainer.load_caption_checkpoint
    orig_backbone = backbone_mod.ConvNeXtBackbone

    def counted_load_cap(*args, **kwargs):
        load_calls["caption"] += 1
        return orig_load_cap(*args, **kwargs)

    def counted_backbone(*args, **kwargs):
        load_calls["encoder"] += 1
        return orig_backbone(*args, **kwargs)

    monkeypatch.setattr(caption_trainer, "load_caption_checkpoint", counted_load_cap)
    monkeypatch.setattr(backbone_mod, "ConvNeXtBackbone", counted_backbone)

    with ThreadPoolExecutor(max_workers=4) as pool:
        cap_futs = [pool.submit(service.caption, artifacts["color"], beam_size=2, length_penalty=0.0) for _ in range(4)]
        cam_futs = [pool.submit(service.gradcam, artifacts["color"], model="scratch") for _ in range(2)]
        for fut in cap_futs + cam_futs:
            fut.result()

    assert load_calls["caption"] == 1
    assert load_calls["encoder"] == 1


def test_app_resolve_paths_fallbacks(tmp_path, monkeypatch):
    from src.gui.app import _resolve_paths, parse_args

    monkeypatch.chdir(tmp_path)
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    bundle = custom_dir / "bundle.json"
    bundle.write_text("{}", encoding="utf-8")

    fallback_tiny = tmp_path / "classifier" / "tiny.pt"
    fallback_tiny.parent.mkdir(parents=True)
    fallback_tiny.write_bytes(b"tiny")

    scratch = tmp_path / "outputs" / "scratch_m2" / "model.pt"
    scratch.parent.mkdir(parents=True)
    scratch.write_bytes(b"scratch")

    args = parse_args(["--bundle", str(bundle)])
    resolved = _resolve_paths(args)
    assert resolved.encoder_checkpoint == Path("classifier/tiny.pt")
    assert resolved.scratch_checkpoint == Path("outputs/scratch_m2/model.pt")
    assert resolved.caption_alt_checkpoint is None


def test_app_pipeline_empty_image_and_default_length_penalty(artifacts):
    from src.gui.app import (
        _caption_outputs,
        _classification_outputs,
        _colorization_outputs,
        _default_length_penalty,
        _pipeline_outputs,
    )

    service = FeatherLensService(artifacts["paths"])
    assert _pipeline_outputs(service, None, "ensemble", 3) == (None, None, None, None, "", "Upload a bird photo first.")
    assert _classification_outputs(service, None, "ensemble", "tiny") == (None, None, "Upload a bird photo first.")
    assert _colorization_outputs(service, None) == (None, None, None, "Upload a bird photo first.")
    assert _caption_outputs(service, None, 3) == "Upload a bird photo first."
    assert _default_length_penalty(service) == 0.7  # the fixture checkpoint saved 0.7

    # A missing checkpoint falls back to the YAML default instead of guessing from its file name.
    wide_paths = GuiModelPaths(
        bundle=artifacts["paths"].bundle,
        caption_checkpoint=Path("outputs/caption_transformer_wide/best.pt"),
        encoder_checkpoint=artifacts["paths"].encoder_checkpoint,
        encoder_sha256=artifacts["paths"].encoder_sha256,
    )
    assert _default_length_penalty(FeatherLensService(wide_paths)) == 0.7


def test_caption_switcher_and_resolve_alt_autodiscovery(artifacts, tmp_path, monkeypatch):
    from src.gui.app import _default_length_penalty, _resolve_paths, parse_args

    vocabulary = CaptionVocabulary(SPECIAL_TOKENS + ("a", "small", "bird", "with", "red", "wings"), min_freq=1)
    transformer = build_caption_decoder(
        "transformer",
        {"vocab_size": len(vocabulary), "d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "max_len": 12},
    )
    alt_ckpt = tmp_path / "caption_transformer_wide.pt"
    save_caption_checkpoint(
        alt_ckpt,
        decoder_name="transformer",
        decoder=transformer,
        vocabulary=vocabulary,
        training_config=CaptionTrainingConfig(),
        history=[{"epoch": 1}],
        run_config={"image_size": 64, "beam_size": 2, "max_len": 12, "length_penalty": 0.0, "no_repeat_ngram": 3},
    )

    service = FeatherLensService(artifacts["paths"], caption_alt_checkpoint=alt_ckpt)
    assert service.caption_choices() == ["Wide LSTM", "Wide Transformer"]
    statuses = service.status()
    assert statuses["Captioning decoder"] == "ready"
    assert statuses["Captioning decoder (Wide Transformer)"] == "ready"
    # Each choice starts at its own checkpoint's saved setting, as the CLI does.
    assert _default_length_penalty(service, "Wide LSTM") == 0.7
    assert _default_length_penalty(service, "Wide Transformer") == 0.0
    assert service.caption(artifacts["color"], beam_size=1, model="Wide Transformer")["decoding"]["length_penalty"] == 0.0

    res_lstm = service.caption(artifacts["color"], beam_size=1, model="Wide LSTM")
    res_tr = service.caption(artifacts["color"], beam_size=1, length_penalty=0.0, model="Wide Transformer")
    assert res_lstm["decoder"] == "lstm"
    assert res_tr["decoder"] == "transformer"
    assert res_tr["decoding"]["length_penalty"] == 0.0

    monkeypatch.chdir(tmp_path)
    auto_alt = tmp_path / "outputs" / "caption_transformer_wide" / "best.pt"
    auto_alt.parent.mkdir(parents=True)
    auto_alt.write_bytes(b"tw")
    resolved = _resolve_paths(parse_args([]))
    assert resolved.caption_alt_checkpoint == Path("outputs/caption_transformer_wide/best.pt")


def test_app_builds_with_caption_switcher_without_launching(artifacts, tmp_path):
    pytest.importorskip("gradio")
    from src.gui.app import build_app

    vocabulary = CaptionVocabulary(SPECIAL_TOKENS + ("a", "small", "bird", "with", "red", "wings"), min_freq=1)
    transformer = build_caption_decoder(
        "transformer",
        {"vocab_size": len(vocabulary), "d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "max_len": 12},
    )
    alt_ckpt = tmp_path / "caption_transformer_wide.pt"
    save_caption_checkpoint(
        alt_ckpt,
        decoder_name="transformer",
        decoder=transformer,
        vocabulary=vocabulary,
        training_config=CaptionTrainingConfig(),
        history=[{"epoch": 1}],
        run_config={"image_size": 64, "beam_size": 2, "max_len": 12, "length_penalty": 0.7, "no_repeat_ngram": 3},
    )
    service = FeatherLensService(artifacts["paths"], caption_alt_checkpoint=alt_ckpt)
    assert build_app(service) is not None

