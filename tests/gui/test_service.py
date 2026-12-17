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
