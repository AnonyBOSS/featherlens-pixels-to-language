"""Model loading and inference behind the FeatherLens GUI.

The GUI is a thin layer: every prediction here goes through the same code the
CLI uses (``src.evaluation.inference``, ``src.evaluation.gradcam``,
``src.models.colorization`` and the caption decoders), and every input image
is read from a file path with ``load_rgb`` so EXIF rotation and RGB
conversion match the CLI exactly. Models are loaded lazily on first use and
kept in memory, so a missing checkpoint only disables its own task.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
import threading
from typing import Any

import numpy as np
from PIL import Image
import torch

from src.data.colorization import prepare_colorization_sample
from src.data.image_io import load_rgb
from src.data.transforms import classification_transform

__all__ = ["GuiModelPaths", "FeatherLensService", "ModelUnavailable"]

# The frozen encoder that produced the caption feature caches (see src/cli_tasks/caption.py).
DEFAULT_ENCODER_SHA256 = "98731eaf05477d5b928bb78d8e8e627c5b7c094e6c60ecde8c2c7351cc00409d"
CONFIG_DIR = Path("configs")
# decoding.length_penalty in configs/caption_*.yaml, for a checkpoint that saved no run settings.
DEFAULT_LENGTH_PENALTY = 0.7


def _check_status(path: Path | None, *, require_sidecar: bool = False) -> str:
    if path is None:
        return "not configured"
    resolved = Path(path)
    if not resolved.is_file():
        return f"missing: {resolved}"
    if require_sidecar:
        sidecar = resolved.with_suffix(resolved.suffix + ".sha256")
        if not sidecar.is_file():
            return f"missing sidecar: {sidecar.name}"
    return "ready"


class ModelUnavailable(RuntimeError):
    """Raised when a task's checkpoint was not configured or cannot be found."""


@dataclass(frozen=True)
class GuiModelPaths:
    """Where each trained model lives. Any entry may be ``None`` to disable that task."""

    bundle: Path | None = Path("classifier/bundle.json")
    scratch_checkpoint: Path | None = None
    color_checkpoint: Path | None = Path("outputs/color_run/best.pt")
    caption_checkpoint: Path | None = Path("outputs/cap_lstm_tuned/best.pt")
    encoder_checkpoint: Path | None = Path("classifier/tiny.pt")
    encoder_sha256: str | None = DEFAULT_ENCODER_SHA256
    prepared_dir: Path = Path("preparation")
    device: str = "cpu"
    caption_alt_checkpoint: Path | None = None


def _existing(path: Path | None, what: str) -> Path:
    if path is None:
        raise ModelUnavailable(f"No {what} configured.")
    path = Path(path)
    if not path.is_file():
        raise ModelUnavailable(f"{what} not found at {path}. Download it from the team Drive folder.")
    return path


def _to_uint8_image(rgb_chw: torch.Tensor) -> Image.Image:
    """Convert a [3, H, W] float tensor in [0, 1] into a PIL RGB image."""
    array = (rgb_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0)
    return Image.fromarray(array.round().astype(np.uint8))


def _content_box(mask_hw: torch.Tensor) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) of the photo area inside the white padding."""
    ys, xs = mask_hw.nonzero(as_tuple=True)
    if len(ys) == 0:
        height, width = mask_hw.shape
        return 0, 0, width, height
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _caption_label(path: Path) -> str:
    lowered = str(path).lower()
    if "transformer" in lowered or "transf" in lowered:
        return "Wide Transformer" if "wide" in lowered else "Transformer"
    return "Wide LSTM"


class FeatherLensService:
    """Load the three task models on demand and run single-image inference."""

    def __init__(
        self,
        paths: GuiModelPaths,
        *,
        caption_alt_checkpoint: Path | None = None,
    ) -> None:
        self.paths = paths
        self.caption_alt_checkpoint = (
            caption_alt_checkpoint if caption_alt_checkpoint is not None else paths.caption_alt_checkpoint
        )
        self.device = torch.device(paths.device)
        self._lock = threading.RLock()
        self._classifier = None
        self._scratch = None
        self._colorizer = None
        self._captions: dict[str, tuple[Any, Any, dict[str, Any], dict[str, Any]]] = {}
        self._encoder = None
        self._class_names: list[str] | None = None

    def _caption_entries(self) -> list[tuple[str, Path | None]]:
        entries: list[tuple[str, Path | None]] = []
        primary = self.paths.caption_checkpoint
        primary_label = _caption_label(primary) if primary is not None else "Wide LSTM"
        entries.append((primary_label, primary))
        if self.caption_alt_checkpoint is not None:
            alt_label = _caption_label(self.caption_alt_checkpoint)
            if alt_label == primary_label:
                alt_label = "Secondary captioner"
            entries.append((alt_label, self.caption_alt_checkpoint))
        return entries

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, str]:
        """Describe which tasks are ready, for the GUI header."""
        report = {
            "Classification (ensemble)": _check_status(self.paths.bundle, require_sidecar=True),
            "Classification (scratch CNN)": _check_status(self.paths.scratch_checkpoint),
            "Colorization": _check_status(self.paths.color_checkpoint),
            "Captioning decoder": _check_status(self.paths.caption_checkpoint, require_sidecar=True),
            "Captioning encoder (tiny.pt)": _check_status(self.paths.encoder_checkpoint, require_sidecar=True),
        }
        if self.caption_alt_checkpoint is not None:
            alt_label = self._caption_entries()[-1][0]
            report[f"Captioning decoder ({alt_label})"] = _check_status(
                self.caption_alt_checkpoint, require_sidecar=True
            )
        return report

    def classifier_choices(self) -> list[str]:
        choices = []
        if self.paths.bundle is not None and Path(self.paths.bundle).is_file():
            choices.append("ensemble")
        if self.paths.scratch_checkpoint is not None and Path(self.paths.scratch_checkpoint).is_file():
            choices.append("scratch")
        return choices or ["ensemble"]

    def caption_choices(self) -> list[str]:
        choices = [
            label for label, path in self._caption_entries()
            if path is not None and Path(path).is_file()
        ]
        if choices:
            return choices
        return [self._caption_entries()[0][0]]

    # ---------------------------------------------------------- classification
    def _load_classifier(self):
        with self._lock:
            if self._classifier is None:
                from src.evaluation.inference import load_classifier

                self._classifier = load_classifier(
                    _existing(self.paths.bundle, "classifier bundle"), device=str(self.device)
                )
            return self._classifier

    def class_names(self) -> list[str]:
        with self._lock:
            if self._class_names is None:
                if self.paths.bundle is not None and Path(self.paths.bundle).is_file():
                    self._class_names = list(self._load_classifier().class_names)
                else:
                    prepared = json.loads(
                        (Path(self.paths.prepared_dir) / "preparation.json").read_text(encoding="utf-8")
                    )
                    self._class_names = list(prepared["class_names"])
            return self._class_names

    def _load_scratch(self):
        with self._lock:
            if self._scratch is None:
                from src.models.scratch import ScratchConfig, create_scratch_model

                path = _existing(self.paths.scratch_checkpoint, "scratch CNN checkpoint")
                # Scratch checkpoints pickle a ScratchConfig, so they need weights_only=False.
                # Only load checkpoints your team produced.
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                config = checkpoint.get("model_config", ScratchConfig())
                if isinstance(config, dict):
                    config = ScratchConfig(**config)
                model = create_scratch_model(config)
                model.load_state_dict(checkpoint["model_state_dict"])
                self._scratch = model.to(self.device).eval()
            return self._scratch

    def classify(self, image_path: str | Path, *, model: str = "ensemble", top_k: int = 5) -> dict[str, Any]:
        """Return the top-k species with probabilities for one image file."""
        if model == "ensemble":
            from src.evaluation.inference import predict_image

            return predict_image(self._load_classifier(), image_path, top_k=top_k)
        if model == "scratch":
            scratch = self._load_scratch()
            names = self.class_names()
            with load_rgb({"path": str(image_path)}) as image:
                tensor = classification_transform(training=False)(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probabilities = torch.softmax(scratch(tensor).float(), dim=1)[0].cpu()
            order = probabilities.argsort(descending=True, stable=True)[:top_k].tolist()
            return {
                "class_id": order[0], "class_name": names[order[0]],
                "probability": float(probabilities[order[0]]),
                "top_k": [{"class_id": i, "class_name": names[i], "probability": float(probabilities[i])}
                          for i in order],
                "confidence_type": "uncalibrated_model_probability", "device": str(self.device),
            }
        raise ValueError(f"unknown classifier '{model}'; choose 'ensemble' or 'scratch'")

    def gradcam(self, image_path: str | Path, *, model: str = "ensemble", component: str = "tiny",
                target_class: int | None = None) -> tuple[Image.Image, dict[str, Any]]:
        """Return a Grad-CAM overlay on the native image and a short description."""
        from src.evaluation.gradcam import compute_gradcam, render_gradcam

        if model == "ensemble":
            classifier = self._load_classifier()
            if component not in classifier.models:
                raise ValueError(f"component must be one of {sorted(classifier.models)}")
            network = classifier.models[component]
            image_size = classifier.preprocessing[component].image_size
            transform = classifier.preprocessing[component].build_transform(training=False)
            names = classifier.class_names
        elif model == "scratch":
            network = self._load_scratch()
            image_size = 224
            transform = classification_transform(training=False)
            names = self.class_names()
        else:
            raise ValueError(f"unknown classifier '{model}'")

        with self._lock:
            with load_rgb({"path": str(image_path)}) as image:
                tensor = transform(image).unsqueeze(0).to(self.device)
                computed = compute_gradcam(network, tensor, target_class)
                with tempfile.TemporaryDirectory() as folder:
                    overlay_path = render_gradcam(image, computed["heatmap"], image_size,
                                                  output_path=Path(folder) / "gradcam.png")
                    with Image.open(overlay_path) as overlay:
                        result = overlay.convert("RGB").copy()
        predicted = computed["predicted_class"]
        target = predicted if target_class is None else target_class
        info = {
            "model": model if model == "scratch" else f"ensemble/{component}",
            "explained_class": names[target],
            "component_prediction": names[predicted],
        }
        return result, info

    # ------------------------------------------------------------ colorization
    def _load_colorizer(self):
        with self._lock:
            if self._colorizer is None:
                from src.evaluation.colorization_metrics import load_colorization_checkpoint

                model, _, _ = load_colorization_checkpoint(
                    _existing(self.paths.color_checkpoint, "colorization checkpoint"), device=self.device
                )
                self._colorizer = model.eval()
            return self._colorizer

    def colorize(self, image_path: str | Path) -> dict[str, Any]:
        """Return the grayscale input, the colorized output and the original, cropped to the photo.

        When the input is already in color, PSNR and MAE against it are returned
        too; for a black-and-white photo those scores are meaningless.
        """
        from src.evaluation.colorization_metrics import reconstruct_pred_rgb

        model = self._load_colorizer()
        with load_rgb({"path": str(image_path)}) as image:
            sample = prepare_colorization_sample(image, image_size=224, horizontal_flip=False)
            had_color = _has_color(image)
        l_norm = sample["l_norm"].unsqueeze(0).to(self.device)
        encoder_input = sample["encoder_input"].unsqueeze(0).to(self.device)
        with torch.inference_mode():
            ab = model(encoder_input, l_norm).float()
            predicted = reconstruct_pred_rgb(l_norm, ab)[0].cpu()
            zero = reconstruct_pred_rgb(l_norm, torch.zeros_like(ab))[0].cpu()
            target = reconstruct_pred_rgb(l_norm, sample["ab_target"].unsqueeze(0).to(self.device))[0].cpu()

        mask = sample["content_mask"][0]
        left, top, right, bottom = _content_box(mask)
        crop = (slice(None), slice(top, bottom), slice(left, right))
        result: dict[str, Any] = {
            "grayscale": _to_uint8_image(zero[crop]),
            "colorized": _to_uint8_image(predicted[crop]),
            "original": _to_uint8_image(target[crop]),
            "metrics": None,
        }
        if had_color:
            error = (predicted[crop] - target[crop]).double()
            mse = float(error.square().mean())
            result["metrics"] = {
                "psnr_db": round(-10 * math.log10(max(mse, 1e-10)), 2),
                "mae_0_255": round(255 * float(error.abs().mean()), 2),
            }
        return result

    # -------------------------------------------------------------- captioning
    def _resolve_caption_target(self, model: str | None) -> tuple[str, Path]:
        entries = self._caption_entries()
        if model is None:
            label, path = entries[0]
            return label, _existing(path, "caption checkpoint")

        query = model.strip().lower()
        for label, path in entries:
            if query == label.lower():
                return label, _existing(path, f"caption checkpoint ({label})")
        if query in {"lstm", "transformer"}:
            for label, path in entries:
                lower_label = label.lower()
                lower_path = str(path).lower() if path is not None else ""
                if query in lower_label or query in lower_path:
                    return label, _existing(path, f"caption checkpoint ({label})")
        available = [label for label, _ in entries]
        raise ValueError(f"unknown caption model {model!r}; choose from {available}")

    def _load_caption(self, model: str | None = None):
        _, target_path = self._resolve_caption_target(model)
        cache_key = str(target_path.resolve())
        with self._lock:
            if cache_key not in self._captions:
                from src.training.caption_trainer import load_caption_checkpoint, load_caption_run_config

                decoder, vocabulary, payload = load_caption_checkpoint(target_path, device=self.device)
                run_config = payload.get("run_config")
                if run_config is None:
                    config_path = CONFIG_DIR / f"caption_{payload['decoder']['name']}.yaml"
                    if config_path.is_file():
                        run_config = {
                            **load_caption_run_config(config_path).to_dict(),
                            "max_len": decoder.config.max_len,
                        }
                    else:
                        run_config = {}
                self._captions[cache_key] = (decoder, vocabulary, payload, run_config)
            return self._captions[cache_key]

    def _load_encoder(self):
        with self._lock:
            if self._encoder is None:
                from src.models.backbone import ConvNeXtBackbone

                self._encoder = ConvNeXtBackbone(
                    _existing(self.paths.encoder_checkpoint, "frozen encoder tiny.pt"),
                    device=self.device, expected_sha256=self.paths.encoder_sha256,
                ).eval()
            return self._encoder

    def caption_length_penalty(self, model: str | None = None) -> float:
        """The length penalty saved with the chosen checkpoint, which is also the CLI default."""
        _, _, _, run_config = self._load_caption(model)
        return float(run_config.get("length_penalty", DEFAULT_LENGTH_PENALTY))

    def caption(
        self,
        image_path: str | Path,
        *,
        beam_size: int | None = None,
        length_penalty: float | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Caption one image with the frozen encoder and the chosen trained decoder."""
        decoder, vocabulary, payload, run_config = self._load_caption(model)
        image_size = int(run_config.get("image_size", 224))
        decoding = {
            "beam_size": int(run_config.get("beam_size", 3) if beam_size is None else beam_size),
            "max_len": int(run_config.get("max_len", decoder.config.max_len)),
            "length_penalty": float(
                run_config.get("length_penalty", DEFAULT_LENGTH_PENALTY) if length_penalty is None else length_penalty
            ),
            "no_repeat_ngram": int(run_config.get("no_repeat_ngram", 3)),
        }
        with load_rgb({"path": str(image_path)}) as image:
            pixels = classification_transform(training=False, image_size=image_size, geometry="fit")(image)
        with torch.no_grad():
            features = self._load_encoder().forward_spatial_tokens(pixels.unsqueeze(0).to(self.device))
            features = features.half().float()  # the training caches were stored as float16
            token_ids = decoder.generate(features, **decoding)
        return {
            "caption": vocabulary.decode(token_ids[0].cpu()),
            "decoder": payload["decoder"]["name"],
            "decoding": decoding,
        }


def _has_color(image: Image.Image, threshold: float = 2.0) -> bool:
    """True when the RGB channels differ enough for the photo to count as color."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    spread = array.max(axis=2) - array.min(axis=2)
    return float(spread.mean()) > threshold
