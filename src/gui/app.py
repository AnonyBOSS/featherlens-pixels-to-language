"""Gradio GUI for FeatherLens: classification, Grad-CAM, colorization and captioning.

Run from the repository root (see README "Graphical interface"):

    pip install -r requirements-gui.txt
    python -m src.gui --bundle classifier/bundle.json \
        --color-checkpoint outputs/color_run/best.pt \
        --caption-checkpoint outputs/cap_lstm_tuned/best.pt --device cpu

Each tab calls :class:`src.gui.service.FeatherLensService`, which reuses the
CLI's inference code. A task whose checkpoint is missing shows a message and
the other tabs keep working.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.gui.service import (
    DEFAULT_ENCODER_SHA256,
    DEFAULT_LENGTH_PENALTY,
    FeatherLensService,
    GuiModelPaths,
    ModelUnavailable,
)

__all__ = ["build_app", "main", "parse_args"]

_TITLE = "FeatherLens: From Pixels to Language"
_INTRO = (
    "One ConvNeXt-Tiny encoder, three tasks on CUB-200-2011 birds: species classification "
    "(with Grad-CAM), grayscale colorization and caption generation. Upload a bird photo."
)


def _status_markdown(service: FeatherLensService) -> str:
    lines = ["| Model | Status |", "| --- | --- |"]
    lines += [f"| {name} | {state} |" for name, state in service.status().items()]
    return "\n".join(lines)


class _MissingImageError(ValueError):
    """Raised cleanly when an action is submitted before uploading a photo."""


def _require_image(image_path: str | None) -> str:
    if not image_path:
        raise _MissingImageError("Upload a bird photo first.")
    return image_path


def _friendly(error: Exception) -> str:
    if isinstance(error, _MissingImageError):
        return str(error)
    if isinstance(error, ModelUnavailable):
        return f"Not available: {error}"
    return f"{type(error).__name__}: {error}"


def _classification_outputs(service: FeatherLensService, image_path: str | None, model: str,
                            component: str) -> tuple[dict[str, float] | None, Any, str]:
    try:
        path = _require_image(image_path)
        prediction = service.classify(path, model=model, top_k=5)
        labels = {row["class_name"]: row["probability"] for row in prediction["top_k"]}
        overlay, info = service.gradcam(path, model=model, component=component)
        note = (f"Grad-CAM explains **{info['explained_class']}** for `{info['model']}` "
                f"(that model alone predicts {info['component_prediction']}). Warm colors mark regions "
                "that raised this class score; they are relative, not causal proof.")
        return labels, overlay, note
    except Exception as error:  # noqa: BLE001 - shown to the user in the GUI
        return None, None, _friendly(error)


def _colorization_outputs(service: FeatherLensService, image_path: str | None):
    try:
        result = service.colorize(_require_image(image_path))
        metrics = result["metrics"]
        note = ("Input was already black and white, so there is no ground truth to score against."
                if metrics is None else
                f"Against the original colors: PSNR **{metrics['psnr_db']} dB**, "
                f"MAE **{metrics['mae_0_255']}** (0-255 scale).")
        return result["grayscale"], result["colorized"], result["original"], note
    except Exception as error:  # noqa: BLE001
        return None, None, None, _friendly(error)


def _caption_outputs(
    service: FeatherLensService,
    image_path: str | None,
    beam_size: float,
    length_penalty: float | None = None,
    caption_model: str | None = None,
) -> str:
    try:
        result = service.caption(
            _require_image(image_path),
            beam_size=int(beam_size),
            length_penalty=length_penalty,
            model=caption_model,
        )
        decoding = result["decoding"]
        return (
            f"**{result['caption']}**\n\n"
            f"Decoder: `{result['decoder']}`, beam size {decoding['beam_size']}, "
            f"length penalty {decoding['length_penalty']}."
        )
    except Exception as error:  # noqa: BLE001
        return _friendly(error)


_LENGTH_PENALTY_LABEL = "Length penalty (starts at the checkpoint's saved value; val sweep picked 0.0)"


def _default_length_penalty(service: FeatherLensService, choice: str | None = None) -> float:
    """The chosen checkpoint's saved length penalty, the same default the CLI uses.

    Read from the checkpoint itself, not guessed from its file name, so the GUI and
    ``python -m src.cli predict --task caption`` give the same caption by default.
    """
    try:
        return service.caption_length_penalty(choice)
    except Exception:  # noqa: BLE001  missing weights: the caption output shows that error itself
        return DEFAULT_LENGTH_PENALTY


def _pipeline_outputs(
    service: FeatherLensService,
    image_path: str | None,
    model: str,
    beam_size: float,
    length_penalty: float | None = None,
    caption_model: str | None = None,
):
    if not image_path:
        return None, None, None, None, "", "Upload a bird photo first."
    labels, overlay, cam_note = _classification_outputs(service, image_path, model, "tiny")
    gray, colorized, _, color_note = _colorization_outputs(service, image_path)
    caption = _caption_outputs(
        service, image_path, beam_size, length_penalty=length_penalty, caption_model=caption_model
    )
    return labels, overlay, gray, colorized, caption, f"{cam_note}\n\n{color_note}"


def build_app(service: FeatherLensService):
    """Create the Gradio Blocks app. Gradio is imported here so tests can skip it."""
    import gradio as gr

    choices = service.classifier_choices()
    caption_choices = service.caption_choices()
    default_caption = caption_choices[0]
    default_lp = _default_length_penalty(service, default_caption)
    with gr.Blocks(title=_TITLE, analytics_enabled=False) as app:
        gr.Markdown(f"# {_TITLE}\n{_INTRO}")
        with gr.Accordion("Loaded models", open=False):
            gr.Markdown(_status_markdown(service))

        with gr.Tab("Full pipeline"):
            with gr.Row():
                with gr.Column():
                    image = gr.Image(type="filepath", label="Bird photo")
                    model = gr.Dropdown(choices, value=choices[0], label="Classifier")
                    cap_model = gr.Dropdown(caption_choices, value=default_caption, label="Caption model")
                    beam = gr.Slider(1, 5, value=3, step=1, label="Caption beam size")
                    lp = gr.Slider(
                        0.0,
                        1.5,
                        value=default_lp,
                        step=0.1,
                        label=_LENGTH_PENALTY_LABEL,
                    )
                    run = gr.Button("Run all three tasks", variant="primary")
                with gr.Column():
                    labels = gr.Label(num_top_classes=5, label="Species (top 5)")
                    caption = gr.Markdown(label="Caption")
            with gr.Row():
                cam = gr.Image(label="Grad-CAM", height=320)
                gray = gr.Image(label="Grayscale input", height=320)
                colorized = gr.Image(label="Colorized", height=320)
            notes = gr.Markdown()
            cap_model.change(lambda choice: _default_length_penalty(service, choice), [cap_model], [lp],
                             queue=False)
            run.click(lambda *a: _pipeline_outputs(service, *a), [image, model, beam, lp, cap_model],
                      [labels, cam, gray, colorized, caption, notes], api_name="pipeline")

        with gr.Tab("Classification + Grad-CAM"):
            with gr.Row():
                with gr.Column():
                    c_image = gr.Image(type="filepath", label="Bird photo")
                    c_model = gr.Dropdown(choices, value=choices[0], label="Classifier")
                    c_component = gr.Dropdown(["tiny", "base"], value="tiny",
                                              label="Ensemble member to explain (ignored for scratch)")
                    c_run = gr.Button("Classify", variant="primary")
                with gr.Column():
                    c_labels = gr.Label(num_top_classes=5, label="Species (top 5)")
                    c_cam = gr.Image(label="Grad-CAM overlay")
                    c_note = gr.Markdown()
            c_run.click(lambda *a: _classification_outputs(service, *a),
                        [c_image, c_model, c_component], [c_labels, c_cam, c_note], api_name="classify")

        with gr.Tab("Colorization"):
            with gr.Row():
                k_image = gr.Image(type="filepath", label="Photo (color or black and white)")
                k_run = gr.Button("Colorize", variant="primary")
            with gr.Row():
                k_gray = gr.Image(label="Grayscale input")
                k_color = gr.Image(label="Model output")
                k_truth = gr.Image(label="Original colors")
            k_note = gr.Markdown()
            k_run.click(lambda *a: _colorization_outputs(service, *a), [k_image],
                        [k_gray, k_color, k_truth, k_note], api_name="colorize")

        with gr.Tab("Captioning"):
            with gr.Row():
                with gr.Column():
                    t_image = gr.Image(type="filepath", label="Bird photo")
                    t_model = gr.Dropdown(caption_choices, value=default_caption, label="Caption model")
                    t_beam = gr.Slider(1, 5, value=3, step=1, label="Beam size (1 = greedy)")
                    t_lp = gr.Slider(
                        0.0,
                        1.5,
                        value=default_lp,
                        step=0.1,
                        label=_LENGTH_PENALTY_LABEL,
                    )
                    t_run = gr.Button("Generate caption", variant="primary")
                t_caption = gr.Markdown(label="Caption")
            t_model.change(lambda choice: _default_length_penalty(service, choice), [t_model], [t_lp],
                           queue=False)
            t_run.click(
                lambda *a: _caption_outputs(service, *a),
                [t_image, t_beam, t_lp, t_model],
                [t_caption],
                api_name="caption",
            )
    return app


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the FeatherLens Gradio GUI")
    parser.add_argument("--bundle", type=Path, default=Path("classifier/bundle.json"),
                        help="Ensemble classifier bundle (also holds tiny.pt)")
    parser.add_argument("--scratch-checkpoint", type=Path,
                        help="Optional from-scratch CNN best_model.pt to compare with the ensemble")
    parser.add_argument("--color-checkpoint", type=Path, default=Path("outputs/color_run/best.pt"))
    parser.add_argument("--caption-checkpoint", type=Path, default=Path("outputs/cap_lstm_tuned/best.pt"))
    parser.add_argument("--caption-alt-checkpoint", type=Path,
                        help="Optional second caption checkpoint (auto-detects outputs/caption_transformer_wide/best.pt)")
    parser.add_argument("--encoder-checkpoint", type=Path,
                        help="Frozen caption encoder; defaults to tiny.pt beside --bundle")
    parser.add_argument("--skip-encoder-hash", action="store_true",
                        help="Accept an encoder other than the pinned tiny.pt (captions may be wrong)")
    parser.add_argument("--prepared-dir", type=Path, default=Path("preparation"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    return parser.parse_args(argv)


def _resolve_paths(args: argparse.Namespace) -> GuiModelPaths:
    if args.encoder_checkpoint is not None:
        encoder = args.encoder_checkpoint
    else:
        beside_bundle = args.bundle.parent / "tiny.pt"
        encoder = beside_bundle if beside_bundle.is_file() else Path("classifier/tiny.pt")
    default_scratch = Path("outputs/scratch_m2/model.pt")
    scratch = (
        args.scratch_checkpoint
        if args.scratch_checkpoint is not None
        else (default_scratch if default_scratch.is_file() else None)
    )
    default_alt = Path("outputs/caption_transformer_wide/best.pt")
    caption_alt = (
        args.caption_alt_checkpoint
        if args.caption_alt_checkpoint is not None
        else (
            default_alt
            if default_alt.is_file() and default_alt != args.caption_checkpoint
            else None
        )
    )
    return GuiModelPaths(
        bundle=args.bundle,
        scratch_checkpoint=scratch,
        color_checkpoint=args.color_checkpoint,
        caption_checkpoint=args.caption_checkpoint,
        encoder_checkpoint=encoder,
        encoder_sha256=None if args.skip_encoder_hash else DEFAULT_ENCODER_SHA256,
        prepared_dir=args.prepared_dir,
        device=args.device,
        caption_alt_checkpoint=caption_alt,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = _resolve_paths(args)
    service = FeatherLensService(paths)
    for name, state in service.status().items():
        print(f"{name}: {state}")
    build_app(service).launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
