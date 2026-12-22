# FeatherLens

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-blue)](https://huggingface.co/spaces/AnonyBOSS1/featherlens)
[![Model Weights](https://img.shields.io/badge/🤗%20Weights-Hugging%20Face%20Hub-yellow)](https://huggingface.co/AnonyBOSS1/featherlens-weights)

PyTorch project on **CUB-200-2011** exploring fine-grained bird classification first, with the learned CNN representations meant to support downstream colorization and image captioning.

## Classification Results

| Model | Val Top-1 | Test Top-1 | Macro F1 (Test) | Reference |
| --- | ---: | ---: | ---: | --- |
| ConvNeXt-Tiny + ConvNeXt-V2 Base ensemble (50/50 prob. avg) | 90.92% | 90.30% | 90.12% | [`docs/models.md`](docs/models.md#1-convnext-ensemble-9030-test-top-1) |
| ConvNeXt-Tiny alone (`tiny.pt`, shared encoder for Tasks 2 and 3) | — | 88.89% | 88.79% | M1 report (frozen M1 component) |
| iNaturalist2021 ResNet-50 (320px LDA head refit) | 87.92% | 87.54% | 87.62% | [`docs/models.md`](docs/models.md#2-inaturalist-resnet-50-8754-test-top-1) |
| Scratch CNN (M2 Regularized, `2,875,368` params) | 64.08% | 62.96% | 62.82% | [`docs/models.md`](docs/models.md#scratch-cnn-6296-test-top-1) · [`progress`](docs/classification_training_progress.md) |

Ensemble validation/test metrics are full-split measurements (`1,200` / `5,794`). A separate validation-only horizontal-flip TTA check reached `91.00%`; `94%` was not reached.
For the Scratch CNN (same `2,875,368`-parameter `ScratchClassifier`), the M1 baseline scored `50.67%` val / `47.15%` test / `46.88%` Macro-F1; M2 regularization (`configs/cls.yaml`) improved validation Top-1 by `+13.42 pp` and official test Top-1 by `+15.81 pp` (`+15.94 pp` Macro-F1).

## Colorization Results (Official Test, 5,794 Images)

| Model | Params (trainable) | Content PSNR ↑ | Content SSIM ↑ | Content MAE (0–255) ↓ | Lab L1 ↓ | Full-canvas PSNR ↑ | Reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ConvNeXtColorizer` (frozen `tiny.pt` + High-Res `L` skip, L1, epoch 15) | 36,763,266 (8,944,674) | **24.54 dB** | **0.9341** | **11.55** | **0.0668** | **25.86 dB** | [`docs/models.md`](docs/models.md#3-task-2-image-colorization) |
| Zero-Chroma baseline (`ab = 0`, i.e. the grayscale input) | 0 | 22.80 dB | 0.9256 | 14.94 | 0.0884 | 24.14 dB | [`docs/models.md`](docs/models.md#3-task-2-image-colorization) |
| Zhang et al. SIGGRAPH17 (released weights, no hints, same rows and metrics) | 34,187,027 | 23.87 dB | 0.9288 | 12.20 | 0.0695 | 25.21 dB | [`docs/models.md`](docs/models.md#3-task-2-image-colorization) |
| Zhang et al. ECCV16 (released weights, same rows and metrics) | 32,236,011 | 21.72 dB | 0.9145 | 15.40 | 0.0886 | 23.03 dB | [`docs/models.md`](docs/models.md#3-task-2-image-colorization) |

"Content" scores cover the photo area only; "full canvas" includes the white padding. The ConvNeXtColorizer row is the checkpoint picked on validation from the L1/MSE and frozen/partial ablations (frozen L1 was best on every val metric) and scored once on the official test split. The Zero-Chroma row is the benchmark floor: it reproduces lightness exactly, so a useful colorizer must beat it on the same rows with the same metrics. Ours does on every metric (+1.74 dB PSNR, +0.0085 SSIM, 3.39 lower MAE, 0.0216 lower Lab L1), and it also beats both published Zhang et al. colorizers run on the same rows (SIGGRAPH17 by 0.67 dB content PSNR). To reproduce a benchmark row:

```powershell
python -m src.evaluation.colorization_metrics --baseline zero-chroma --prepared-dir preparation --split test --allow-official-test --device cpu --output-dir outputs/color_bench --no-save-images
# --baseline eccv16 / siggraph17 score Zhang et al.'s released models the same way
```

## Captioning Results (Official Test, 5,794 Images)

Every model and decoding setting was picked on val only (`k=3`; the extended ablation sweep picked `lp=0.0`). The test split itself was scored more than once, for reporting; [`docs/models.md`](docs/models.md#evaluation-protocol-and-test-split-use) lists every time. The sweep rows come from [`docs/models.md`](docs/models.md#extended-ablation-and-baseline-sweep); the delivered rows are the checkpoints on the team Drive.

The headline is the mean ± standard deviation over seeds 42, 43 and 44. The last four columns are one checkpoint each (seed 42 for the sweep rows).

| Model | Params | Decoding | BLEU-4, 3 seeds | ROUGE-L, 3 seeds | BLEU-1 | BLEU-4 | ROUGE-L | Unique % |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide Transformer (`configs/caption_transformer_wide.yaml`, sweep) | 8,182,712 | `k=3, lp=0.0` | **0.6784 ± 0.0056** | **0.7526 ± 0.0032** | 0.9219 | 0.6862 | 0.7571 | 3.00% |
| Wide LSTM (Regularized, `configs/caption_lstm_tuned.yaml`, retrained in the sweep)¹ | 4,914,104 | `k=3, lp=0.0` | **0.6728 ± 0.0053** | **0.7491 ± 0.0026** | 0.9205 | 0.6803 | 0.7527 | 3.76% |
| Wide LSTM (Regularized), delivered, GUI default | 4,914,104 | `k=3, lp=0.7` | — | — | 0.9207 | 0.6801 | 0.7539 | 3.31% |
| Transformer (`configs/caption_transformer.yaml`), delivered | 3,883,448 | `k=3, lp=0.7` | — | — | 0.9247 | 0.6775 | 0.7526 | 2.74% |
| Constant caption (best train caption on val) | 0 | — | — | — | 0.8987 | 0.6056 | 0.7134 | 0.02% |
| Nearest train neighbour (same frozen features) | 0 | — | — | — | 0.8831 | 0.4413 | 0.6056 | 38.47% |
| Zero-Shot BLIP (`Salesforce/blip-image-captioning-base`) | External | `k=3` | — | — | 0.4315 | 0.0749 | 0.3295 | 25.11% |

¹ The sweep retrained the Wide LSTM config with seeds 42–44 so both decoders had the same protocol. Its seed-42 checkpoint (SHA-256 `9552d902…`) is not the one on Drive; the Drive and the GUI ship the delivered checkpoint in the next row, which scores almost the same.

Seed 42 is the best of the three Transformer seeds, so its 0.6862 overstates a typical run; quote the mean. Over seeds the two decoders are tied, and the LSTM is ahead on val.

**Read these scores against the constant baseline.** One fixed sentence written for every image ("this bird has wings that are black and has a white belly") already gets 0.6056 BLEU-4 and 0.7134 ROUGE-L on test. The learned decoders add about 0.07 BLEU-4 (3-seed means) and 0.04 ROUGE-L on top of that, and greedy decoding (`k=1`, 0.5951 BLEU-4) scores below it. CUB captions follow a common template and BLEU rewards matching it, which is also why beam search collapses onto a few sentences (3–4% unique captions). The clearer evidence that the decoders look at the image is colour: they mention 54% of the colours that at least 3 of the 10 annotators agree on (zero-shot BLIP: 9.6%), and only about 2% of their colour words are used by none of the references.

## Setup

Use Python 3.12 from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate

# CPU environment
pip install -r requirements.txt

# GPU environment (install matching CUDA PyTorch/torchvision first from pytorch.org).
# The reported GPU runs used torch 2.11.0+cu128; CI and the CPU pin use torch 2.14.1. Both run the same code.
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-gpu.txt
```

## Quick Commands

```powershell
# Ensemble CLI prediction, Grad-CAM, and evaluation (use --device cuda if available)
python -m src.cli predict --bundle classifier/bundle.json --image path/to/bird.jpg --device cpu
python -m src.cli gradcam --bundle classifier/bundle.json --image path/to/bird.jpg --component tiny --output outputs/cam.png --device cpu
python -m src.cli evaluate --bundle classifier/bundle.json --prepared-dir preparation --partition val --device cpu

# ResNet-50 training and evaluation
python -m src.resnet50.train --config configs/resnet50/inaturalist.yaml --train
python -m src.resnet50.evaluate --checkpoint path/to/model.pt --device cpu

# Task 3 captioning (requires spatial_{split}_224.pt caches in outputs/cache/; predict requires classifier/tiny.pt + .sha256)
python -m src.models.backbone --checkpoint classifier/tiny.pt --splits train val test --output-dir outputs/cache  # or download the caches from Drive
python -m src.cli train --task caption --config configs/caption_lstm_tuned.yaml --prepared-dir preparation --run-dir outputs/cap_lstm_tuned --device cuda
python -m src.cli evaluate --task caption --checkpoint outputs/cap_lstm_tuned/best.pt --prepared-dir preparation --partition test --allow-official-test --beam-size 3 --device cuda
python -m src.cli predict --task caption --checkpoint outputs/cap_lstm_tuned/best.pt --image path/to/bird.jpg --beam-size 3 --device cpu
python -m src.cli predict --task caption --checkpoint outputs/caption_transformer_wide/best.pt --image path/to/bird.jpg --beam-size 3 --length-penalty 0.0 --device cpu
python -m src.evaluation.caption_benchmark --prepared-dir preparation --partition test --allow-official-test --batch-size 32 --num-beams 3 --device cuda --output-dir outputs/cap_lstm_tuned/blip_test

# Task 2 colorization (needs classifier/tiny.pt; the first train run builds outputs/cache/color_{train,val}_224.pt
# with a .sha256 sidecar and checks them against the manifest on every later run)
python -m src.cli train --task colorization --config configs/colorization.yaml --prepared-dir preparation --run-dir outputs/color_run --device cuda
python -m src.cli evaluate --task colorization --checkpoint outputs/color_run/best.pt --prepared-dir preparation --partition test --allow-official-test --output-dir outputs/color_eval --device cuda
python -m src.cli predict --task colorization --checkpoint outputs/color_run/best.pt --image path/to/bird.jpg --output outputs/colorized.png --device cpu

# Scratch CNN (YAML config; --prepared-dir / --run-dir override the YAML paths; every run is logged to MLflow)
python -m src.cli train --config configs/cls.yaml --device cuda
python -m src.cli tune --config configs/cls.yaml --device cuda
python -m src.cli predict --checkpoint outputs/classification_run/best_model.pt --image path/to/bird.jpg  # Drive weights unpack to outputs/scratch_m2/model.pt

# Graphical interface for all three tasks (see "Graphical Interface" below)
python -m src.gui

# Exploratory data analysis
python -m src.eda.explore --full-training --split train

# Run test suite (set FEATHERLENS_PREPARED_DIR=preparation to include real-data check if cached)
python -m pytest -q
```

Drive prerequisites for Task 3 CLI reproduction:
- `classifier/tiny.pt` and `classifier/tiny.pt.sha256` (`SHA-256: 98731eaf05477d5b928bb78d8e8e627c5b7c094e6c60ecde8c2c7351cc00409d`) for single-image `python -m src.cli predict --task caption` (also available standalone at Drive root as `tiny.pt` + `tiny.pt.sha256`).
- `outputs/cache/spatial_{train,val,test}_224.pt` (and `.sha256` sidecars / verified YAML digests) for `train --task caption` and `evaluate --task caption`.

## Trained Weights (Team Drive)

Model files are too large for Git and live in the team Drive folder linked in the submission. Unzip each one so the files land at these paths (all are ignored by Git):

| Drive file | Unzip / copy to | Used by |
| --- | --- | --- |
| `Team18_ConvNeXt_Tiny_Base_Ensemble.zip` | `featherlens-pretrained/classifier/*` -> `classifier/` | Task 1 ensemble CLI and GUI (`bundle.json`, `tiny.pt`, `base.pt`) |
| `tiny.pt`, `tiny.pt.sha256` | `classifier/` | Standalone frozen ConvNeXt-Tiny encoder for Tasks 2–3 |
| `selected_scratch_resnet_224.zip` | `selected_scratch_resnet_224/model.pt` -> `outputs/scratch_m2/model.pt` | Task 1 scratch CNN (GUI `--scratch-checkpoint`) |
| `selected_resnet50_320.zip` | `selected_resnet50_320/` -> `outputs/resnet50_320/` | Task 1 ResNet-50 comparison |
| `Task2_Colorization_Weights_For_Loay.zip` | `color_l1_frozen/best.pt` -> `outputs/color_run/best.pt` | Task 2 colorization CLI and GUI (selected L1 frozen run) |
| `selected_caption_lstm_224.zip` | all files -> `outputs/cap_lstm_tuned/` | Task 3 delivered Wide LSTM (`lp=0.7` CLI and GUI default) |
| `selected_caption_transformer_224.zip` | all files -> `outputs/cap_transf/` | Task 3 delivered base Transformer (`lp=0.7`) |
| `selected_caption_transformer_wide_224.zip` | all files -> `outputs/caption_transformer_wide/` | Task 3 Wide Transformer (`configs/caption_transformer_wide.yaml`, seed 42; `best.pt`, `best.pt.sha256`, `vocab.json`; local `--run-dir` defaults to `outputs/cap_transf_wide/`). The checkpoint saves `lp=0.7`; pass `--length-penalty 0.0` for the val-picked setting |
| `spatial_{train,val,test}_224.pt` | `outputs/cache/` | Task 3 caption training and evaluation |

`SHA256SUMS.txt` in the same folder lists digests for all Drive archives, feature caches, and `tiny.pt` (+ `tiny.pt.sha256`) (`Team18_ConvNeXt_Tiny_Base_Ensemble.zip` also carries its own internal `SHA256SUMS.json`, and each caption zip includes `best.pt.sha256`). Check with `sha256sum -c` (or `Get-FileHash` on Windows) before use.

## Graphical Interface

Try the hosted demo on Hugging Face Spaces: **[AnonyBOSS1/featherlens](https://huggingface.co/spaces/AnonyBOSS1/featherlens)** (weights hosted at **[AnonyBOSS1/featherlens-weights](https://huggingface.co/AnonyBOSS1/featherlens-weights)**).

A Gradio app runs every task on one uploaded photo: species classification with a Grad-CAM overlay (ensemble or scratch CNN), colorization of the grayscale version next to the original, and image captioning. Both the **Full pipeline** and **Captioning** tabs provide an in-app **Caption model** switcher (`Wide LSTM` / `Wide Transformer`). The `Length penalty` slider starts at the chosen checkpoint's saved value, which is also the CLI default, so the GUI and `python -m src.cli predict --task caption` give the same caption for the same checkpoint. Set the slider (or pass `--length-penalty` to the CLI) to `0.0` for the val-picked setting. All inference calls the shared CLI pipeline.

```powershell
pip install -r requirements-gui.txt
python -m src.gui --device cpu          # opens http://127.0.0.1:7860
```

Defaults: `classifier/bundle.json` (+ `tiny.pt`, `base.pt`), `outputs/color_run/best.pt`, and `outputs/cap_lstm_tuned/best.pt`. When present on disk, `outputs/scratch_m2/model.pt` and `outputs/caption_transformer_wide/best.pt` are auto-discovered so a single launch enables both classifiers and both caption decoders. Pass `--bundle`, `--scratch-checkpoint`, `--color-checkpoint`, `--caption-checkpoint`, `--caption-alt-checkpoint`, `--encoder-checkpoint`, `--skip-encoder-hash`, `--prepared-dir`, `--device`, `--host`, `--port`, or `--share` to override paths or serving settings (see `python -m src.gui --help`). Any task whose weights are absent shows a short status message without breaking the other tabs, and the "Loaded models" accordion lists ready/missing checkpoints.

## Experiment Tracking

Every training path logs to a local MLflow file store inside its run directory: pretrained runs (`--tracking mlflow`, default), scratch training and both tuning searches (`<output_dir>/mlruns`, `<output_dir>/tuning/mlruns`), captioning, and colorization. Browse any of them with:

```powershell
mlflow ui --backend-store-uri outputs/classification_run/mlruns
```

For scratch-CNN training, hyperparameter tuning, and `--checkpoint` CLI commands, see [`docs/classification_training_progress.md`](docs/classification_training_progress.md#integrated-cli-2026-11-03).

## Repository Layout

```text
featherlens/
├── bin/                   # Scratch-CNN convenience wrappers (train, tune, test)
├── configs/               # YAML / JSON configs (cls.yaml, pretrained_acceptance.json, resnet50/*.yaml, caption_*.yaml)
├── docs/                  # Consolidated guides (data.md, eda.md, models.md, classification_training_progress.md)
├── notebooks/             # train_convnext.ipynb, train_caption_rnn.ipynb (Colab / Kaggle GPU training)
├── outputs/               # Ignored artifacts and local deliverables (spatial caches, checkpoints, plots)
├── preparation/           # Fixed 4,794 / 1,200 / 5,794 CUB classification split manifest
├── src/
│   ├── cli_tasks/         # Modular CLI task handlers (caption.py, colorization.py)
│   ├── data/              # Hugging Face loaders, EXIF/RGB image I/O, integrity audit, split builder, captioning, transforms
│   ├── eda/               # Exploratory data analysis and figure generation
│   ├── gui/               # Gradio interface for classification, Grad-CAM, colorization, and captioning
│   ├── models/            # Pretrained encoder adapters, scratch CNN, contracts, backbone, Transformer & LSTM caption decoders
│   ├── resnet50/          # Self-contained iNaturalist ResNet-50 train, head refit, search, eval, and Grad-CAM
│   ├── training/          # Pretrained, scratch, and caption trainers, checkpoint verification, and tuning
│   ├── evaluation/        # Ensemble inference, classification/caption metrics, BLIP benchmark, and Grad-CAM
│   ├── visualization/     # Training plots, Grad-CAM, and caption plots
│   └── cli.py             # Shared CLI entry point
├── tests/                 # Pytest suite mirroring src/
├── requirements.txt       # Pinned CPU dependencies
├── requirements-gpu.txt   # Non-torch dependencies for CUDA environments
├── requirements-gui.txt   # Optional Gradio dependency for the graphical interface
└── requirements-benchmarks.txt  # Optional zero-shot benchmark dependencies (transformers)
```

## Target Architecture

```mermaid
flowchart TD
    A["CUB images"] --> B["CNN encoder (tiny.pt)"]
    B --> C["Classification head"]
    B --> D["Colorization U-Net decoder"]
    B --> E["Caption decoders (Transformer & LSTM+Bahdanau)"]
```

## Documentation

- [`docs/data.md`](docs/data.md) — Pinned Hugging Face sources, image normalization, integrity audit, and fixed split rules
- [`docs/eda.md`](docs/eda.md) — Class distribution, geometry, color, and caption statistics across `5,994` training images
- [`docs/models.md`](docs/models.md) — ConvNeXt ensemble, iNaturalist ResNet-50, Task 2 colorization results, Task 3 captioning results, and artifacts
- [`docs/classification_training_progress.md`](docs/classification_training_progress.md) — Scratch CNN baseline, tuning log, and CLI reference
