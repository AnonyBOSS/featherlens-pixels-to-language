# Classification Models and Evaluation

FeatherLens includes three classification tracks on the `4,794 / 1,200 / 5,794` CUB-200-2011 split:

1. **ConvNeXt-Tiny + ConvNeXt-V2 Base ensemble** (main classifier — `src/models/pretrained.py`, `src/training/`, `src/evaluation/`)
2. **iNaturalist2021 ResNet-50** (`src/resnet50/`, `configs/resnet50/`)
3. **Scratch CNN** (`62.96%` test Top-1, [details below](#scratch-cnn-6296-test-top-1)) — see also [`docs/classification_training_progress.md`](classification_training_progress.md) (`configs/cls.yaml`, `bin/{train,tune,test}`).

---

## 1. ConvNeXt Ensemble (90.30% Test Top-1)

### Supported pretrained adapters

`src/models/pretrained.py` (`ModelConfig`, `create_pretrained_model`) supports four CNN backbones (`stride=32`) with a separated `head` (dropout + 200-class linear layer) and `forward_features()` returning `{"spatial", "pooled"}`:

| Architecture | Default weights | Channels | Partial fine-tune layers | Grad-CAM target |
| --- | --- | ---: | --- | --- |
| `convnext_tiny` | `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | 768 | `encoder[6]`, `encoder[7]`, `encoder_norm` | `encoder.7` |
| `efficientnet_b3` | `EfficientNet_B3_Weights.IMAGENET1K_V1` | 1,536 | `encoder[7]`, `encoder[8]` | `encoder.8` |
| `regnet_y_3_2gf` | `RegNet_Y_3_2GF_Weights.IMAGENET1K_V2` | 1,512 | `encoder.trunk_output.block4` | `encoder.trunk_output.block4` |
| `convnextv2_base` | `timm/convnextv2_base.fcmae_ft_in22k_in1k_384` | 1,024 | `encoder.stages[3]`, `encoder_norm` | `encoder.stages.3` |

ConvNeXt-Tiny also supports `facebook/convnext_tiny.in22k_ft_in1k_384` (revision `32c741ba106f9e062174ef829354a16719c3dcac`). `convnextv2_base` is pinned to revision `bea9dc139d5981aff6ce4d6d9690086e45ad8b56` (`timm==1.0.30`, `safetensors==0.8.0`; weights carry a CC-BY-NC-4.0 license).

### Ensemble protocol and measured results

The delivered bundle (`classifier/bundle.json` with `tiny.pt`, `base.pt`, and `.sha256` sidecars) uses full-image white padding and ImageNet normalization `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)`:

- **Tiny (`tiny.pt`):** 448×448, CUDA FP16 microbatch 8 (`float32` on CPU).
- **Base (`base.pt`):** 384×384, FP32 encoder microbatch 4 + CPU FP32 Ridge head (its train-only score scale is already folded into the saved head weights — do not rescale again).
- Predictions average both components' softmax probabilities **50/50** on the original unflipped image:

| Partition | Images | Top-1 | Macro precision | Macro recall | Macro F1 | Top-5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 1,200 | 90.9167% | 91.9721% | 90.9167% | 90.6110% | 98.4167% |
| Official test | 5,794 | 90.3003% | 90.6041% | 90.3735% | 90.1246% | 98.1878% |

A separate validation-only horizontal-flip TTA check reached `91.00%` top-1 (not the default protocol; no test run was performed). `94%` was not reached.

### CLI and encoder reuse

```powershell
# Single-image prediction & Grad-CAM (use --device cuda if available)
python -m src.cli predict --bundle classifier/bundle.json --image path/to/bird.jpg --device cpu
python -m src.cli gradcam --bundle classifier/bundle.json --image path/to/bird.jpg --component tiny --output outputs/cam-tiny.png --device cpu
python -m src.cli gradcam --bundle classifier/bundle.json --image path/to/bird.jpg --component base --output outputs/cam-base.png --device cpu

# Validation / official test evaluation
python -m src.cli evaluate --bundle classifier/bundle.json --prepared-dir preparation --partition val --batch-size 8 --device cuda --output-dir outputs/validation-check
python -m src.cli evaluate --bundle classifier/bundle.json --prepared-dir preparation --partition test --allow-official-test --batch-size 8 --device cuda --output-dir outputs/test-check

# Training runner (or run notebooks/train_convnext.ipynb on Colab/Kaggle GPU)
python -m src.cli train --task classification --config configs/pretrained_acceptance.json --prepared-dir preparation --run-dir outputs/experiments/convnext-run --device cuda --tracking mlflow
```

`run_training(..., resume=True)` recovers from `latest.pt` (optimizer, scaler, scheduler, and RNG state saved per completed epoch). `initial_head` optionally loads a frozen-probe head on the same backbone and manifest before training.

Reusing one exported component for downstream feature extraction:

```python
import torch
from src.data.image_io import load_rgb
from src.evaluation.inference import load_component
from src.training.data import PreprocessingConfig

model, metadata = load_component("classifier/tiny.pt", device="cpu")
norm = metadata["preprocessing"]["normalization"]
recipe = PreprocessingConfig(
    image_size=metadata["preprocessing"]["image_size"],
    normalization=None if norm is None else (norm["mean"], norm["std"]),
)
with load_rgb({"path": "path/to/bird.jpg"}) as image:
    batch = recipe.build_transform(training=False)(image).unsqueeze(0)
with torch.no_grad():
    features = model.forward_features(batch)
# Tiny at 448 -> spatial [N, 768, 14, 14], pooled [N, 768]
# Base at 384 -> spatial [N, 1024, 12, 12], pooled [N, 1024]
```

---

## 2. iNaturalist ResNet-50 (87.54% Test Top-1)

Code lives in `src/resnet50/` with YAML configs in `configs/resnet50/` (`inaturalist.yaml` default, `imagenet.yaml`, `regularized.yaml`, `spatial.yaml`).

For iNaturalist2021 pretraining, download `inat2021_supervised_large_from_scratch.pth.tar` (from the NEWT benchmark archive) and place it at `outputs/pretrained/inat2021_supervised_large_from_scratch.pth.tar`. The runner verifies its SHA-256 against `configs/resnet50/inaturalist.yaml`:
`e845bd2512b7728c390523afc8696dafedf2675c93e9d7508a48b416cda8e8d9`.

### Workflow commands

```powershell
# 1. Batch check & 224px training (3 head epochs + up to 10 layer4+head epochs)
python -m src.resnet50.train --config configs/resnet50/inaturalist.yaml --check-batch
python -m src.resnet50.train --config configs/resnet50/inaturalist.yaml --train

# 2. Refit regularized LDA head at 320px (archived encoder SHA-256: a6ed5697a0a7555292e84ab2219848428cda7a18eb43fe9e02dff43c88eeb221)
python -m src.resnet50.head_refit --source-checkpoint <best.pt> --method discriminant --shrinkage 0.05 --image-size 320 --batch-size 16 --train-horizontal-flip --device cuda

# 3. Prediction, single/gallery Grad-CAM, and evaluation
python -m src.resnet50.model --image path/to/bird.jpg --checkpoint <model.pt> --device cpu --top-k 5
python -m src.resnet50.gradcam --image path/to/bird.jpg --checkpoint <model.pt> --output outputs/gradcam/bird.png --device cpu
python -m src.resnet50.gradcam gallery --checkpoint <model.pt> --output-dir outputs/gradcam/gallery --device cpu
python -m src.resnet50.evaluate --checkpoint <model.pt> --device cuda --output-dir outputs/resnet50_inaturalist/evaluation

# 4. Grid vs. random LDA shrinkage comparison (feature cache SHA-256: b01132aaeb6b902bc284d3dee924093b424de5a44296941509187106099263c3)
python -m src.resnet50.search --features <finetuned_features.pt> --source-checkpoint <best.pt> --output-dir outputs/resnet50_inaturalist/search_rerun --trials 8 --seed 42
```

### Measured 320px checkpoint results and LDA shrinkage search

| Split | Images | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 4,794 | 98.06% | 98.17% | 98.06% | 98.06% |
| Validation | 1,200 | 87.92% | 89.61% | 87.92% | 87.91% |
| Official test | 5,794 | 87.54% | 88.29% | 87.65% | 87.62% |

Note: these are saved single-seed checkpoint scores where overfitting remains, validation was repeatedly reused during head exploration, and earlier test scores were inspected.

The grid vs. random search study tuned LDA shrinkage in `[0.03, 0.95]` (`8` trials each, seed `42`, frozen 320px original-view features only, 2 CPU threads):

| Method | Trials | Best shrinkage | Val accuracy | Val macro F1 | Fit + score time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grid | 8 | 0.049147 | 87.9167% | 87.8934% | 12.80s |
| Random | 8 | 0.435032 | 87.9167% | 87.8052% | 11.87s |

---

## Scratch CNN (62.96% Test Top-1)

`ScratchClassifier` (`src/models/scratch.py`, `2,875,368` parameters, `relu`, `head_dropout=0.4`) trained strictly from random Kaiming initialization with no pretraining (`configs/cls.yaml`, `src/training/scratch_trainer.py`, `HybridBirdTrainTransform`).

### Measured results: M1 Baseline vs. M2 Regularized Upgrade

| Variant | Split | Images | Top-1 | Macro precision | Macro recall | Macro F1 | Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1 Baseline** (150 ep, Adam) | Validation | 1,200 | 50.67% | 54.47% | 50.67% | 50.43% | 2.1535 |
| **M1 Baseline** (150 ep, Adam) | Official test | 5,794 | 47.15% | 47.87% | 47.29% | 46.88% | 2.1505 |
| **M2 Regularized** (ep 283 `RAW`) | Train | 4,794 | 100.00% | 100.00% | 100.00% | 100.00% | 0.1156 |
| **M2 Regularized** (ep 283 `RAW`) | Validation | 1,200 | **64.08%** | 66.64% | 64.08% | 63.66% | 1.7392 |
| **M2 Regularized** (ep 283 `RAW`) | Official test | 5,794 | **62.96%** | 63.51% | 63.17% | **62.82%** | 1.7409 |

- **Exact M2 measurements (epoch `283` `RAW`):** validation `64.0833%` (`769/1,200`) Top-1 / `63.6635%` Macro-F1 / `1.7392` loss (`+13.42 pp` over M1 `50.6667%`); official test `62.9617%` (`3,648/5,794`) Top-1 / `63.5095%` Macro-P / `63.1721%` Macro-R / `62.8232%` Macro-F1 / `1.7409` loss (`+15.81 pp` Top-1 and `+15.94 pp` Macro-F1 over M1 `47.1522%` / `46.8816%`).
- **M2 Regularized Recipe (`configs/cls.yaml`):** `300` epochs, SGD + Nesterov (`lr=0.05`, `momentum=0.9`, `weight_decay=0.0005` decoupled from BatchNorm and bias parameters), `label_smoothing=0.1`, `10`-epoch linear warmup + cosine decay (`min_lr_ratio=0.0002`), `HybridBirdTrainTransform` (`RandomResizedCrop`/affine/flip/color jitter/random erasing), Mixup (`alpha=0.4`) + CutMix (`alpha=1.0`) at `p=0.8`, EMA (`decay=0.995`) tracked alongside raw weights, and a `20`-epoch clean cooldown (`strong=False`, Mixup/CutMix disabled).
- **How the recipe was chosen:** the `tuning:` grid in `configs/cls.yaml` (Adam/SGD/Adagrad at `lr` 0.001/0.0003, 2 epochs per trial) is the Milestone 1 grid-vs-random study; it does not contain this recipe. The M2 recipe was set by hand from standard small-data CNN practice and checked on validation only. The best epoch was picked on validation over both the raw and the EMA weights of every epoch (600 candidates), which is mildly optimistic for the validation number; the single official test run (62.96%) is the unbiased figure.
- **Verified artifact:** `model.pt` SHA-256 `f8216c2e4ad5e3b55c4c32076ac528648af6f8fdf1ef49685afa408f3ec87edd`.

---

## 3. Task 2: Image Colorization

The Task 2 model (`ConvNeXtColorizer`) pairs the frozen `tiny.pt` ConvNeXt-Tiny backbone (`encoder[1,3,5,7]` multi-scale maps `s1`–`s4` at 224×224) with a full-resolution `L` skip stem and a 5-stage bilinear + GroupNorm/GELU U-Net decoder predicting scaled CIE `Lab` chrominance `(a*, b*) / 128` in `(-1, 1)`. It has `36,763,266` parameters, of which `8,944,674` are trained (the encoder stays frozen).

**Ablations (picked on validation, `1,200` images).** The plan's two Task 2 ablations, loss type and encoder freezing, were all trained with the same recipe and scored with the same code. The frozen L1 run is best on every metric, so it is the selected checkpoint:

| Run | Loss | Encoder | Best epoch | Content PSNR ↑ | Content SSIM ↑ | Content MAE ↓ | Lab L1 ↓ | Full PSNR ↑ | Full MAE ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `color_l1_frozen` (selected) | L1 | frozen | 15 | **24.66** | **0.9351** | **11.45** | **0.0660** | **25.91** | **8.76** |
| `color_l1_partial` | L1 | `encoder[6,7]` fine-tuned | 23 | 24.61 | 0.9346 | 11.62 | 0.0668 | 25.88 | 8.81 |
| `color_mse_frozen` | MSE | frozen | 17 | 24.52 | 0.9329 | 11.62 | 0.0669 | 25.73 | 9.10 |

L1 beats MSE (+0.14 dB content PSNR, 0.0025 lower full-canvas Lab L1): MSE pulls uncertain feathers toward the average colour, which is the expected sepia effect. Fine-tuning the last two encoder stages does not help (−0.05 dB) and would stop `tiny.pt` from being shared with Task 3, so the encoder stays frozen.

**Official test (`5,794` images), scored once after selection.** "Content" covers the photo area only; "full" is the whole padded 224×224 canvas, whose white padding is easy and lifts every score:

| Model | Params (trainable) | Content PSNR ↑ | Content SSIM ↑ | Content MAE (0–255) ↓ | Content Lab L1 ↓ | Full PSNR ↑ | Full MAE ↓ | Full Lab L1 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ConvNeXtColorizer` (frozen `tiny.pt`, L1, epoch 15) | 36,763,266 (8,944,674) | **24.54 dB** | **0.9341** | **11.55** | **0.0668** | **25.86 dB** | **8.70** | **0.0506** |
| `Zero-Chroma (ab=0)` baseline | 0 | 22.80 dB | 0.9256 | 14.94 | 0.0884 | 24.14 dB | 11.05 | 0.0654 |
| Zhang et al. ECCV16 (released weights) | 32,236,011 | 21.72 dB | 0.9145 | 15.40 | 0.0886 | 23.03 dB | 11.61 | 0.0674 |
| Zhang et al. SIGGRAPH17 (released weights, no user hints) | 34,187,027 | 23.87 dB | 0.9288 | 12.20 | 0.0695 | 25.21 dB | 9.09 | 0.0519 |

Validation shows the same order (content PSNR: ours 24.66, SIGGRAPH17 23.88, zero-chroma 22.94, ECCV16 21.69 dB).

**Why these metrics.** PSNR and MAE measure per-pixel color error in RGB (higher PSNR and lower MAE are better), SSIM measures whether local structure and contrast survive the round trip through `Lab`, and Lab L1 is the error on the two chroma channels the model actually predicts.

**Benchmark.** The zero-chroma baseline returns the grayscale input unchanged (`ab = 0`), so it already gets lightness exactly right; the gap between it and the model is the color the model adds. The published colorizers of Zhang et al. (`src/evaluation/published_colorizers.py`) are re-implemented layer for layer and load the authors' released weights with a strict state-dict check (ECCV16 `colorization_release_v2-9b330a0b.pth`, SIGGRAPH17 `siggraph17-df00044c.pth`). As in the authors' demo, `L` is resized to 256×256, colorized in float32, and the predicted `ab` is resized back and paired with the original `L`; rows, padding mask and metric code are exactly the ones used for our checkpoint. ECCV16 lands below the grayscale floor on PSNR: it was trained with a classification loss to produce vivid colours, and a vivid wrong colour costs more pixel error than no colour. SIGGRAPH17, run without user hints, is the strongest outside reference (+1.07 dB over zero-chroma on test). Our model, trained on CUB itself with about a quarter of its trainable parameters (8.9M vs 34.2M; SIGGRAPH17 was trained on ImageNet), beats it on every metric: +0.67 dB content PSNR, +0.0053 SSIM, 0.65 lower MAE, 0.0027 lower Lab L1, and +0.65 dB on the full canvas. Reproduce the benchmark rows with:

```powershell
python -m src.evaluation.colorization_metrics --baseline zero-chroma --prepared-dir preparation --split test --allow-official-test --device cuda --output-dir outputs/bench_zero --no-save-images
python -m src.evaluation.colorization_metrics --baseline eccv16 --prepared-dir preparation --split test --allow-official-test --device cuda --output-dir outputs/bench_eccv16 --no-save-images
python -m src.evaluation.colorization_metrics --baseline siggraph17 --prepared-dir preparation --split test --allow-official-test --device cuda --output-dir outputs/bench_siggraph17 --no-save-images
```

All rows above come from `notebooks/kaggle_colorization_benchmark.ipynb` (one T4 run, ~22 minutes).

---

## 4. Task 3: Image Captioning

### Shared protocol, encoder cache, and vocabulary

- **Frozen visual encoder:** ConvNeXt-Tiny (`classifier/tiny.pt`, SHA-256 `98731eaf05477d5b928bb78d8e8e627c5b7c094e6c60ecde8c2c7351cc00409d`) using deterministic 224×224 white-padded `fit` geometry and ImageNet normalization (`encoder[7]` tokens `[B, 49, 768]`, exported as FP16 caches; decoders apply `LayerNorm(768)` before projection).
- **Train-only vocabulary:** `1,976` tokens (`SPECIAL_TOKENS = (<pad>, <bos>, <eos>, <unk>)`, `min_freq = 2`, `TOKENIZER_VERSION = 1`, `max_len = 36`), built strictly on the `4,794` training split (`47,940` captions).
- **Shared training & decoding (`configs/caption_*.yaml`):** AdamW (`batch_size = 128`, `warmup_epochs = 1.0`, `grad_clip = 1.0`, CUDA FP16 AMP, `seed = 42`), `beam_size = 3`, `length_penalty = 0.7`, `no_repeat_ngram = 3`. The delivered checkpoints below were scored with these settings; the extended ablation sweep ([below](#extended-ablation-and-baseline-sweep)) swept `k` and `lp` on val and picked `k = 3, lp = 0.0` for both decoders.

### Decoders and validation convergence

| Model | Config | Trainable params | Key architecture & regularization | Epochs (best / completed) | Best val loss | Stop reason |
| --- | --- | ---: | --- | ---: | ---: | --- |
| **Transformer, base** (`CaptionTransformerDecoder`, delivered) | `configs/caption_transformer.yaml` | `3,883,448` | 3 layers, 8 heads, `d_model=256`, `ffn=1024`, `dropout=0.25`, `max_grid=14`, tied embeddings, `lr=0.0003`, `wd=0.01`, `ls=0.10`, `patience=5` | `25 / 30` | `1.8252` | `early_stopping` |
| **Transformer, wide** (picked in the wide-decoder sweep) | `configs/caption_transformer_wide.yaml` | `8,182,712` | 3 layers, 8 heads, `d_model=384`, `ffn=1536`, `dropout=0.30`, tied embeddings, `lr=0.0003`, `wd=0.02`, `ls=0.05`, `patience=5` | `18 / 23` | `1.7993` | `early_stopping` |
| **Wide LSTM (Regularized)** (`CaptionLSTMDecoder`) | `configs/caption_lstm_tuned.yaml` | `4,914,104` | `cell_type="lstm"`, `d_model=384`, `hidden_size=512`, `attention_dim=384`, `dropout=0.50`, tied embeddings, `lr=0.0002`, `wd=0.05`, `ls=0.05`, `patience=6` | `19 / 25` | `1.9317` | `early_stopping` |
| **Zero-Shot BLIP** | `Salesforce/blip-image-captioning-base` | External | Zero-shot pretrained ViT + text decoder (`num_beams=3`, `max_new_tokens=36`) | — | — | — |

### Beam search (`k=3`, `length_penalty=0.7`) across `val` (`1,200`) and official `test` (`5,794`)

| Split | Images | Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | BP | Avg len | Unique % | Vocab used |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 1,200 | Transformer (`k=3`) | 0.9247 | 0.8393 | 0.7531 | 0.6737 | 0.7523 | 1.0000 | 12.03 | 8.25% | 45 |
| Validation | 1,200 | Wide LSTM (Reg, `k=3`) | 0.9261 | 0.8494 | 0.7687 | 0.6919 | 0.7615 | 1.0000 | 12.04 | 10.17% | 49 |
| Official test | 5,794 | Transformer (`k=3`) | 0.9247 | 0.8402 | 0.7560 | 0.6775 | 0.7526 | 1.0000 | 12.02 | 2.74% | 52 |
| Official test | 5,794 | Wide LSTM (Reg, `k=3`) | 0.9207 | 0.8400 | 0.7581 | 0.6801 | 0.7539 | 1.0000 | 12.03 | 3.31% | 60 |
| Official test | 5,794 | Zero-Shot BLIP (`k=3`) | 0.4315 | 0.2542 | 0.1488 | 0.0749 | 0.3295 | 0.7156 | 8.10 | 25.11% | 324 |

### Greedy (`k=1`, `no_repeat_ngram=3`) comparison

| Split | Images | Model | BLEU-1 | BLEU-4 | ROUGE-L | Avg len | Unique % |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 1,200 | Transformer (`k=1`) | 0.8978 | 0.5430 | 0.6412 | 13.27 | 41.17% |
| Validation | 1,200 | Wide LSTM (Reg, `k=1`) | 0.9170 | 0.5902 | 0.6786 | 12.90 | 37.00% |
| Official test | 5,794 | Transformer (`k=1`) | 0.9047 | 0.5438 | 0.6398 | 13.31 | 25.13% |
| Official test | 5,794 | Wide LSTM (Reg, `k=1`) | 0.9200 | 0.5913 | 0.6764 | 12.85 | 21.16% |

- **Integrity & metric cross-check:** All `5,794` official test predictions align in identical `source_row` order across Transformer, Wide LSTM, and BLIP with **`0` `<unk>` tokens** emitted by any model. Cross-checking our pure-Python `evaluate_captions` (`BLEU-1..4`) against `nltk.translate.bleu_score.corpus_bleu` yields **`0.0` discrepancy** on both learned decoders.

### Extended Ablation and Baseline Sweep

`notebooks/kaggle_transformer_caption.ipynb` and `notebooks/kaggle_caption_extras.ipynb` ran the extended Task 3 ablations, multi-seed checks, and trivial baselines on a T4 GPU (about 2 h 35 min total). Every config, checkpoint and decoding setting was picked on val only; the test split was scored for reporting, more than once (see [below](#evaluation-protocol-and-test-split-use)). Unique % and Vocab used come from `evaluate_captions`.

**Delivered checkpoint verification.** Re-scoring the delivered Drive checkpoints with the pooled beam search reproduces the saved Drive metrics at `k = 3, lp = 0.7` (for example Transformer test BLEU-4 0.6775, LSTM test 0.6801), so the primary tables above stand. The only difference is greedy LSTM test Unique % (21.19% reproduced vs 21.16% saved, BLEU-4 0.5912 vs 0.5913): about two captions out of 5,794, which fits FP16 decoding on a different GPU. Greedy decoding does not use the beam code at all.

**Transformer sweep.** Seed 42, picked by unsmoothed val loss, the same budget the LSTM ablation had:

| Config | Params | Best val loss | Best / run epochs | Stop |
| --- | ---: | ---: | ---: | --- |
| `caption_transformer.yaml` | 3,883,448 | 1.8249 (sweep; delivered: 1.8252) | 25 / 30 | early stopping |
| **`caption_transformer_wide.yaml`** (picked) | 8,182,712 | **1.7993** | 18 / 23 | early stopping |
| `caption_transformer_wide_reg.yaml` | 8,182,712 | 1.8476 | 29 / 30 | completed |
| `caption_transformer_wide_reg_ls000.yaml` | 8,182,712 | 1.8512 | 29 / 30 | completed |

**Decoding sweep on val.** `k ∈ {1, 3, 5}` × `lp ∈ {0.0, 0.7, 1.0, 1.3}`, picked by val BLEU-4. Best length penalty for each beam width:

| Model | `k=1` | `k=3` | `k=5` | Picked |
| --- | ---: | ---: | ---: | --- |
| Wide Transformer (seed 42) | 0.6029 | **0.6942** | 0.6936 | `k=3, lp=0.0` |
| Wide LSTM (reg, retrained seed 42) | 0.6007 | **0.6971** | 0.6937 | `k=3, lp=0.0` |

Length penalty barely matters (at `k = 3` the Transformer goes from 0.6942 at `lp = 0.0` to 0.6892 at `lp = 1.3`); beam width matters a lot.

**Official test, picked settings (`k = 3, lp = 0.0`), with the trivial baselines:**

| Model | Params | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | Avg len | Unique % | Vocab used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide Transformer, seed 42 | 8,182,712 | 0.9219 | 0.8421 | 0.7620 | **0.6862** | **0.7571** | 12.00 | 3.00% | 51 |
| Wide LSTM (reg), retrained seed 42¹ | 4,914,104 | 0.9205 | 0.8403 | 0.7586 | 0.6803 | 0.7527 | 12.00 | 3.76% | 58 |
| Wide Transformer, greedy (`k=1`) | 8,182,712 | 0.9006 | 0.7956 | 0.6922 | 0.5951 | 0.6812 | 12.82 | 16.79% | 90 |
| Constant: best train caption on val | 0 | 0.8987 | — | — | 0.6056 | 0.7134 | 12.00 | 0.02% | 11 |
| Constant: most frequent train caption | 0 | 0.8743 | — | — | 0.5756 | 0.7028 | 12.00 | 0.02% | 11 |
| Nearest train neighbour (frozen features) | 0 | 0.8831 | — | — | 0.4413 | 0.6056 | — | 38.47% | 404 |
| Zero-shot BLIP | External | 0.4315 | 0.2542 | 0.1488 | 0.0749 | 0.3295 | 8.10 | 25.11% | 324 |

¹ The sweep retrained the Wide LSTM config (seeds 42–44) so both decoders went through the same protocol. This seed-42 checkpoint (`9552d902…`) is not the delivered Drive checkpoint (`9ba0870a…`, 0.6801 BLEU-4 at `lp = 0.7`). Single-checkpoint rows are shown here for detail; the headline numbers are the 3-seed means under "Seeds and significance".

The constant baselines write one sentence for every image ("this bird has wings that are black and has a white belly" is the best one on val). Both decoders beat it by about 0.08 BLEU-4 and 0.04 ROUGE-L, so they do use the image, but greedy decoding does **not** beat it. On CUB, BLEU and ROUGE-L reward the common template, which is also why beam search collapses onto a few sentences:

| Test predictions | Unique % | Vocab used | Top-1 caption share | Top-10 share |
| --- | ---: | ---: | ---: | ---: |
| Wide LSTM, `k=3, lp=0.0` | 3.76% | 58 | 19.6% | 67.8% |
| Wide LSTM, `k=1` | 23.06% | 86 | 12.8% | 35.6% |
| Nearest neighbour | 38.47% | 404 | 2.2% | 7.7% |
| Human captions (one per image) | 99.17% | — | — | — |

(The Transformer rows of this report were lost to a file-name clash in the analysis tool, fixed in `caption_analysis.py`; its Unique % is in the test table above.)

**Seeds and significance.** Seeds 42, 43 and 44 at `k = 3, lp = 0.0`, mean ± population standard deviation:

| Model | Val BLEU-4 | Test BLEU-4 | Test ROUGE-L |
| --- | ---: | ---: | ---: |
| Wide Transformer | 0.6866 ± 0.0056 | 0.6784 ± 0.0056 | 0.7526 ± 0.0032 |
| Wide LSTM (reg) | 0.6901 ± 0.0062 | 0.6728 ± 0.0053 | 0.7491 ± 0.0026 |

A paired bootstrap over test images (1,000 resamples, seed-42 checkpoints) gives Transformer − LSTM = +0.0059 BLEU-4 (95% CI +0.0017 to +0.0101) and +0.0044 ROUGE-L (+0.0017 to +0.0073). That gap is real for those two checkpoints but is about one seed standard deviation, and on val the LSTM is ahead. **The two decoders are tied.** Seed 42 is the best Transformer seed, so its 0.6862 overstates the typical run; report the mean.

**Vocabulary `min_freq`** (extras notebook, wide Transformer, seed 42, val, `k=3, lp=0.7`): 1 → 0.6931, 2 → 0.6921, 3 → 0.6804, 5 → 0.6973 BLEU-4 (vocab 3,641 / 1,976 / 1,482 / 1,137). There is no monotonic trend and each point is a single seed (seed spread alone is 0.0056), so `min_freq = 2` stays.

**Colour hallucination** (`python -m src.evaluation.caption_analysis colours`): a colour word in a caption that none of the 10 references for that image uses.

| Test predictions | Hallucinated % of colour mentions | Images with one % | Recall of colours ≥3 references agree on |
| --- | ---: | ---: | ---: |
| Wide Transformer, `k=3` | 2.00% | 3.73% | 54.27% |
| Wide Transformer, `k=1` | 2.02% | 3.71% | 53.98% |
| Delivered Transformer, `k=3` | 1.82% | 3.38% | 54.71% |
| Delivered LSTM, `k=3` | 2.07% | 3.87% | 54.45% |
| Zero-shot BLIP | 5.56% | 1.78% | 9.61% |

Our decoders rarely name a wrong colour, but they name only about half of the colours the annotators agree on, which matches the template collapse above. BLIP hardly mentions colour at all. Colour recall is the clearest sign that the decoders read the image and are not only filling the template: a constant caption names the same two colours for every bird, while ours recall 54% of the consensus colours against BLIP's 9.6%.

Reproduce one row of the test table. By default the evaluate CLI and the GUI use the checkpoint's saved decoding settings (`lp = 0.7` for every checkpoint here), so pass the val-picked length penalty explicitly, either with `--length-penalty` or through the sweep command:

```powershell
# Unpack selected_caption_transformer_wide_224.zip -> outputs/caption_transformer_wide/ (local training via configs/caption_transformer_wide.yaml writes outputs/cap_transf_wide/best.pt)
python -m src.cli evaluate --task caption --checkpoint outputs/caption_transformer_wide/best.pt --prepared-dir preparation --partition test --allow-official-test --beam-size 3 --length-penalty 0.0
python -m src.evaluation.caption_analysis sweep --checkpoint outputs/caption_transformer_wide/best.pt --partition test --allow-official-test --prepared-dir preparation --beam-sizes 3 --length-penalties 0.0 --output-dir outputs/test_transformer
python -m src.evaluation.caption_analysis baselines --partitions val test --allow-official-test --prepared-dir preparation
```

### Evaluation protocol and test-split use

All selection used val only: configs and checkpoints by val loss, `k`, `lp` and `min_freq` by val BLEU-4, and the Task 2 loss and freezing by val content PSNR. Every test command needs `--allow-official-test`. The test split was still scored more than once, and the plan's "single frozen test run after Dec 11" did not hold:

- **Dec 15–16:** the delivered Transformer and LSTM checkpoints, at `k = 1` and `k = 3`.
- **Dec 17:** the scratch CNN and the Task 2 colorizer, once each after val selection. The selected colorizer was scored again on Dec 18 next to the published baselines (same checkpoint).
- **Dec 18:** the same delivered caption checkpoints again with the fixed beam search (identical scores). The Transformer width sweep was set up after the Dec 16 test numbers were known, although its pick was made on val loss.
- **Dec 18:** the picked settings for both decoders, plus `k = 1, 5` at the picked `lp` and seeds 43 and 44. These were for reporting only; nothing was chosen from them.
- **Dec 18:** the ECCV16 and SIGGRAPH17 colorization baselines on val and test. SIGGRAPH17's hint mask was corrected to the authors' zero mask after its first run (17.9 dB content PSNR, from a −0.5 mask), and it was scored again (23.87 dB on test).

Code kept changing after the Dec 11 freeze (Dec 13–18), mostly the LSTM decoder, the evaluation tools, the beam-search fix, the extended sweeps and the GUI.

### Task 3 CLI commands and Google Drive artifacts

```powershell
# Train from cached 224px spatial features
python -m src.cli train --task caption --config configs/caption_transformer.yaml --prepared-dir preparation --run-dir outputs/cap_transf --device cuda
python -m src.cli train --task caption --config configs/caption_lstm_tuned.yaml --prepared-dir preparation --run-dir outputs/cap_lstm_tuned --device cuda

# Evaluate (requires spatial_{split}_224.pt + best.pt.sha256) and run zero-shot BLIP benchmark
python -m src.cli evaluate --task caption --checkpoint outputs/cap_lstm_tuned/best.pt --prepared-dir preparation --partition test --allow-official-test --beam-size 3 --device cuda
python -m src.evaluation.caption_benchmark --prepared-dir preparation --partition test --allow-official-test --batch-size 32 --num-beams 3 --device cuda --output-dir outputs/cap_lstm_tuned/blip_test

# Single-image captioning (requires classifier/tiny.pt + classifier/tiny.pt.sha256)
python -m src.cli predict --task caption --checkpoint outputs/cap_lstm_tuned/best.pt --image path/to/bird.jpg --beam-size 3 --device cpu
```

Note on older LSTM checkpoints (saved with `run_config: None`): `python -m src.cli evaluate` / `predict` reconstructs the exact tuned architecture from `payload["decoder"]["config"]` stored in `best.pt` while loading shared `data` and `decoding` defaults from `configs/caption_lstm.yaml`.

| Artifact | Purpose | Verified SHA-256 |
| --- | --- | --- |
| `Team18_ConvNeXt_Tiny_Base_Ensemble.zip` | Task 1 ConvNeXt-Tiny + ConvNeXt-V2 Base ensemble archive | `4917d39d7f350f10381e9e0ff9cdd3e8561cdf84a2d849db3f7ca7787e1b55c5` |
| `classifier/bundle.json` | Task 1 ensemble manifest (inside ensemble zip; requires `.sha256` sidecar) | `216def13eef7b59fc4cea75a82f20089d71bceece8ebcd7bd0d3c780e1f9e94c` |
| `classifier/base.pt` | Fine-tuned / Ridge-head ConvNeXt-V2 Base ensemble component (requires `.sha256` sidecar) | `fe85dc8adc5c65ab07823ea5be20dce0d354ae659deb32ffa4b32239a831e070` |
| `classifier/tiny.pt` | Shared ConvNeXt-Tiny encoder (`predict`, colorization, ensemble; requires `.sha256` sidecar) | `98731eaf05477d5b928bb78d8e8e627c5b7c094e6c60ecde8c2c7351cc00409d` |
| `selected_scratch_resnet_224.zip` | Archived M2 Scratch CNN (`selected_scratch_resnet_224/model.pt` SHA-256 `f8216c2e...`) | `d401b1a210a28db9066760de901b7363c666ed8a71d7533d1f6475dc91e20c3d` |
| `selected_resnet50_320.zip` | Archived iNaturalist2021 ResNet-50 320px comparison (`selected_resnet50_320/model.pt`) | `94a7bfd291661ec4264fef18e3111188c6c497b1dd49bf675ee62f377518e553` |
| `selected_resnet50_320/model.pt` | iNaturalist2021 ResNet-50 320px LDA checkpoint | `fcb1e22360fb802da312b9075797d5ada8f8250f975769b1cba3b48211f185c8` |
| `Task2_Colorization_Weights_For_Loay.zip` | Task 2 colorization archive (`color_l1_frozen`, `color_l1_partial`, `color_mse_frozen`) | `3aac78fecf320b7d626100376335f8f28e19782b6cdb5c2726b698ecb4fbf5d5` |
| `color_l1_frozen/best.pt` | Selected Task 2 colorization checkpoint (`outputs/color_run/best.pt`) | `4ece8e218940becb8361fbf2bc5ac1b4e791ec301ae0c9170c9ab7108238ef12` |
| `selected_caption_lstm_224.zip` | Archived delivered Wide LSTM (Reg) + BLIP test + plots | `ae006077eca0420c0a81f3a89f36deb40acd26ea651b62e1fc2a912431a90aca` |
| `selected_caption_transformer_224.zip` | Archived delivered Transformer checkpoint + val/test evals | `d378af19fae98e3d09945ee2504af2c4c691f267cc82ff0d6f61f2406df67bd5` |
| `selected_caption_transformer_wide_224.zip` | Wide Transformer sweep archive (`best.pt`, `best.pt.sha256`, `vocab.json` -> `outputs/caption_transformer_wide/`) | `1c19629b8b655d83fec2a891469f67bdab69ab7ccb10a02c0d8737f60000ae9b` |
| `selected_caption_transformer_wide_224.zip` -> `best.pt` | Wide Transformer, wide-decoder sweep, seed 42 (ep 18; `outputs/caption_transformer_wide/best.pt`, requires `best.pt.sha256` sidecar) | `48cf995d688f2e92c4ecdd1be679552102efe733d35762a6f4f26a4628849898` |
| Wide LSTM (Reg) sweep reproduction | Kaggle sweep reproduction of the `4.91M` Wide LSTM config (seed 42, ep 19; Drive delivers `selected_caption_lstm_224.zip`, `9ba0870a...`) | `9552d902a9e4ab752f248c1d5c6dd2d309607c91c5ff69980bc4ec178a8930ff` |
| `selected_caption_lstm_224.zip` -> `best.pt` | Delivered Wide LSTM (Reg) checkpoint at archive root (`outputs/cap_lstm_tuned/best.pt`, ep 19; requires `.sha256` sidecar) | `9ba0870a1274666956025ebf8301dfb26faa7c1576beb3e8451569915961115d` |
| `selected_caption_transformer_224.zip` -> `best.pt` | Delivered Transformer checkpoint at archive root (`outputs/cap_transf/best.pt`, ep 25; requires `.sha256` sidecar) | `8eabeec73f801c1fc0edda77b7dee29a077b785d4ff1d3d63d415316a9f5d863` |
| `vocab.json` | Shared 1,976-token train-only vocabulary | `b1b29e739dd97ec20053cc4a081dbf3d465677c43cfd60a339c2f1027f30bf84` |
| `outputs/cache/spatial_train_224.pt` | Cached FP16 `[4794, 49, 768]` train tokens | `4b827a2c59c9926ffb103f6cd0d4b85e356ec26158a574fc7f730e5b1aa90592` |
| `outputs/cache/spatial_val_224.pt` | Cached FP16 `[1200, 49, 768]` val tokens | `c74b0483bda3c6c4f0e381cf5eb296718fec3b766be6df0a035ea0c536844c36` |
| `outputs/cache/spatial_test_224.pt` | Cached FP16 `[5794, 49, 768]` test tokens | `4627ef49ec3b163a2ee8ae5ad88700d8c96c08a9bb16ffc15033fc96989ec2c6` |
