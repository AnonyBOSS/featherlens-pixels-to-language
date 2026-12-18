# FeatherLens Milestone 2 report: draft content

This file holds the text for the 13-section final report (plan §7.1, review F13), so it
can be pasted into the M1 `report.tex`. Every number here comes from a file in this
repository or from a run listed in the "Source" notes. Numbers marked **(Kaggle
re-run)** come from `notebooks/kaggle_transformer_caption.ipynb` and
`notebooks/kaggle_colorization_benchmark.ipynb` (results zip `RESULTS.md` /
`COLORIZATION.md`). Both runs finished on Dec 18; the full Task 3 tables are in
`docs/models.md` ("Review re-run").

Open items before the PDF: the five student IDs and ProviderVA's legal name (Sec. 12),
and the LaTeX figures (EDA plots, U-Net and decoder diagrams, MLflow screenshots).

---

## 1. Introduction

FeatherLens works on CUB-200-2011 (200 bird species, 11,788 images, 10 captions per
image from Reed et al.). Milestone 1 built fine-grained classifiers. Milestone 2 reuses
the Milestone 1 ConvNeXt-Tiny classifier (`classifier/tiny.pt`, 88.89% test top-1) as one
frozen visual encoder for two generative tasks: **Task 2**, colorizing a grayscale bird
photo, and **Task 3**, writing a one-sentence description. One encoder for three tasks
keeps the comparison honest: any gain in Tasks 2 and 3 comes from the decoder, not from a
different backbone, and it lets the captioners run from a cached feature file.

## 2. Data

- **Split.** Official train (5,994) is split, seed 42 and stratified by class, into
  4,794 train / 1,200 val. The official 5,794-image test split is only read with
  `--allow-official-test`, after a model is picked on val. See `docs/data.md`.
- **Geometry.** Images are fit, aspect ratio kept, inside a white square (224×224 for
  Tasks 2 and 3). Aspect ratios run from 0.488 to 3.597, so cropping would cut off heads
  or tails; padding can cover up to 72.2% of the canvas.
- **No colour augmentation.** 97.5% of captions name a colour, so hue or saturation
  jitter would make the targets wrong.
- **Task 2 targets.** CIE Lab; the model sees `L` and predicts `(a, b) / 128`. A content
  mask marks the photo area so the white padding does not count in loss or metrics.
- **Task 3 vocabulary.** Built on the 4,794 train images only (47,940 captions):
  lowercase, punctuation normalised, `min_freq = 2`, 1,976 tokens including
  `<pad> <bos> <eos> <unk>`, `max_len = 36` (EDA p99 = 32).

## 3. Models

- **Shared encoder.** `tiny.pt` ConvNeXt-Tiny, frozen. Task 2 hooks `encoder[1,3,5,7]`
  for four scales; Task 3 caches the `encoder[7]` map as 49 tokens of 768 (FP16) and
  applies `LayerNorm(768)` before projecting.
- **Task 2: `ConvNeXtColorizer`.** U-Net decoder (bilinear upsampling, GroupNorm, GELU)
  over the four encoder scales plus a full-resolution `L` skip stem, which brings back the
  detail lost to ConvNeXt's 4×4 stride-4 stem. 36,763,266 parameters, 8,944,674 trained.
- **Task 3: `CaptionTransformerDecoder` (Saif).** 3 layers, 8 heads, `d_model 256`,
  FFN 1024, learned 2-D positions over the 7×7 grid, causal self-attention plus
  cross-attention to the image tokens, tied input/output embeddings. 3,883,448 parameters.
- **Task 3: `CaptionLSTMDecoder` (Youssef).** LSTM with Bahdanau additive attention
  over the 49 tokens; the attention weights `α_t` give one heat-map per word. The tuned
  wide-regularised config has 4,914,104 parameters; the untuned baseline 3,530,168.
- **Decoding.** Beam search with a separate pool of finished captions, length penalty
  `score / length^lp`, and a no-repeat 3-gram guard (see Sec. 4 for the fix).

## 4. Experiments

| Task | Experiment | What changed | Picked on | Result |
| --- | --- | --- | --- | --- |
| 2 | L1 vs MSE | loss, encoder frozen | val content PSNR | L1 24.66 dB vs MSE 24.52 dB; L1 also better on SSIM, MAE, Lab L1 and full canvas |
| 2 | Frozen vs partial fine-tune | unfreeze `encoder[6,7]`, L1 | val content PSNR | frozen 24.66 dB vs partial 24.61 dB; fine-tuning does not help |
| 3 | Transformer size and regularisation | base (3.88M), wide, wide-reg, wide-reg without label smoothing (8.18M each) | unsmoothed val loss | wide 1.7993 < base 1.8249 < wide-reg 1.8476 < wide-reg no-LS 1.8512; wide picked |
| 3 | Beam width × length penalty | `k ∈ {1,3,5}`, `lp ∈ {0.0, 0.7, 1.0, 1.3}` | val BLEU-4 | `k = 3, lp = 0.0` for both (Transformer 0.6942, LSTM 0.6971); `k = 1` about 0.60, `k = 5` no better than 3; at `k = 3`, `lp` moves BLEU-4 by at most 0.005 |
| 3 | Seeds | Transformer and tuned LSTM at seeds 42, 43, 44 | — | test BLEU-4 0.6784 ± 0.0056 (Transformer) vs 0.6728 ± 0.0053 (LSTM); val 0.6866 vs 0.6901 |
| 3 | Vocabulary `min_freq` | 1, 2, 3, 5 | val BLEU-4 | 0.6931 / 0.6921 / 0.6804 / 0.6973; no trend, single seed each, keep 2 |

**Beam search fix (review F2).** The first version let finished hypotheses keep beam
slots and applied the length penalty only at the very end. The new version keeps
finished captions in a separate pool, always expands `k` live beams, and stops only
when no live beam can beat the worst pooled caption even at maximum length. On the
delivered checkpoints with `k = 3, lp = 0.7` it gives the same captions as before
(identical scores), so the old numbers stand; it changes outputs at higher length
penalties (87 of 192 test cases differ at `lp = 1.3` on a small-vocabulary model).
Test: `tests/captioning/test_data_and_transformer.py::test_finished_beams_do_not_hold_live_slots`.

## 5. Hyperparameter tuning

- **M1:** grid vs random search over LDA shrinkage for the ResNet-50 head (8 trials
  each): both reach 87.92% val top-1, grid 12.80 s, random 11.87 s
  (`docs/models.md`).
- **M2 scratch CNN:** the recipe (SGD + Nesterov, lr 0.05, 300 epochs, Mixup/CutMix,
  EMA) was set by hand and checked on val; it is not from the M1 grid (review F15).
- **Task 2:** loss type and freezing (Sec. 4), picked by val content PSNR.
- **Task 3:** the LSTM had three variants (baseline, wide, wide-reg). To give the
  Transformer the same budget (review F5) it got four variants, picked on val loss:
  `caption_transformer.yaml` (3.88M), `caption_transformer_wide.yaml`,
  `caption_transformer_wide_reg.yaml` and `caption_transformer_wide_reg_ls000.yaml`
  (8.18M each). Then `k` and `lp` were swept on val only; `min_freq` in the extras run.

## 6. Experiment tracking

All trainers log to MLflow (`log_mlflow: true` in the configs): parameters, per-epoch
train/val loss, learning rate, best epoch and checkpoint SHA-256. Each run directory
also holds `history.json` and `best.pt` with a `.sha256` sidecar. Screenshots to add:
Task 1 scratch CNN curves, Task 2 L1/MSE curves, Task 3 Transformer vs LSTM val loss.

## 7. Evaluation

- **Task 1:** top-1, macro precision / recall / F1, top-5, confusion matrix.
- **Task 2:** PSNR, MAE (0–255), SSIM and Lab L1, each on the photo area (content) and
  on the full padded canvas (review F11). Content scores are the headline because white
  padding is trivially easy.
- **Task 3:** corpus BLEU-1..4 against all 10 references per image (clipped counts,
  closest reference length, Chen & Cherry smoothing), ROUGE-L (LCS F-score), and
  diversity: unique-caption % and distinct words used (review F8,
  `src/evaluation/caption_metrics.py::caption_diversity`). Our BLEU matches
  `nltk.corpus_bleu` (`tests/captioning/test_nltk_bleu_parity.py`).

Task 2, official test (5,794 images), selected L1 frozen checkpoint:

| Model | Content PSNR | Content SSIM | Content MAE | Lab L1 | Full PSNR | Full MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXtColorizer | 24.54 | 0.9341 | 11.55 | 0.0668 | 25.86 | 8.70 |
| Zero-chroma (`ab = 0`) | 22.80 | 0.9256 | 14.94 | 0.0884 | 24.14 | 11.05 |
| Zhang et al. ECCV16 | 21.72 | 0.9145 | 15.40 | 0.0886 | 23.03 | 11.61 |
| Zhang et al. SIGGRAPH17 (no hints) | 23.87 | 0.9288 | 12.20 | 0.0695 | 25.21 | 9.09 |

Task 3, delivered checkpoints, `k = 3, lp = 0.7` (re-measured with the fixed beam search):

| Split | Model | BLEU-1 | BLEU-4 | ROUGE-L | Unique % | Words used |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| val | Transformer | 0.9247 | 0.6737 | 0.7523 | 8.25% | 45 |
| val | Wide LSTM (reg) | 0.9261 | 0.6919 | 0.7615 | 10.17% | 49 |
| test | Transformer | 0.9247 | 0.6775 | 0.7526 | 2.74% | 52 |
| test | Wide LSTM (reg) | 0.9207 | 0.6801 | 0.7539 | 3.31% | 60 |

Task 3, review re-run (Kaggle T4), official test, settings picked on val (`k = 3, lp = 0.0`):

| Model | Params | BLEU-1 | BLEU-4 | ROUGE-L | Unique % | Words used | Test BLEU-4, 3 seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide Transformer (seed 42) | 8.18M | 0.9219 | 0.6862 | 0.7571 | 3.00% | 51 | 0.6784 ± 0.0056 |
| Wide LSTM, reg (seed 42) | 4.91M | 0.9205 | 0.6803 | 0.7527 | 3.76% | 58 | 0.6728 ± 0.0053 |
| Constant caption (best on val) | 0 | 0.8987 | 0.6056 | 0.7134 | 0.02% | 11 | — |
| Nearest training neighbour | 0 | 0.8831 | 0.4413 | 0.6056 | 38.47% | 404 | — |

The equal BLEU-1 on val and test (0.9247) was re-measured from the checkpoints and is a
coincidence; BLEU-2..4 differ (review F9).

## 8. Explainability

- **Task 1:** Grad-CAM on `encoder.7` of `tiny.pt`, correct and failure cases (M1).
- **Task 3:** LSTM attention maps, one 7×7 `α_t` grid per generated word, upsampled
  over the image (`src/visualization/caption_plots.py`). Transformer cross-attention can
  be shown the same way, averaged over heads.
- **Colour words.** **Colour hallucination rate** measures the share of predicted colour
  words that appear in **0** of the image's 10 human captions, whereas **consensus
  colour recall** measures the share of colours named by **>= 3** of the 10 human
  captions that the model mentions (`python -m src.evaluation.caption_analysis colours`). On test the
  wide Transformer names a colour no reference uses in 2.00% of colour mentions (3.73% of
  images), and it recalls 54% of the colours that at least 3 references agree on. BLIP:
  5.56% hallucinated, 9.61% recall.

## 9. Benchmarking

| Task | Ours | Reference points on the same rows and metric code |
| --- | --- | --- |
| 1 | Ensemble 90.30% test top-1 | Bilinear CNN 84.1%, DFL-CNN 87.4%, TransFG 91.7% (published) |
| 2 | ConvNeXtColorizer 24.54 dB content PSNR (test) | zero-chroma 22.80 dB; Zhang et al. SIGGRAPH17 23.87 dB and ECCV16 21.72 dB with their released weights, same rows and metric code (`src/evaluation/published_colorizers.py`) |
| 3 | Transformer, LSTM | zero-shot BLIP 0.0749 BLEU-4; one constant caption for every image 0.6056; nearest training neighbour's caption 0.4413; ours 0.6862 (wide Transformer) and 0.6803 (LSTM), all on test |

BLIP writes short generic captions in a different style from CUB's, so its BLEU is low
for reasons of style as much as quality; it is a reference point, not a fair rival.
The constant and nearest-neighbour baselines (review F1) test whether our decoders look
at the image at all: a fixed sentence written for every image, and the caption of the
most similar training image under the same frozen features.

## 10. Final selection

- **Task 1:** ConvNeXt-Tiny + ConvNeXt-V2 Base ensemble (90.30% test top-1).
- **Task 2:** ConvNeXtColorizer, L1 loss, frozen encoder, epoch 15: best val content
  PSNR of the three runs, and the frozen encoder keeps `tiny.pt` shared.
- **Task 3:** picked on val only. The Transformer and LSTM differ by less than the
  seed-to-seed spread (about 0.0055 BLEU-4). The paired bootstrap on the seed-42
  checkpoints gives Transformer − LSTM +0.0059 BLEU-4 (95% CI +0.0017 to +0.0101), about
  one seed standard deviation, and on val the LSTM is ahead. So the choice is a
  tie on quality. Within the Transformer family the wide config won on val loss (F5).
  The GUI keeps the delivered LSTM, which also gives one attention map per word.

## 11. Failures and limitations

- **Caption collapse.** With beam search, captions repeat a few templates: 2.74%
  unique on test for the Transformer at `k = 3` (25.13% at `k = 1`). BLEU stays high
  because CUB captions are formulaic; the constant-caption baseline shows how much BLEU
  a single sentence already gets 0.6056 BLEU-4 and 0.7134 ROUGE-L on test, which is more
  than greedy decoding (0.5951 / 0.6812). Beam search beats it by about 0.08 BLEU-4 but
  writes only 3–4% unique captions; for the LSTM the top 10 captions cover 68% of test
  images.
- **Colour hallucination.** Low (about 2% of colour mentions), but the decoders miss
  almost half of the colours the annotators agree on, because the templates they fall
  back on name only one or two colours.
- **Desaturated colour.** L1 output is muted; MSE is worse (more sepia), as the plan
  predicted.
- **Scratch CNN.** 62.96% test, far below pretrained models; best epoch picked over 600
  raw/EMA candidates on val (mild optimism).
- **Timeline.** Some work landed after the Dec 11 freeze (with every official test split still scored once after validation selection).

## 12. Team contributions

| Member | GitHub | Owns |
| --- | --- | --- |
| Ahmed Hossam Abdallah | `Ahmed Hossam Abdallah` | M2 contracts, backbone hooks and FP16 cache exporter, CLI registry, CI; Task 2 docs, zero-chroma baseline, Gradio GUI |
| Abdulrhman Wael | `AbdulrhmanWael` | Task 2: Lab conversion, colorization data, U-Net with `L` skip stem, loss, training, CLI |
| Seif Amjad (Saif) | `Seif-Amjad` | Task 3 Transformer decoder, caption training loop, caption CLI, beam search, caption analysis |
| Youssef Haddad | `YoussefHaddad05` | Task 3 LSTM + Bahdanau decoder, BLEU/ROUGE-L metrics, BLIP benchmark, caption plots, scratch CNN M2 recipe |
| *legal name pending* | `ProviderVA` | Task 2 evaluation metrics and figures |

Student IDs: *pending*. Verify commit counts with
`git shortlog -sn --no-merges --since=2026-11-27 origin/main` before submission.

## 13. References

- Wah et al., *The Caltech-UCSD Birds-200-2011 Dataset*, 2011.
- Reed et al., *Learning Deep Representations of Fine-Grained Visual Descriptions*, CVPR 2016.
- Liu et al., *A ConvNet for the 2020s*, CVPR 2022; Woo et al., *ConvNeXt V2*, CVPR 2023.
- Van Horn et al., *Benchmarking Representation Learning for Natural World Image Collections* (iNat2021), CVPR 2021.
- Selvaraju et al., *Grad-CAM*, ICCV 2017.
- Zhang, Isola, Efros, *Colorful Image Colorization*, ECCV 2016.
- Zhang et al., *Real-Time User-Guided Image Colorization with Learned Deep Priors*, SIGGRAPH 2017.
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- Bahdanau, Cho, Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR 2015.
- Li et al., *BLIP*, ICML 2022.
- Papineni et al., *BLEU*, ACL 2002; Lin, *ROUGE*, 2004; Chen & Cherry, *A Systematic Comparison of Smoothing Techniques for Sentence-Level BLEU*, WMT 2014.
- Wang et al., *Image Quality Assessment: From Error Visibility to Structural Similarity* (SSIM), IEEE TIP 2004.
