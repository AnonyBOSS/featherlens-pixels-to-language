# Milestone 2 oral prep: ownership, timeline, and likely questions

Notes for the Dec 19 discussion (35% of the grade). They answer review items F6
(contribution gaps), F7 (work after the Dec 11 freeze) and F17 (stale branch). Check the
counts again on submission day with:

```bash
git shortlog -sn --no-merges --since=2026-11-27 origin/main
git log --no-merges --since=2026-11-27 --author="<name>" --format='%ad %s' --date=short origin/main
```

## Who owns what (F6)

Each person should be able to walk through their own files line by line.

| Member | M2 commits (non-merge, `main`) | Active days | Files to know cold |
| --- | ---: | --- | --- |
| AbdulrhmanWael | 16 | Dec 5–9, 13 | `src/data/colorization.py` (Lab, content mask, cached dataset), `src/models/colorization.py` (`HighResLStem`, `DecoderBlock`, `ConvNeXtColorizer`), `src/training/colorization_trainer.py`, `configs/colorization.yaml` |
| Seif-Amjad | 14 (+ review fixes on PR #30) | Dec 5–7, 13, 15 | `src/data/captioning.py` (cleaner, vocab, dataset), `src/models/caption_transformer.py`, `src/training/caption_trainer.py` (loop, greedy, beam search), `src/cli_tasks/caption.py`, `src/evaluation/caption_analysis.py` |
| YoussefHaddad05 | 14 | Dec 13 (9), 14, 16, 17 | `src/models/caption_rnn.py` (LSTM + Bahdanau), `src/evaluation/caption_metrics.py`, `src/evaluation/caption_benchmark.py` (BLIP), `src/visualization/caption_plots.py`, scratch CNN M2 recipe |
| Ahmed Hossam Abdallah | 12 | Dec 4, 17 | `src/models/contracts.py`, `src/models/backbone.py` (hooks, FP16 cache export), `src/cli_tasks/__init__.py`, CI workflow, `src/gui/`, zero-chroma baseline |
| ProviderVA | 2 | Dec 14–15 | `src/evaluation/colorization_metrics.py` (PSNR, MAE, SSIM, Lab L1, content vs full canvas), `src/visualization/colorization_plots.py` |

How to answer the gaps honestly:

- **ProviderVA (2 commits).** The two commits are large and central: the whole Task 2
  evaluation protocol and the figures. Be ready to show the content-mask logic in
  `colorization_metrics.py` and explain why padding is excluded. README and docs for
  Task 2 were written by Ahmed on Dec 17; say so rather than claim them.
- **Youssef (9 commits on Dec 13).** The LSTM, metrics and BLIP code were developed
  locally and pushed as one commit per module the same day. Expect the grader to ask
  for a live explanation of `caption_rnn.py` (attention energy, context vector,
  `init_h/init_c` from the mean token) and `caption_metrics.py` (clipped counts, brevity
  penalty, smoothing, LCS).
- **Ahmed (Dec 4 and Dec 17).** Dec 4 is the shared foundation everyone built on
  (contracts, backbone hooks, cache exporter, CLI registry, CI). Dec 17 is integration
  and the GUI.

## Timeline and the Dec 11 freeze (F7)

The plan said "no code edits after Dec 11; single frozen test run". What actually happened:

| Date | What landed | Test split touched? |
| --- | --- | --- |
| Dec 4–9 | Contracts, backbone, colorization model/training, Transformer decoder and training loop | No |
| Dec 13 | LSTM decoder, caption metrics, BLIP benchmark, caption plots (Youssef); caption predict CLI (Seif) | No |
| Dec 14 | Wide-regularised LSTM config; colorization metrics (ProviderVA) | No |
| Dec 15 | Caption checkpoint loading fix, BLEU/ROUGE in CLI (Seif); colorization figures | Caption test scored once per selected checkpoint (`k = 3`) |
| Dec 16 | Task 3 results in docs (Youssef) | Results written up, no new runs |
| Dec 17 | Scratch CNN M2 recipe and its test score; GUI; Task 2 test numbers and zero-chroma baseline | Scratch CNN and Task 2 test scored once each, after val selection |
| Dec 18 | Review fixes on PR #30 (this branch): beam search, baselines, published colorizers, Transformer sweep | Re-scoring of the same frozen checkpoints; new Transformer variants picked on val first |

What to say: the freeze slipped because the LSTM and Task 2 evaluation were late; the
rule that mattered, **pick on val, then score test once**, was kept. Every test command
needs `--allow-official-test`, and each selected checkpoint was scored on test only
after its val selection. The Dec 18 sweep follows the same order: variants and decoding
settings are picked on val, and only the pick is scored on test.

## Stale branch (F17)

`origin/feat/scratch-cnn-baseline` (ProviderVA, Oct 25, 3 commits: from-scratch residual
CNN encoder, package export, offline test) has no PR and is not merged. It is the
Milestone 1 first attempt at the scratch baseline; the delivered scratch CNN is
`src/models/scratch.py` on `main`. We keep the branch because it is ProviderVA's work
and part of the contribution history; only its owner should delete it. Say this if asked.

## Likely questions, with short answers

1. **Why white-padded fit, no hue/saturation jitter?** Aspect ratios 0.488–3.597, so
   crops lose body parts; 97.5% of captions name a colour, so colour jitter breaks targets.
2. **How was leakage prevented?** Seed-42 stratified split of official train; vocab from
   the 4,794 train images only; `--allow-official-test` guard on every test command.
3. **Why one `tiny.pt` for all tasks?** 88.89% test alone, 27.82M encoder parameters,
   cheap enough to cache; one encoder means Task 2/3 differences come from decoders.
4. **Grad-CAM.** Channel weights = spatial mean of the gradient of the class score
   w.r.t. the feature map; heat-map = ReLU of the weighted sum of maps.
5. **Grid vs random search (M1).** 8 trials each on LDA shrinkage; both 87.92% val;
   the surface is flat so both find a good value.
6. **Why Lab?** Separates lightness (given) from colour (predicted); the `L` skip stem
   restores full-resolution detail that the 4×4 stride-4 ConvNeXt stem throws away.
7. **Content vs full canvas.** Padding is up to 72.2% of the canvas and is trivially
   white, so full-canvas scores look better than the photo area really is.
8. **PSNR, MAE, SSIM; why L1 over MSE?** MSE averages plausible colours toward grey
   (sepia); L1 is the median, which keeps more saturated colour.
9. **Frozen encoder, LayerNorm, FP16 cache; teacher forcing; beam search.** The cache
   makes an epoch take ~15 s on a T4. Beam search keeps `k` live beams and a separate
   pool of finished captions, scored by `log p / length^lp`.
10. **Transformer vs LSTM.** Transformer trains in parallel over time steps and is
    faster; LSTM's additive attention gives one clean map per word.
11. **BLEU-1/4, ROUGE-L.** Clipped n-gram precision with brevity penalty against all 10
    references; smoothed so a missing 4-gram does not zero the score; ROUGE-L is the
    LCS F-score.
12. **Why BLIP scores low.** Zero-shot BLIP writes short, generic captions in a
    different style; CUB captions are long and anatomical. It is a reference, not a rival.
13. **"Your captions all look the same."** Yes: 2.74% unique at `k = 3` on test for the
    delivered Transformer (3.00% for the wide one). One fixed sentence for every image
    already gets 0.6056 BLEU-4 and 0.7134 ROUGE-L on test, more than greedy decoding
    (0.5951). Beam search beats it by about 0.08 BLEU-4, so the decoders do use the
    image, but BLEU rewards the common CUB template, which is why beam search collapses
    onto it. The nearest-neighbour caption (0.4413) is far below both.
14. **"Is the Transformer/LSTM gap real?"** Over seeds 42, 43 and 44 test BLEU-4 is
    0.6784 ± 0.0056 (wide Transformer) vs 0.6728 ± 0.0053 (LSTM). The paired bootstrap
    on the seed-42 pair gives +0.0059 (95% CI +0.0017 to +0.0101): real for those two
    checkpoints, but one seed standard deviation, and the LSTM is ahead on val. Tied.
15. **"Why lp = 0.0?"** It was picked on val; at `k = 3` the length penalty moves val
    BLEU-4 by at most 0.005, while `k = 1` vs `k = 3` is about 0.09.
16. **"Do the models invent colours?"** Rarely: about 2% of colour words are used by none
    of the 10 references. They miss about half of the colours 3+ references agree on.
