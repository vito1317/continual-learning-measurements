# Comparability report — explore/head-capacity campaign

## What is comparable

- All arms share: frozen cached features (`data/cifar100_r18.pt`), seed
  -deterministic task splits, epochs = 3, Adam lr 1e-3, batch 128, replay
  budget (≤128 synthetic/stored samples per step), evaluation masking, and
  paired seeds 0–9. The head is the only varied factor in Card A.
- Cross-referencing linear-head numbers reuses `results_feat.json` /
  `results_rank.json` runs (identical seeds and splits), so mlp-vs-linear
  contrasts are paired.

## Boundaries — what these numbers must NOT be compared against

- **Not comparable to published CIL numbers** (PASS, SLDA, FeCAM, FeTrIL,
  AdaGauss): different backbones/resolutions/augmentations/protocols; our
  R18@224 frozen linear-probe oracle (0.614) is far below fine-tuned SOTA on
  CIFAR-100 by design. Literature anchors are for mechanism contrast only.
- **Single backbone**: every claim is conditioned on frozen ImageNet R18
  features at 224px. Card D's cross-backbone campaign is the generalisation
  test, not yet run.
- **MLP-head arms use the same lr/epochs as linear arms** (frozen by the
  single-variable rule). A per-head tuned-lr sweep could shift MLP numbers;
  the +0.4 n.s. oracle contrast suggests limited headroom, but this is an
  untested assumption, inherited by all Card A contrasts.
- Exploratory lane: nothing here is a trusted-reproduction result or a
  novelty claim.
