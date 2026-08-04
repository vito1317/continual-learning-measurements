# Research campaign D — saturation law (frozen 2026-08-05)

Candidate-only lane, branch `explore/saturation-law` (from `ae82caa`).

| field | value |
|---|---|
| current_research | commit `ae82caa` (Card A + spectral pilot closed) |
| task_family | memory-based class-IL over frozen pretrained features |
| dataset | split CIFAR-100, 10 tasks, class-IL; backbones: R18 (cached), **R50, ViT-B/16** (torchvision ImageNet weights; new one-time extractions) |
| benchmark | final ACC, paired by seed, n = 10; linear probe head (the scope §8.9 established) |
| evaluation_source | `experiments_feat.py --backbone {r18,r50,vitb16}` |
| sota_reference | on-harness per-backbone oracle; R18 anchors from campaign 1 |
| compute_budget | 2 extractions (one-time) + ≤2 sweep runs (≤10 arms total), n=10 |

## Pre-registered gates

- **D1 (the law's negative half)**: accuracy-saturation rank (smallest r with
  gap-closure ≥95%, no significant gain beyond) vs the 95%-variance spectral
  knee, per backbone. Generalises if saturation ≪ knee (≥4×) on ALL of
  {R18, R50, ViT-B/16}; fails if any backbone shows knee ≈ saturation.
- **D2 (shape hint, reported not fitted)**: is the saturation rank roughly
  constant in absolute terms (~16) as d goes 512→768→2048? n=3 backbones is
  too few to fit a predictor — candidate statistics are REPORTED as a
  consistency check only; fitting is future work (stated limitation).

## Campaign E (appended) — is the non-Gaussian residual multimodality?

Pre-registered before the 10-seed run. Campaign D found a ~0.5-pt residual on
R50/ViT that more covariance rank cannot close. Candidate explanation:
multimodal class-conditionals. Test: per-class diagonal GMM at byte parity
with rank-16 (K=8 diag ~ 16d vs rank-16 ~ 18d halves per class).

Mechanism is published (Continual GMM Distribution Modeling; arXiv:2307.04094;
multi-prototype latent replay) — this is a measurement of whether it closes
OUR measured residual, not a novelty claim.

**Bar**: gmm-k8 beats gauss-r16 by >= +0.003 (half the residual) at p<0.01,
n=10 paired, on R50 or ViT. Otherwise the residual is not multimodality.
