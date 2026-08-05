# Campaign F — source support

## Repository-local evidence

| Artifact | Evidence used | Strength |
|---|---|---|
| `explore_outputs/results_spectral_backbones.json` | Rank-16 saturates while R50 and ViT retain a 0.0058 and 0.0081 residual to oracle. | direct measurement |
| `explore_outputs/results_gmm_r50.json` and `results_gmm_vit.json` | Byte-matched diagonal GMM loses to rank-16 Gaussian replay. | direct measurement |
| `explore_outputs/results_residual_shape.json` | Discarded-band excess kurtosis is larger than kept-band kurtosis, especially on R50 and ViT. | direct measurement |
| `clbench/feat_learners.py` | `GaussLowRank` provides a single, stable insertion point for residual sampling. | direct code inspection |

## Bounded external lookup

Queries on 2026-08-05:

1. `continual learning feature replay Student t distribution`
2. `class incremental learning Student-t replay`
3. `heavy-tailed feature replay continual learning`
4. `"Student-t" "continual learning" replay`

The lookup returned broad feature/generative replay literature, including
Generative Feature Replay with Orthogonal Weight Modification
(arXiv:2005.03490), but no direct Student-t frozen-feature replay method.
This is a bounded negative lookup, not proof of novelty or literature
completeness. The candidate is therefore described only as potentially novel.
