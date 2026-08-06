# Campaign H — source support

## Direct repository evidence

| Evidence | What it supports |
|---|---|
| `explore_outputs/results_spectral_backbones.json` | Low-rank Gaussian replay leaves small R50/ViT gaps even when extra Gaussian rank is used. |
| `explore_outputs/results_gmm_r50.json`, `results_gmm_vit.json` | Replacing correlation structure with diagonal mixture capacity loses strongly. |
| Campaign F and G result records | Neither global nor direction-local heavy-tail residual sampling recovers the gap. |
| `REPORT.md` §8.11 | Inter-class structure remains the untested residual explanation in the original measurement campaign. |

## Bounded literature contrast

- Generative Feature Replay establishes feature-level replay as prior art:
  https://arxiv.org/abs/2004.09199
- GRASP shows that memory selection policies for online rehearsal are an active
  established area: https://proceedings.mlr.press/v274/harun25a.html
- Support-vector-guided replay is a close boundary-memory neighbour:
  https://doi.org/10.32604/cmc.2025.071021
- Adaptive memory updates for difficult decision boundaries are also prior
  art: https://doi.org/10.1145/3573202

These sources prevent a broad novelty claim for “boundary replay.” QECM's
specific dual-trace, current-query read rule has not been established as
novel by this bounded lookup and is treated only as a research candidate.

