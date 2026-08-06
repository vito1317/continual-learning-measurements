# Campaign G — source support

| Evidence | What it supports | Strength |
|---|---|---|
| `explore_outputs/results_spectral_backbones.json` | Rank-16 Gaussian replay leaves a small R50/ViT residual after extra rank fails to close it. | direct measurement |
| `explore_outputs/results_gmm_r50.json` and `results_gmm_vit.json` | A byte-near diagonal GMM does not improve on rank-16. | direct measurement |
| `explore_outputs/results_residual_shape.json` | Excess kurtosis is larger in the discarded rank 16--79 band than in the kept rank-0--15 band. | direct measurement |
| `explore_outputs/heavy_tail_memory/RESULT_CAMPAIGN_F.md` | A global class-level Student-t residual correction fails on both R50 and ViT-B/16. | direct measurement |
| `RESULT_CAMPAIGN_G.md` | The specified direction-local quantile allocation fails on R50 and is directionally adverse on ViT-B/16. | direct measurement |

The causal step is a candidate hypothesis: if the residual is local to a
small number of discarded coordinates, a quantile sketch of those coordinates
may help. Existing evidence does not establish that premise, and no novelty
claim is made. The bounded search terms in `research_campaign_G.json` remain
weak support until directly contrasted with primary literature.
