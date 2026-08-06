# Campaign I — source support

| Evidence | What it supports |
|---|---|
| `explore_outputs/results_spectral_backbones.json` | Rank-16 Gaussian replay leaves a small R50/ViT gap to the feature oracle. |
| Campaign F and G result records | More elaborate residual distributions do not close that gap. |
| Campaign H smoke-gate result | Query-directed replay that shifts label mass is catastrophically harmful; balanced label coverage is a hard constraint. |

Bounded literature lookup found close work on feature replay, exemplar
selection, adaptive boundary memory, and support-vector replay:

- https://arxiv.org/abs/2004.09199
- https://proceedings.mlr.press/v274/harun25a.html
- https://doi.org/10.1145/3573202
- https://doi.org/10.32604/cmc.2025.071021

The candidate therefore makes no general novelty claim. Its narrow hypothesis
is that conditioning synthetic **within-class** draws on a current confusion
cue can help while exact class balance prevents the failure measured in
Campaign H.

