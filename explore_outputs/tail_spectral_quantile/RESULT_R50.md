# Campaign G — R50 result

Status: **FAIL on R50; candidate-only.**

The pre-registered comparison uses frozen ResNet-50 features, the unchanged
linear-head protocol, and paired seeds 0--9. The candidate is `tsqr-r16`; the
direct baseline is `gauss-r16`.

| Method | Final ACC, mean | SD | Stored bytes |
|---|---:|---:|---:|
| `gauss-r16` | 0.67913 | 0.00363 | 7,376,000 |
| `tsqr-r16` | 0.67927 | 0.00466 | 7,382,400 |

Paired candidate minus baseline: **+0.00014** ACC, SD 0.00253,
\(t=0.1753\), two-sided \(p=0.8647\), positive in 5/10 seeds.

The R50 arm is far below the +0.003 pass threshold and not statistically
significant. It is a null result rather than a directional loss; the
pre-authorised ViT-B/16 arm is therefore required before Campaign G can close.
No candidate parameter is changed.

