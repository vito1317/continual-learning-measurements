# Campaign G — ViT-B/16 result

Status: **FAIL on ViT-B/16; candidate-only.**

The final pre-authorised comparison uses frozen ViT-B/16 features, the
unchanged linear-head protocol, and paired seeds 0--9. The candidate is
`tsqr-r16`; the direct baseline is `gauss-r16`.

| Method | Final ACC, mean | SD | Stored bytes |
|---|---:|---:|---:|
| `gauss-r16` | 0.77273 | 0.00493 | 2,768,000 |
| `tsqr-r16` | 0.77093 | 0.00418 | 2,774,400 |

Paired candidate minus baseline: **-0.00180** ACC, SD 0.00182,
\(t=-3.1334\), two-sided \(p=0.0121\), positive in 2/10 seeds.

The candidate fails the pre-registered +0.003 and \(p<0.01\) success rule and
is directionally adverse on ViT-B/16. No tail-band, tail-rank, or
quantile-count sweep is authorised.

