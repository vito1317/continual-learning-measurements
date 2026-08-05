# Campaign F — ViT-B/16 result

Status: **FAIL on ViT-B/16; candidate-only**.

The final pre-authorised comparison uses frozen ViT-B/16 features, the
unchanged linear-head protocol, and paired seeds 0--9. The candidate is
`student-t-r16`; the direct baseline is `gauss-r16`.

| Method | Final ACC, mean | Stored bytes |
|---|---:|---:|
| `gauss-r16` | 0.77273 | 2,768,000 |
| `student-t-r16` | 0.77310 | 2,768,200 |

Paired candidate minus baseline: **+0.00037** ACC, SD 0.00295, \(t=0.3962\),
two-sided \(p=0.7012\), positive in 4/10 seeds.

The result misses both pre-registered pass conditions: the effect is below
+0.003 ACC and is not significant at \(p<0.01\). No degree-of-freedom,
tail-rank, sampling-temperature, or other follow-up sweep is authorised.

