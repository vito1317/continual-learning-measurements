# Campaign F — R50 result

Status: **FAIL on R50; candidate-only**.

The pre-registered comparison uses frozen ResNet-50 features, the unchanged
linear-head protocol, and paired seeds 0--9. The candidate is
`student-t-r16`; the direct baseline is `gauss-r16`.

| Method | Final ACC, mean | SD | Stored bytes |
|---|---:|---:|---:|
| `gauss-r16` | 0.67913 | 0.00363 | 7,376,000 |
| `student-t-r16` | 0.67918 | 0.00720 | 7,376,200 |

Paired candidate minus baseline: **+0.00005** ACC, SD 0.00595, \(t=0.0266\),
two-sided \(p=0.9794\), positive in 6/10 seeds.

The result misses both pre-registered pass conditions: the effect is below
+0.003 ACC and is not significant at \(p<0.01\). The Student-t residual does
not improve rank-16 Gaussian replay on R50. The candidate remains untested on
ViT-B/16, which is the final pre-authorised arm; no parameter, tail-rank, or
sampling sweep is authorised.
