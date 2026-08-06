# Campaign I — ViT-B/16 result

Status: **does not pass the pre-registered gate; candidate-only.**

The final pre-authorised comparison uses frozen ViT-B/16 features, the
unchanged linear-head protocol, and paired seeds 0--9. Both methods store
exactly 2,768,000 bytes.

| Method | Final ACC, mean | SD |
|---|---:|---:|
| `gauss-r16` | 0.77273 | 0.00493 |
| `cbgr-r16` | 0.77422 | 0.00429 |

Paired candidate minus baseline: **+0.00149** ACC, SD 0.00204,
\(t=2.3117\), two-sided \(p=0.0461\), positive in 7/10 seeds.

The direction is positive, but the effect is below the +0.003 accuracy bar
and the p-value is above the campaign's strict \(p<0.01\) threshold. It is
therefore an interesting but insufficient candidate signal, not a positive
algorithm result.

The observed terminal durations averaged about 27 s for `gauss-r16` and 127 s
for `cbgr-r16` per seed. The methods are byte-equal, but CBGR is not
compute-equal.

