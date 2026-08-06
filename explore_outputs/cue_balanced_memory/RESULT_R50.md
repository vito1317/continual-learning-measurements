# Campaign I — R50 result

Status: **FAIL on R50; candidate-only.**

The pre-registered comparison uses frozen ResNet-50 features, the unchanged
linear-head protocol, and paired seeds 0--9. `cbgr-r16` and `gauss-r16` store
exactly the same 7,376,000 bytes.

| Method | Final ACC, mean | SD |
|---|---:|---:|
| `gauss-r16` | 0.67913 | 0.00363 |
| `cbgr-r16` | 0.67833 | 0.00680 |

Paired candidate minus baseline: **-0.00080** ACC, SD 0.00494,
\(t=-0.5123\), two-sided \(p=0.6208\), positive in 6/10 seeds.

CBGR misses the +0.003 and \(p<0.01\) success rule. Its smoke gain did not
generalise; the intervention adds high cross-seed variance without a reliable
accuracy benefit. The non-significant R50 result does not count as a
directional smoke rejection, so the fixed ViT-B/16 arm proceeds unchanged.

