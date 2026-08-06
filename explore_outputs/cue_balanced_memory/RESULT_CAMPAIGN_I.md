# Campaign I — final result

Status: **FAIL under the pre-registered criterion; candidate-only.**

Campaign I tested whether memory can be made more useful by changing its
read operation while keeping its stored rank-16 Gaussian summary and uniform
old-class replay distribution exactly unchanged. CBGR uses the current
minibatch only as a transient cue to select among four synthetic draws from an
already selected old label.

| Frozen backbone | `gauss-r16` | `cbgr-r16` | Paired delta | Two-sided p | Verdict |
|---|---:|---:|---:|---:|---|
| ResNet-50 | 0.67913 | 0.67833 | -0.00080 | 0.6208 | fail |
| ViT-B/16 | 0.77273 | 0.77422 | +0.00149 | 0.0461 | fail gate |

Storage is exactly equal on both backbones: 7,376,000 bytes on R50 and
2,768,000 bytes on ViT-B/16. The observed runtime cost is material: CBGR
averaged about 128 s versus 40 s per R50 seed, and 127 s versus 27 s per ViT
seed.

## What this establishes

Class-balanced cue-conditioned replay avoids QECM's catastrophic coverage
failure and produces a small directionally positive ViT signal. It does not
produce the pre-registered effect size or significance required to call an
algorithmic improvement, and it is negative on R50. The study therefore
rejects this fixed four-candidate cosine-read rule without a post-hoc sweep.

The result is evidence about a boundary: preserving label balance is necessary
for query-conditioned memory reads, but it is not sufficient to reliably
improve a strong rank-16 Gaussian memory.

