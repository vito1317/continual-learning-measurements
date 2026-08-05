# Provisional next candidate — TSQR

Status: **idea only; not implemented or run**. It may enter the candidate lane
only after Campaign F's Student-t residual is closed.

## Tail-Spectral Quantile Replay (TSQR)

Rank-16 Gaussian replay spends all 16 stored directions on the leading
class-conditional covariance eigenvectors and samples every remaining
direction from a Gaussian diagonal residual. Campaign D showed that more
Gaussian rank does not close the R50/ViT residual. Campaign E ruled out
multimodality at byte parity. The residual-shape measurement instead places
excess kurtosis in the discarded eigen-directions 16--64.

TSQR holds the stored direction budget fixed at 16:

- directions 0--11 remain Gaussian eigen-directions;
- four directions are selected per class from the fixed discarded band
  16--63 by largest positive empirical excess kurtosis; they replace
  directions 12--15;
- the four retained tail directions are sampled from a fixed empirical
  quantile sketch rather than a Gaussian;
- the remaining residual uses the unchanged diagonal Gaussian covariance.

For each selected tail coordinate, the memory stores eight fixed-probability
quantiles of its standardised class-conditional projection. Replay samples a
uniform probability and linearly interpolates adjacent quantiles. The tail
band, retained counts, selection statistic, and quantile probabilities are
fixed before execution. Selection acts only at the task-boundary summary step;
the chosen directions themselves are already stored, so no direction indices
or task-time selector are needed at replay. No per-backbone selection,
sample-selection loop, or hyperparameter sweep is authorised.

## Why this is different from Campaign F

Student-t residual replay leaves the rank-16 direction allocation unchanged
and adds one global radial tail parameter. It tests whether a shared,
elliptical heavy-tail law explains the residual. TSQR tests the different
claim that the residual is direction-local: a few middle-spectrum,
non-Gaussian coordinates are worth more for replay than the final few leading
Gaussian coordinates.

## Fixed evaluation contract if promoted

- Direct baseline: unchanged `gauss-r16`.
- Dataset, tasks, cached backbones, linear head, optimiser, epochs, batch,
  replay count, and paired seeds: identical to Campaign D/F.
- Backbones: R50 and ViT-B/16 only.
- Storage: report exact bytes. Eight `float16` quantiles for four directions
  add 64 bytes per class (6,400 bytes over 100 classes), approximately 0.1\%
  of the R50 rank-16 summary. No claim of exact byte parity will be made.
- Pass criterion: at least +0.003 final ACC over `gauss-r16` on either
  backbone, paired n=10, p<0.01. Otherwise fail without a rank or quantile
  count sweep.

## Candidate gate

| Criterion | Score / evidence | Status |
|---|---|---|
| Single-variable fit | 0.85; changes only summary direction/allocation and sampler | provisional pass |
| Interface fit | 0.85; one `GaussLowRank` subclass and method registration | provisional pass |
| Patch surface | 0.30 | provisional pass |
| Dependency drag | 0.00 | provisional pass |
| Evaluation risk | 0.35; allocation trades off high-variance directions | provisional pass |
| Expected upside | moderate; targets the measured 0.5--0.8 point residual | uncertain |
| Source support | repository measurements direct; bounded web lookup found no direct match | weak external support |

The prior-art check is intentionally bounded. It found general feature replay,
condensed replay, and memory-selection methods, but no direct quantile-sketch
feature-replay match. This is not proof of novelty.
