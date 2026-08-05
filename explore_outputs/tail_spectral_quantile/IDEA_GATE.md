# Campaign G — candidate gate

Status: **candidate-only; implementation authorised after this gate.**

## Frozen anchor and evaluation

- Anchor: `explore/heavy-tail-memory@20e95fb`.
- Task: split CIFAR-100 class-incremental learning over frozen R50 and
  ViT-B/16 features.
- Direct baseline: `gauss-r16`.
- Primary metric: final class-incremental accuracy over paired seeds 0--9.
- Pass rule: gain at least +0.003 and two-sided paired \(p<0.01\) on one
  backbone.

## Candidate

**Tail-Spectral Quantile Replay (TSQR).** Preserve twelve leading Gaussian
spectral directions. Within the fixed discarded rank band 16--63, choose the
four directions with greatest positive per-class excess kurtosis. Store their
directions in the four vacated rank slots and sample each coordinate from an
eight-quantile piecewise-linear sketch. The remaining residual is the
unchanged diagonal Gaussian.

The intervention tests direction-local non-Gaussianity. Campaign F rejected a
different hypothesis: one global elliptical Student-t correction for the
whole residual.

| Criterion | Score / evidence | Status |
|---|---|---|
| Single-variable fit | 0.85; changes only allocation and sampling inside class memory | pass |
| Interface fit | 0.85; one `GaussLowRank` subclass and method registration | pass |
| Patch surface | 0.35 | pass |
| Dependency drag | 0.00 | pass |
| Evaluation risk | 0.35; reallocating four principal directions may cost accuracy | pass |
| Short-run feasibility | Existing cache and harness; one-seed smoke first | pass |
| Source support | Direct repository measurements; bounded external support is weak | pass with caveat |

## Decision

The candidate clears the exploratory gate, not a novelty or contribution
claim. It is atomic and reversible. A smoke test must verify finite samples,
correct labels, storage accounting, and the unchanged baseline before any
ten-seed run.

