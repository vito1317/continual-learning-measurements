# Scientific changelog — Campaign F

## 2026-08-06 — Candidate frozen

Defined `student-t-r16` as a one-variable replacement of the diagonal
Gaussian residual sampler in `gauss-r16`. The model stores one float16
degrees-of-freedom parameter per class and scales each Student-t draw so that
the residual covariance remains unchanged.

## 2026-08-06 — R50 arm completed

On paired seeds 0--9, the candidate changed final accuracy by +0.00005
against `gauss-r16` (two-sided paired \(p=0.9794\)). The result failed the
pre-registered +0.003 and \(p<0.01\) gate.

## 2026-08-06 — ViT-B/16 arm completed and campaign closed

On paired seeds 0--9, the candidate changed final accuracy by +0.00037
against `gauss-r16` (two-sided paired \(p=0.7012\)). Campaign F is therefore
closed as a negative result. No follow-up parameter sweep is permitted by the
campaign contract.
