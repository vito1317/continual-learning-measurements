# Scientific changelog — Campaign G

## 2026-08-06 — Candidate specified

Defined TSQR after Campaign F rejected a global Student-t residual. TSQR fixes
a direction-local alternative before execution: retain twelve leading Gaussian
directions and four discarded-band directions selected per class by positive
excess kurtosis, each with an eight-quantile sketch.

## 2026-08-06 — Static sampler checks passed

The candidate implementation compiled under the repository virtual
environment. A synthetic two-class check produced finite \(4{,}096\times128\)
replay features with valid labels and verified the planned 64-byte/class
increment. A larger sampling check found the generated diagonal covariance
within normal Monte-Carlo error of the stored covariance. This validates the
sampler interface, not learning efficacy.

## 2026-08-06 — One-seed R50 smoke passed

The fixed seed-0 training path completed with `gauss-r16=0.6778` and
`tsqr-r16=0.6793` (+0.0015). This is an implementation smoke only and cannot
support a performance claim. It authorises the pre-registered ten-seed R50
arm; it does not authorise any parameter change.

## 2026-08-06 — R50 arm completed

Across paired seeds 0--9, TSQR changes R50 final accuracy by +0.00014 against
`gauss-r16` (SD 0.00253, two-sided paired \(t=0.1753\), \(p=0.8647\)). It
fails the R50 pass condition. The sign is not directionally negative, so the
pre-authorised ViT-B/16 arm remains necessary before closing Campaign G.

## 2026-08-06 — ViT-B/16 arm completed and campaign closed

Across paired seeds 0--9, TSQR changes ViT-B/16 final accuracy by -0.00180
against `gauss-r16` (SD 0.00182, two-sided paired \(t=-3.1334\),
\(p=0.0121\)). It fails the pre-registered +0.003 and \(p<0.01\) success
gate, and is directionally adverse on this backbone. Campaign G is closed:
no tail-band, tail-rank, or quantile-count sweep is authorised.

