# Campaign G — final result

Status: **FAIL; candidate-only.**

Campaign G tested whether the residual left by rank-16 Gaussian replay is
local to a few discarded spectral coordinates. `tsqr-r16` retained twelve
leading Gaussian directions and replaced the final four rank slots with four
per-class, heavy-tailed directions from the fixed rank-16--63 band. Each of
those coordinates used an eight-quantile sketch; all other components of the
learner were unchanged.

| Frozen backbone | `gauss-r16` | `tsqr-r16` | Paired delta | Two-sided p | Verdict |
|---|---:|---:|---:|---:|---|
| ResNet-50 | 0.67913 | 0.67927 | +0.00014 | 0.8647 | fail |
| ViT-B/16 | 0.77273 | 0.77093 | -0.00180 | 0.0121 | fail |

Both evaluations use the same ten paired seeds. TSQR adds exactly 6,400 bytes
over 100 classes: 7,382,400 versus 7,376,000 bytes on R50 and 2,774,400
versus 2,768,000 bytes on ViT-B/16.

## What this rules out

Within this frozen-feature protocol, exchanging four leading Gaussian spectral
directions for four empirical-quantile, heavy-tailed discarded directions
does not improve rank-16 replay. This rejects the specified direction-local
allocation rule; it does not prove that no non-Gaussian memory model can
improve the frontier.

The campaign's strict success criterion was +0.003 final accuracy and paired
\(p<0.01\) on either backbone. Neither arm approaches it. The ViT result is
also directionally negative, but its \(p=0.0121\) does not cross the
pre-registered 0.01 threshold. Campaign G is closed without a parameter
sweep.

