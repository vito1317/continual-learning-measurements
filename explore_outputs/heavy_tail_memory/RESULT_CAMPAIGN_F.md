# Campaign F — final result

Status: **FAIL; candidate-only.**

Campaign F tested one narrow hypothesis: the residual lost by rank-16
class-conditional Gaussian feature replay is explained by a class-level,
elliptical heavy-tailed law. The intervention retained the exact
`gauss-r16` summary, learner, task stream, replay budget, and optimizer. It
changed only the diagonal residual sampler from Gaussian noise to a
covariance-preserving multivariate Student-t draw, storing one float16
degrees-of-freedom value per class.

| Frozen backbone | `gauss-r16` | `student-t-r16` | Paired delta | Two-sided p | Verdict |
|---|---:|---:|---:|---:|---|
| ResNet-50 | 0.67913 | 0.67918 | +0.00005 | 0.9794 | fail |
| ViT-B/16 | 0.77273 | 0.77310 | +0.00037 | 0.7012 | fail |

Both evaluations use the same ten paired seeds. The candidate stored 200
additional bytes in each experiment (one two-byte parameter for each of the
100 classes), which is reported explicitly. The pre-registered success rule
was a gain of at least +0.003 final accuracy with paired \(p<0.01\) on either
backbone. Neither arm is close to that threshold.

## What this rules out

Within this frozen-feature, class-incremental protocol, a *single
class-level radial heavy-tail correction* does not recover the information
lost by rank-16 Gaussian replay. This does not establish that all
non-Gaussian memory models fail. It specifically rejects the global
elliptical explanation without authorising a parameter sweep.

The next candidate, if pursued, must test a different falsifiable mechanism:
whether the residual is local to particular discarded spectral directions
rather than radial across the entire residual.

