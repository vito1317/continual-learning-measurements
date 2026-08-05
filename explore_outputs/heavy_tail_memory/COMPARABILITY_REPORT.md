# Campaign F — comparability report

## Direct baseline

`gauss-r16` is the sole direct baseline. Candidate and baseline share cached
features, class order, task boundaries, linear head, optimizer, learning-rate
schedule, epochs, replay count, batch size, and paired random seeds 0--9.

## Isolated intervention

The candidate keeps the class mean, rank-16 directions, low-rank variances,
and diagonal residual covariance of `gauss-r16`. It replaces only the
residual draw with a multivariate Student-t draw scaled to preserve the
stored covariance. One float16 degrees-of-freedom parameter per class is the
only additional state.

## Storage accounting

The 100 CIFAR-100 classes add exactly 200 bytes to the candidate. Reported
storage is therefore 7,376,000 versus 7,376,200 bytes on R50 and 2,768,000
versus 2,768,200 bytes on ViT-B/16. The comparison is not described as
byte-identical.

## Statistical contract

The effect is the per-seed final-accuracy difference between candidate and
baseline. The test is a two-sided paired t-test over ten fixed seeds. Success
requires both delta at least +0.003 and \(p<0.01\) on at least one backbone.
Both arms fail this contract.

