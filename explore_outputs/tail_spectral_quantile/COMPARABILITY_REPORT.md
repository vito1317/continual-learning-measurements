# Campaign G — comparability report

## Fixed components

TSQR and `gauss-r16` use identical cached features, task stream, class order,
linear head, optimizer, learning-rate schedule, epochs, batch size, replay
draw count, and paired seeds. Final class-incremental accuracy is the primary
metric.

## Changed component

Only the class-summary allocation and sampler change. TSQR uses twelve leading
Gaussian directions and four selected discarded-band directions; the latter
have empirical quantile sampling instead of Gaussian sampling. It retains
sixteen stored directions total.

## Intentional storage difference

TSQR adds exactly 64 bytes/class for its four eight-quantile sketches. The
comparison must report actual bytes and must not claim exact byte parity.

## Statistical decision

Candidate minus baseline is computed seed by seed. A two-sided paired t-test
over ten fixed seeds and a +0.003 accuracy threshold jointly determine the
pass/fail decision. No post-hoc parameter sweep follows a failure.

