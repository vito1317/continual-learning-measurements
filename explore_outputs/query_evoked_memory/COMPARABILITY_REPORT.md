# Campaign H — comparability report

## Fixed

QECM and `gauss-r16` share cached features, task stream, class order, linear
head, optimizer, learning-rate schedule, epochs, batch size, total replay
examples, and paired seeds. Inference uses the same shared linear head and no
task ID.

## Changed

QECM reallocates four rank-16 Gaussian directions to four episodic features
and changes only how half of replay examples are read: from uniform synthetic
draws to current-minibatch-confusion-conditioned episodic retrieval.

## Storage and compute

QECM uses 18 feature-value slots/class, matching the baseline's leading-order
storage and saving eight scalar bytes/class. Its query read adds one
no-gradient linear-head pass over the current minibatch and cosine comparisons
against four anchors per activated old class. Stored bytes and elapsed runtime
are reported; no compute-parity claim is made.

## Statistical decision

Candidate minus baseline is computed seed by seed. A two-sided paired t-test
over ten fixed seeds and a +0.003 final-accuracy threshold jointly determine
the pass/fail decision.

