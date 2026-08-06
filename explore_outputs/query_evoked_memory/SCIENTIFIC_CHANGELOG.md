# Scientific changelog — Campaign H

## 2026-08-06 — Candidate specified

After two non-Gaussian residual models failed, the campaign pivoted from
distribution fitting to memory reading. QECM fixes a dual-trace class memory:
rank-12 Gaussian coverage plus four residual-space episodes, read when the
current minibatch activates the corresponding old class.

## 2026-08-06 — Static read/write checks passed

The learner compiled under the repository virtual environment. On a synthetic
two-class, 128-dimensional problem it wrote four episodes/class, returned 128
finite replay features with valid old labels, and used exactly eight fewer
bytes/class than rank-16 Gaussian replay. This validates storage and API
invariants only; it is not a learning result.

## 2026-08-06 — End-to-end smoke pending

The next authorised action is one paired R50 seed through the unchanged
training harness.

