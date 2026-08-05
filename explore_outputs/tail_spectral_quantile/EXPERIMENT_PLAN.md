# Campaign G — execution plan

## Mechanism

For a class feature matrix centered at \(\mu\), let its eigen-directions be
\(v_j\) and variances be \(s_j\). Standard `gauss-r16` stores directions
\(j=0,\ldots,15\) and samples their coordinates as independent Gaussians.
TSQR instead stores:

\[
\{(v_j,s_j):j=0,\ldots,11\}
\quad\cup\quad
\{(v_j,s_j,q_j):j\in T_c\},
\]

where \(T_c\) contains the four largest positive-excess-kurtosis coordinates
among \(j=16,\ldots,63\), and \(q_j\) is an eight-point quantile sketch of
that centered coordinate. The stored quantiles are centered and rescaled so
their piecewise-linear inverse-CDF has zero mean and unit variance. Scaling by
\(\sqrt{s_j}\) therefore retains the covariance budget. The diagonal residual
subtracts the contribution of all sixteen stored directions.

This fixes all candidate choices: 12 leading directions, the 16--63 search
band, four tail slots, and eight equally spaced quantile levels.

## Contract

- Run a one-seed R50 smoke comparison first.
- If the smoke verifies interface and storage, run paired seeds 0--9 for R50.
- Run ViT-B/16 only if the R50 result is not a decisive directional failure;
  the outcome is still judged against the same pre-registered pass rule.
- No rank, band, sketch-size, or sampling-temperature sweep is allowed.

## Storage

The base rank-16 summary is unchanged. Four coordinates each store eight
`float16` quantiles, adding 64 bytes/class or 6,400 bytes over 100 classes.
Exact bytes are reported; no byte-parity claim is made.

