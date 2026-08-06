# Campaign I — execution plan

## Mechanism

Let \(p_c(x)\) be the unchanged stored rank-16 Gaussian for old class \(c\).
For a new minibatch \(B\), calculate

\[
c^\star(x) = \arg\max_{c\in O} w_c^\top x
\]

over old labels \(O\). For each class observed in \(c^\star(B)\), retain the
batch feature with the greatest winning old logit as transient cue \(q_c\).
For each uniformly sampled replay label \(c\), draw
\(z_1,\ldots,z_4\sim p_c\) and return

\[
\begin{cases}
\arg\max_m \cos(z_m,q_c), & c\text{ has a cue};\\
z_1, & \text{otherwise}.
\end{cases}
\]

The cue selection is no-gradient and discarded after the batch. Replayed
features use the unchanged cross-entropy loss. The candidate count is fixed at
four; no threshold or class reweighting exists.

## Comparability

CBGR stores exactly the same tensors and bytes as `gauss-r16`, emits the same
number of replay items, and samples replay labels from the same uniform
distribution. It adds a no-gradient linear-head pass over the new minibatch
and three extra synthetic draws for labels with a cue; elapsed time is
reported separately.

## Contract

1. Verify finite samples, valid old labels, exact byte equality, and that
   unactivated labels use the first baseline draw.
2. Run one paired R50 smoke seed.
3. Run paired ten-seed R50; run ViT-B/16 unless R50 smoke is directionally
   decisive.
4. No candidate-count, similarity, activation-threshold, or selection
   hyperparameter sweep follows a failure.

