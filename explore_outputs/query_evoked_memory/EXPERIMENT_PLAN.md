# Campaign H — execution plan

## Fixed memory budget

`gauss-r16` stores mean and diagonal residual (two feature vectors) plus
sixteen `float16` covariance directions. QECM stores the same mean/diagonal
state, twelve directions, and four raw `float16` feature anchors:

\[
2d + 12d + 4d = 18d
\]

feature-value slots per class. QECM is eight bytes/class smaller because it
does not need four eigenvalue scalars. Exact byte counts are reported.

## Write

At a class's task boundary, fit the rank-12 Gaussian trace. Project all class
features into its orthogonal residual. Write four real features by starting
with the residual point closest to zero and then applying greedy farthest-first
selection. This creates an episodic trace that complements, rather than
duplicates, the semantic trace.

## Read

For incoming feature \(x\), let \(O\) be old labels present in memory and
\[
c^\star(x)=\arg\max_{c\in O} w_c^\top x .
\]

QECM retrieves the stored episode of class \(c^\star(x)\) with greatest cosine
similarity to \(x\). The first half of each replay batch is these
query-evoked episodes; the second half is uniformly class-balanced rank-12
Gaussian replay. The query selection is detached from gradients; selected
episodes are replayed through the unchanged cross-entropy loss.

## Contract

1. Verify finite samples, valid old labels, read/write proportions, and byte
   accounting in a synthetic unit smoke.
2. Run one paired R50 seed to validate the full training path.
3. Run paired ten-seed R50. If it is not directionally decisive, run paired
   ten-seed ViT-B/16.
4. Do not sweep anchor count, mixture ratio, residual metric, or selection
   rule after an outcome.

