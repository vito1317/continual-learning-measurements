# Memory-mechanism pivot — structured ideation

## Observed constraints

1. Distributional feature memory works strongly, but rank-16 Gaussian replay
   leaves a 0.58-point R50 and 0.81-point ViT-B/16 gap to the full feature
   oracle.
2. More Gaussian rank, diagonal mixtures, a global Student-t residual, and a
   direction-local quantile residual do not close that gap.
3. The remaining untested mechanism in the campaign record is how memory is
   **read in response to inter-class interference**, rather than what
   marginal distribution each class stores.
4. Pixel condensation failed because the representation moves. The present
   frozen-feature regime avoids that drift and permits durable feature
   episodes.

## Candidate inventory

| Candidate | Core memory mechanism | Decision |
|---|---|---|
| Demand-routed spectral budget | Give more rank to classes with a high estimated memory need. | Park: requires a trustworthy demand signal that has not been measured. |
| Static boundary coreset | Replace Gaussian directions with samples selected near current boundaries. | Reject: close to support-vector and adaptive exemplar literature; future classes are unknown when writing. |
| Pairwise margin graph | Store class-pair margin constraints and replay them directly. | Park: \(O(C^2)\) memory and changes the loss surface rather than the memory read. |
| Query-evoked complementary memory (QECM) | Maintain a distributional semantic trace plus a small residual episodic trace; retrieve episodes only for old classes that the current minibatch activates. | **Select:** tests the unmeasured read-policy hypothesis with a fixed byte budget. |
| Online autoencoder hybrid | Compress a residual episode through a learned decoder. | Park: introduces a moving decoder and repeats the drift failure mode. |

## Selected two-sentence pitch

Class-incremental replay usually reads old memory uniformly, even though a
new minibatch only interferes with a small set of old decision regions.
QECM stores a compact distributional trace for coverage and a few
complementary real feature episodes per class, then recalls episodes from the
old classes currently activated by the incoming batch.

## Strongest objection

Boundary-focused rehearsal and exemplar selection are established research
directions, so QECM may be a recombination rather than a novel mechanism.
The campaign therefore treats it as a candidate-only test. Its specific
claim is limited: query-conditioned **reading** of a dual frozen-feature
memory improves byte-matched rank-16 Gaussian replay under the stated
protocol.

