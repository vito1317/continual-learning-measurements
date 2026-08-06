# Campaign H — candidate gate

Status: **candidate-only; implementation authorised after this gate.**

## Candidate

**Query-Evoked Complementary Memory (QECM).** Each old class has two traces:

1. a rank-12 Gaussian semantic trace (mean, diagonal residual, and leading
   covariance directions); and
2. four `float16` episodic feature anchors selected by farthest-first coverage
   in the semantic trace's residual subspace.

For every current minibatch, QECM first finds the old class with the greatest
current logit for each incoming feature. It replays the nearest stored episode
from those activated old classes for half the replay batch, while the other
half remains class-uniform Gaussian replay. There is no task ID at inference;
the query only operates during memory replay.

## Frozen evaluation

- Anchor: `explore/query-evoked-memory@d06bcb1`.
- Direct baseline: `gauss-r16`.
- Backbones: frozen R50 and ViT-B/16.
- Seeds: paired 0--9.
- Pass: final-accuracy gain at least +0.003 and two-sided paired \(p<0.01\)
  on at least one backbone.

| Criterion | Score / evidence | Status |
|---|---|---|
| Single-variable fit | 0.70; one integrated dual-trace write/read mechanism | pass |
| Interface fit | 0.80; one learner subclass and method registration | pass |
| Patch surface | 0.45 | pass |
| Dependency drag | 0.00 | pass |
| Evaluation risk | 0.45; targeting a subset of old classes may reduce coverage | pass |
| Short-run feasibility | Existing cached features and harness; one-seed smoke first | pass |
| Source support | Direct residual evidence; close boundary-memory prior art | pass with caveat |

The gate authorises a falsifiable candidate, not a novelty or contribution
claim.

