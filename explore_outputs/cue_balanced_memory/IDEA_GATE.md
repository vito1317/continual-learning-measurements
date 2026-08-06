# Campaign I — candidate gate

Status: **candidate-only; implementation authorised after this gate.**

## Candidate

**Cue-Balanced Gaussian Replay (CBGR).** The stored rank-16 Gaussian memory is
bit-for-bit unchanged. Replay labels remain uniformly sampled over old
classes, preserving the coverage that QECM's query-routed episodes destroyed.

For the current minibatch, CBGR identifies the old class with greatest current
logit for every incoming feature. For each activated old class it retains the
strongest activating feature as a transient cue. When that old label is
sampled for replay, CBGR draws four ordinary Gaussian candidates and returns
the candidate most cosine-similar to the cue. Labels not activated by the
batch return the first ordinary draw, which has the baseline distribution.

## Frozen evaluation

- Anchor: `explore/cue-balanced-memory@d06bcb1`.
- Direct baseline: `gauss-r16`.
- Backbones: frozen R50 and ViT-B/16.
- Seeds: paired 0--9.
- Pass: final-accuracy gain at least +0.003 and two-sided paired \(p<0.01\)
  on at least one backbone.

| Criterion | Score / evidence | Status |
|---|---|---|
| Single-variable fit | 0.90; read policy only; stored state is identical | pass |
| Interface fit | 0.90; one subclass plus a transient query hook | pass |
| Patch surface | 0.30 | pass |
| Dependency drag | 0.00 | pass |
| Evaluation risk | 0.35; cue selection may overemphasize tails | pass |
| Short-run feasibility | Existing cached features and harness; one-seed smoke first | pass |
| Source support | Boundary memory is occupied; exact read policy unverified | pass with caveat |

This gate authorises a narrow candidate experiment, not a novelty or
contribution claim.

