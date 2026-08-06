# Scientific changelog — Campaign I

## 2026-08-06 — Candidate specified

QECM's smoke failure established that query-conditioned memory must retain
class-balanced coverage. CBGR fixes that constraint: it changes no stored
state and no replay label frequencies, only the synthetic draw selected inside
currently activated old classes.

## 2026-08-06 — Static read checks passed

The learner compiled under the repository virtual environment. A synthetic
two-class, 128-dimensional test verified finite replay features, valid old
labels, byte equality with rank-16 Gaussian replay, and a stronger invariant:
with an identical random seed, every unactivated old label receives exactly
the first baseline Gaussian draw. This validates the class-balance-preserving
read path, not learning efficacy.

## 2026-08-06 — End-to-end smoke pending

The next authorised action is one paired R50 seed through the unchanged
training harness.

## 2026-08-06 — One-seed R50 smoke passed

The fixed seed-0 full training path returned `gauss-r16=0.6778` and
`cbgr-r16=0.6837` (+0.0059) at identical 7,376,000-byte storage. This is an
implementation smoke rather than a statistical result. It authorises the
fixed paired ten-seed R50 arm and no modification to the candidate.

