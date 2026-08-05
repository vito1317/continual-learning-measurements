# Campaign F — candidate gate

Status: **PROCEED, candidate-only**. This record replaces the unavailable
orchestrator stage: its `repo-intake-and-plan` dependency is not installed, so
the automated workflow stopped before any implementation or training.

## Frozen anchor and comparison

- Anchor: `ce8b92e0366c068352f891f8bac0333c74b9fce5`.
- Workspace: branch `explore/heavy-tail-memory`.
- Dataset: frozen-feature split CIFAR-100, 10 class-incremental tasks.
- Evaluation: final ACC after task 10, paired seeds 0--9.
- Direct baseline: `gauss-r16`, not a retuned or altered baseline.
- Backbones: R50 and ViT-B/16, the two backbones with an unclosed
  Gaussian-family residual.

## Candidate

**Student-t residual rank-16 replay.** Retain the existing rank-16 Gaussian
mean and covariance parameters. Replace only its diagonal residual draw with a
covariance-preserving multivariate Student-t draw. Fit one degrees-of-freedom
scalar per class from the class's discarded-band excess kurtosis. This adds two
bytes per class in `float16`; all sampling, head training, class masking,
epochs, replay count, and seed pairing remain unchanged.

The mechanism is a candidate hypothesis, not a novelty or state-of-the-art
claim. A bounded search on 2026-08-05 for Student-t feature replay in
continual/class-incremental learning returned generic feature and generative
replay work but no direct match. Absence from that lookup is weak evidence only.

## Evidence and gates

| Gate | Value | Status |
|---|---:|---|
| Baseline distance to frozen on-harness oracle | R50: 0.0058; ViT: 0.0081 ACC | proceed |
| Single-variable fit | 0.95 | pass |
| Interface fit (`GaussLowRank` subclass) | 0.95 | pass |
| Patch surface | 0.20 | pass |
| Dependency drag | 0.00 | pass |
| Evaluation risk | 0.20 | pass |
| Short-run feasibility | cached features and existing harness | pass |

The local evidence is stronger than the bounded source lookup:

- Campaign D showed that rank beyond 16 does not close the R50/ViT residual.
- Campaign E showed that a byte-matched diagonal GMM loses to rank-16 replay;
  multimodality is not the explanation.
- The residual-shape probe found excess kurtosis peaking in the discarded
  16--64 band (R50 0.669; ViT-B/16 0.822).

## Pre-registered decision

Run exactly one candidate on R50 and ViT-B/16. The candidate passes only if it
improves final ACC by at least **+0.003** over paired `gauss-r16` on either
backbone with **p < 0.01**. Otherwise it is recorded as FAIL; no degrees-of-
freedom, tail-rank, or sampling-temperature sweep follows.

