# Algorithm-attempt ledger

This project tested **15 candidate mechanisms** that were proposed or materially
modified during the search for a new continual-learning algorithm.  A
``candidate mechanism'' is counted once at the level of a distinct intervention
and failure hypothesis: hyperparameter points, random seeds, and rank values
are not counted as separate methods.

The list deliberately excludes known methods used only as calibration or
diagnostics (EWC, ER, DER++, diagonal/low-rank Gaussian replay, and GMM
replay).  Those experiments are important results, but they are not claims to
a new algorithm.

| # | Candidate mechanism | Outcome | Why it failed or stopped |
|---:|---|---|---|
| 1 | **REC** (Residual-Entropy Consolidation) | Stopped at novelty gate | Its ridged log-det Schur-complement objective is already present in CorInfoMax.  Its proposed nats budget was also miscalibrated. |
| 2 | **CLASP** (Contention-Limited Allocation of Plasticity) | Stopped at novelty/feasibility gate | Its core per-neuron plasticity control duplicates prior work; its release rule increased the learning rate of contested, old-knowledge units. |
| 3 | **TARC** (Tangential Anchor Retraction) | Mechanistically rejected | It removes only displacement in the current Jacobian null space.  Measured forgetting is governed by row-space displacement that it cannot affect. |
| 4 | **FBG** (Fisher-Balanced Gauge) | Positive but not useful | It is novel and gives a small standalone gain at sufficient depth (+1.24 points at depth 4), but is completely absorbed by tuned EWC and by replay. |
| 5 | **Periodic FBG re-gauging** | No incremental gain | Re-applying the same function-preserving balancing during a task did not improve the boundary-only version; the available imbalance is exhausted early. |
| 6 | **MFBG** (full-$GL(k)$ matrix gauge) | No accuracy gain; unstable when unconstrained | It removes roughly 10x more predicted quadratic damage than diagonal FBG, yet gives no significant ACC gain.  Unclamped transforms additionally cause numerical conditioning failures. |
| 7 | **FBG + EWC** | Redundant | Paired result: $-0.0002$ ACC versus EWC. Both consume the same diagonal-Fisher signal, so EWC already removes FBG's available benefit. |
| 8 | **Fisher-transformed EWC** ($F^p$, rank-only Fisher) | EWC itself is the peak | Square-root Fisher merely ties; rank-only and high-power variants lose.  No transform beats ordinary tuned EWC. |
| 9 | **$\beta_2$ as a continual-learning knob** | Benchmark-hygiene finding, not a method | Carrying Adam state across a boundary helps relative to resetting it, but the standard $\beta_2=0.999$ is already best and remains below tuned EWC. |
| 10 | **Delayed-onset / free-window stability schedule** | Premise falsified | The apparent early safe period existed only along a straight interpolation.  On the actual Adam trajectory, old-task loss spikes immediately after a boundary. |
| 11 | **Boundary-transient / optimizer-reset hypothesis** | Direction falsified | Resetting optimizer state worsens, rather than repairs, forgetting.  This became a reporting rule: do not recreate optimizer state at task boundaries. |
| 12 | **Single-state pixel gradient-matching condensation** | Worse than real replay | It fits a near-zero, noise-dominated gradient at one model state; model drift makes its learned images unusable.  At 400 steps it is 5.68 points below ER-50. |
| 13 | **Trajectory/neighbourhood-robust pixel condensation** | Still below bar | Training against nearby/checkpoint states reduces state-specificity but retains the noise-dominated matching target; ACC stays around 0.64--0.65 versus ER-50's 0.6975. |
| 14 | **Cross-state feature-prototype condensation** | Collapses essential variation | The objective is stable, but prototype memory destroys within-class variation.  It reaches only 0.6014 ACC. |
| 15 | **FBG + experience replay** | Redundant | FBG changes neither ER-50 ($-0.0018$) nor ER-500 (+0.0028, non-significant). Replay gradients already maintain the protected optimizer geometry. |

## What did not count as a new algorithm attempt

These were intentionally run as baselines, controls, reproductions, or
measurements rather than proposed as new methods:

- **EWC, uniform L2 anchoring, ER, task-balanced ER, and replay-oracle arms:**
  establish the stability--plasticity and buffer-size frontiers.
- **DER++:** shows that stored logits add about five points at 50 slots; it is
  published work and calibrates the information-per-slot axis.
- **Diagonal and low-rank Gaussian feature replay:** succeeds strongly on
  frozen pretrained features, but belongs to an established family.  The
  contribution is the byte-honest saturation measurement, not the mechanism.
- **Per-class diagonal GMM replay:** tests a published multimodal alternative;
  it loses decisively to rank-16 Gaussian replay, so multimodality is not the
  remaining residual.
- **Random/normalisation gauges, Fisher-vs-L2 sweeps, damage-model probes,
  and head-capacity/rank sweeps:** causal controls and diagnosis, not candidate
  algorithms.

## The common failure, in one sentence

The failed proposals either optimised a quantity that does not predict actual
forgetting, duplicated an occupied idea, or compressed away the within-class
distributional information that replay needs.  The one original mechanism
with a real standalone effect (FBG) was too small and entirely redundant with
methods that already work.

For full protocols, pre-registered thresholds, and paired statistics, see
[`REPORT.md`](REPORT.md).
