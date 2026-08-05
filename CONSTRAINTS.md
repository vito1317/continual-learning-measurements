# Measured constraints for round three

Everything below was measured in this repo, not assumed. Rotated-MNIST, MLP,
Adam, 5 tasks, shared head, paired-by-seed statistics. Any proposal that
violates one of these is dead on arrival, and the point of writing them down is
so that round three does not have to rediscover them.

## C1. Forecasting is dead. Shaping is not.

Correlation between a predicted-damage quantity and the true old-task loss
increase, across 40 boundary instances:

| predictor | r |
|---|---|
| `½κ²·tr F`   (what FBG minimised) | **+0.040** |
| `½Σ Fᵢᵢ dθᵢ²` (EWC's stated model) | **−0.013** |
| `½ dθᵀF dθ` | +0.131 |
| `½ dθᵀH dθ` (exact Hessian) | +0.142 |
| `g·dθ + ½ dθᵀH dθ` (exact, best found) | **+0.366** |

Even an exact local second-order model explains 13% of the variance. So:

> **Do not propose a method whose core loop is "estimate the damage a step will
> do, then minimise that estimate."** It inherits r≈0 in full.

Yet EWC gains **+13.4 points** over finetune at a tuned λ, while its own damage
model scores −0.013. It works because it *shapes* which dθ happens; it never has
to forecast anything. Shaping mechanisms are viable. Scoring mechanisms are not.

## C2. Function-preserving symmetry is exhausted

Two exact gauge groups were built and solved in closed form: ReLU rescaling
(256 dims/layer) and GL(k) on factorised layers (65,536 dims/layer, matrix
AM–GM optimum). The 256× larger group removed 10× more predicted damage and
bought **no** additional accuracy. Do not propose gauge, reparametrisation, or
weight-symmetry tricks.

## C3. The Laplace anchor is a false premise — but the "free window" was not real

`∇L_old(θ*) ≠ 0` — measured negative in **40/40** instances, magnitude 0.46× the
quadratic term. Restoring that linear term doubles the correlation of the
second-order model (0.142 → 0.366). **This part stands.** Anything anchored on
"θ* is a minimum we must not leave" starts from a false premise.

> ### ⚠ Retracted: "the first quarter of the trajectory is free"
>
> This file previously read the dip below as an opportunity. That was wrong, and
> it was wrong for a specific reason: the dip was measured along the **straight
> line** `θ* + s·dθ`, which is not the route Adam takes. Measuring both on the
> same runs (`free_window.py`, 8 seeds), normalised to the endpoint:
>
> | s | 0.125 | 0.25 | 0.50 | 1.00 |
> |---|---|---|---|---|
> | LINE (interpolation) | −0.091 | **−0.122** | −0.026 | 1.000 |
> | PATH (real Adam iterates) | **+1.223** | +0.695 | +0.781 | 1.000 |
>
> dips below zero in the first half: **LINE 8/8, PATH 0/8**.
>
> On the real path there is no free window at all. Forgetting is **front-loaded**:
> old-task loss overshoots to +0.397 early and then partially recovers to +0.287.
> That is the published stability gap (De Lange, van de Ven, Tuytelaars, ICLR
> 2023, arXiv:2205.13452), reproduced here.
>
> **The design implication inverts.** Stability mechanisms should be strongest
> *early*, not late. Any proposal premised on "the early part of a task is free"
> is dead on arrival.

## C8. The exchange rate: EWC's whole apparatus is worth 50 images

Sweeping the ER buffer at depth 4, 10 seeds, paired against a tuned EWC (0.6949):

| buffer | ACC | vs tuned EWC |
|---|---|---|
| 20 | 0.6410 | −0.0539, p<0.01 |
| **50** | **0.6953** | **+0.0005, t=0.05, n.s.** |
| 100 | 0.7474 | +0.0526, p<0.01 |
| 500 | 0.8538 | — |
| 2000 | 0.8913 | — |

Fifty stored images is a statistical dead heat with the best regularisation
method available. And "regularisation is storage-free" is simply false:

| | floats stored |
|---|---|
| EWC (Fisher + anchor) | 801,812 |
| ER-50 (50 × 784) | 39,200 |
| | **EWC costs 20.5× more for the same accuracy** |

The ratio gets worse for EWC as models grow: buffer cost is fixed by the data,
Fisher cost scales with parameters.

**There is no knee.** Accuracy per doubling of the buffer is nearly constant
from 10 to 2000 (+0.040, +0.054, +0.052, +0.048, +0.059, +0.037) — the curve is
logarithmic across two orders of magnitude. So there is no special small-buffer
regime where clever selection is obviously worth more, and it gives a clean
yardstick for any memory-family proposal:

> **Score it as an effective buffer multiplier.** Making a buffer behave like 2×
> its size is worth ~+5 points anywhere on the curve — comparable to EWC's
> entire contribution.

### The ceiling, and what it is made of

An oracle arm with an **unlimited** buffer at an **identical replay budget**
(same batch size, same schedule) reaches **0.9099**. That bounds every memory
mechanism at this budget:

| buffer | ACC | headroom to the ceiling |
|---|---|---|
| 50 | 0.6953 | **+0.2146** |
| 200 | 0.7954 | +0.1145 |
| 500 | 0.8538 | +0.0561 |
| 2000 | 0.8913 | +0.0186 |

At buffer 50 there are **21.5 points** on the table — 1.6× EWC's entire
contribution. Note this corrects a reading I made from the log-linear buffer
curve: *"no knee, so no special small-buffer regime"* was wrong. The curve is
smooth, but the distance to the ceiling is not.

The oracle confounds two things — unlimited samples, and equal draw per task —
so a balanced-buffer arm at the same storage separates them (with random
eviction inside the over-quota task; deterministic eviction cost ~0.9 points
and would have confounded balance with within-task diversity):

| buffer | total gap | balance | diversity |
|---|---|---|---|
| 50 | 0.2146 | **−0.0137** (n.s.) | **0.2282** |
| 200 | 0.1145 | −0.0007 (n.s.) | 0.1153 |
| 500 | 0.0561 | −0.0141 (p<0.05) | 0.0702 |

**Balance contributes ≤ 0 everywhere.** I first concluded "the entire gap is
diversity" — a DER++ falsification arm corrected that. Storing logits alongside
each sample (+1.3% storage, zero added coverage) recovers +0.0499 at buffer 50
(t=8.33, 10/10): per-slot *information* is worth 23% of the gap. Corrected
decomposition at buffer 50: balance ≤ 0, per-slot information +5.0 (23%),
residual coverage ~16.5 (77%). DER-50 ≈ ER-100, i.e. logits are a 2× effective
buffer for 1.3% storage.

Selection over real raw samples (herding, MIR, GSS) adds neither component and
stays bounded. The open target is the 16.5-point coverage residual — and C9
shows the naive condensation route is worse than nothing.

## C9. Single-state gradient matching actively destroys the buffer

Condensed replay (gradient matching, Zhao et al. ICLR 2021, simplified to
single-model-state matching) was scored against the C8 yardstick. Dose-response
in optimisation steps, buffer 50, identical replay path throughout:

| condensation steps | ACC |
|---|---|
| 0 (= balanced real samples) | **0.6975** |
| 100 | 0.6233 |
| 400 | 0.6407 |

400 − 0 steps: **−0.0568, t=−6.76, 0/10 seeds.** Every optimisation step makes
the buffer worse, and more budget does not rescue it (DC-200 loses to ER-200 by
10.3 points, 0/10). Mechanism: matching the gradient at ONE model state tunes
the images into θ-specific perturbations rather than data; when the model
drifts during later tasks their gradients stop meaning anything. Standard DC
avoids this by matching across many random inits — but in CL the relevant
future states are the (unknowable) training trajectory, not random inits.
Any condensation-for-CL proposal must solve state-robustness first; naive
gradient matching is measured to be worse than doing nothing.

## C4. Replay is the number to beat, and it is far away

| method | ACC |
|---|---|
| finetune | 0.553 |
| EWC (tuned, λ=1e5) | 0.695 |
| **ER, 500-sample buffer** | **~0.85** |

A proposal must either beat replay, or be explicitly for the regime where
replay is impossible (privacy, streaming, no storage) — and say which, up front.

## C5. Effects evaporate. Budget for n=30.

Three separate promising results in this project died when seeds increased:
+0.6 at 5 seeds → +0.0001 at 15; +3.4 at 2 seeds → −0.5 at 30; `√F` beating `F`
at 5 seeds → tie at 20. State an effect size that would survive **n=30 paired**,
or do not bother.

## C7. Adam already carries a free Fisher — and it is already tuned

`v` is an EMA of `g²`, i.e. the empirical diagonal Fisher, maintained by every
Adam run at no cost. Carrying it across a task boundary shrinks steps on
coordinates the previous task cared about, which is EWC's mechanism for free.
Measured (`boundary_transient.py`, `results_beta2_coarse.json`):

* **Resetting the optimiser at a boundary makes forgetting worse**, 6/6 seeds
  (peak ΔL +0.338 vs +0.236). The stale preconditioner is protective.
* **Carrying it is worth +0.0192 ACC**, t=6.40, 10/10 seeds, p<0.01.
* **But β₂ has no useful dynamic range.** Sweeping 0.9 → 0.999999 spans only
  0.5590–0.5798 and **peaks at the default 0.999**; the family tops out 11.5
  points short of a tuned EWC (0.695). Not a method.

Two consequences. Any proposal built on "control the preconditioner's memory"
is dead — the knob is already at its optimum. And any benchmark that builds a
fresh optimiser per task (this harness did, and most implementations do)
under-reports every arm by ~2 points; relative comparisons survive because all
arms share the convention, absolute numbers do not.

## C10. Saturation is (backbone, head)-scoped; spectral knees over-budget 10×

Frozen R18 / split CIFAR-100, explore campaign (n=10 paired, pre-registered
gates): rank-16 Gaussian memory ties the oracle **for a linear probe only**.
An MLP head gains nothing on real features (+0.4 n.s.) but amplifies Gaussian
approximation error 3× (diag −3.6 → −11.2; r16 closure 99.3% → 87.7%). Rule:
with distributional memory, use the smallest head that reaches the ceiling.
And do not budget memory from the eigenspectrum: the 95%-variance knee (rank
~162) exceeds the measured accuracy-saturation rank (~16) by 10×; in frozen
pretrained features the discriminative information lives in the TOP-variance
directions (Part I's low-variance extrapolation is falsified in this regime).

## C11. Spectral knees over-budget on every backbone; rank-16 = oracle is R18-only

Campaign D, three frozen backbones, 10 seeds paired, linear probe:

| backbone | sat rank | 95%-var knee | over-budget | r64 − oracle |
|---|---|---|---|---|
| R18 (512) | ~16 | 162 | 10.1× | −0.0021 n.s. |
| R50 (2048) | ~16 | 250 | 15.6× | −0.0056 p<0.01 |
| ViT-B/16 (768) | ~16 | 216 | 13.5× | −0.0046 p<0.01 |

Two rules. (1) **Never budget class memory from the eigenspectrum** — the
95%-variance knee exceeds the accuracy-saturation rank by 10–16×, worst on the
largest backbone. (2) **"Rank-16 Gaussian = oracle" (C10/§8.8) is R18-specific.**
Rank saturates at ~16 everywhere, but on R50/ViT a ~0.5-pt residual survives
that more rank cannot close — a Gaussian-family limit, not a rank limit. Any
"distribution memory is solved" claim must state its backbone.

## C12. At fixed bytes, correlation beats modality

The C11 residual (~0.5 pt on R50/ViT, unreachable by more rank) is **not**
multimodality. Byte-matched per-class diagonal GMMs lose to rank-16 by 3.5 pts
(R50) and 1.5 pts (ViT), 0/10 seeds, p<0.01; at double the budget they are
still 2.8 / 0.9 behind. Diagonal mixture components can only tile a
distribution with axis-aligned blobs; rank-r spends the same bytes on the
leading correlation directions. Spend a fixed memory budget on covariance
structure, not on component count. Remaining candidates for the residual:
heavy tails / skew, and inter-class structure.

## C13. Non-Gaussianity peaks in the discarded band — the residual is unreachable by Gaussians

Excess kurtosis of class-conditional features, by eigen-index band (100
classes): leading 0--4 directions are *sub*-Gaussian (−0.23 to −0.41), the
kept 4--16 band is mildly heavy (+0.21 to +0.26), and the discarded 16--64
band peaks (+0.40 R18, +0.64 R50, +0.78 ViT). Every direction added past ~16
is less Gaussian than the last, so the C11 residual cannot be closed by any
richer Gaussian memory at any rank. Closing it requires leaving the Gaussian
family, and C12 already shows mixtures of diagonal Gaussians are the wrong
way to leave it.

## C6. Scope for this round

**Architecture-level or optimiser-level mechanisms only.** No Fisher-weighted
penalties, no parameter-space damage models, no gauge. The harness
(`clbench/`, `experiments.py`) is reusable; the FBG/MFBG code is not.
