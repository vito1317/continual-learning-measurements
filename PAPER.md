# Measurements That Re-Rank Continual-Learning Methods: An Autopsy of the Damage Model, the True Price of Regularisation, and Where Memory Information Runs Out

*Draft v1 — structured for a negative-results / benchmarks venue (e.g. ICBINB,
NeurIPS D&B). All numbers reconcile against raw results in the companion repo;
every kill criterion below was pre-registered before its experiment ran.*

## Abstract

We report a systematic, measurement-first search for continual-learning (CL)
algorithms in which fifteen mechanisms were proposed and eliminated by
pre-registered experiments — and argue that the measurements are worth more
than a sixteenth method. Four findings re-rank the field's standard tools.
**(1) The damage model behind regularisation-based CL does not predict
forgetting.** Across 40 task boundaries, the quantity EWC penalises correlates
r = −0.01 with the true loss increase; even the exact second-order expansion
with the (violated) stationarity assumption repaired reaches only r = 0.37.
Yet tuned EWC gains +13.4 points — because it *shapes* the trajectory and
never needs the forecast. Methods that consume the forecast (we construct and
test two, spanning a 256×-larger function-preserving symmetry group) inherit
its r ≈ 0 in full and deliver nothing. **(2) The stated storage advantage of
regularisation is an accounting artifact.** Fisher + anchor costs 20.5× more
bytes than the 50-image buffer that matches tuned EWC's accuracy; two further
conventions (rebuilding the optimiser at task boundaries; float32 buffers for
uint8 data) hide +1.9 and +10.0 free points respectively. **(3) The value of a
replay buffer is coverage and per-slot information, not balance.** An
identical-budget oracle decomposition shows task balance is worth ≤ 0, stored
logits recover 23% of the gap at +1.3% bytes, and naive dataset condensation
is *worse than storing nothing extra* — every gradient-matching step degrades
the buffer (dose–response 0/10). **(4) On frozen pretrained features, class
memory saturates at rank-16 Gaussians.** Per-class (μ, 16 eigenpairs, diagonal
residual) — 18 KB/class — is statistically indistinguishable from replaying
all stored features at 55× the bytes; the non-Gaussianity of frozen ResNet-18
class-conditionals is worth zero accuracy for linear-head training. Together
these results give byte-denominated frontiers that re-rank standard baselines
and a dissociation (shaping vs forecasting) that explains why an entire family
of plausible methods cannot work.

## 1. Introduction

- CL method papers compare against under-tuned baselines and slot-denominated
  storage; both distort rankings. We instead fix the benchmark and measure the
  assumptions.
- Contributions C1–C4 as in abstract; emphasis on pre-registration: every
  claim had a written kill criterion before n was grown (three early effects
  at n ≤ 5 died at n = 30; they are reported as cautionary data).

## 2. Setup

Rotated-MNIST (5 tasks, shared head, domain-IL) and split-MNIST for Part I;
split CIFAR-100 (10 tasks, class-IL) over frozen ImageNet ResNet-18 features
for Part II. MLP depths 2–8. All comparisons paired by seed; n = 10–30 as
stated per table. Tuned baselines: EWC λ swept to an interior peak (λ = 10⁵,
ACC 0.695 — the λ = 500 used in many comparisons scores 0.575).

## 3. The damage model, dissected (C1)

Chain of approximations behind Fisher-based CL and where each link breaks
(Table: predictor vs corr with true ΔL, 40 boundaries):
g·dθ + ½dθᵀHdθ → **0.37**; ½dθᵀHdθ → 0.14; ½dθᵀFdθ → 0.13; EWC's diagonal →
**−0.01**; trace surrogate → 0.04.

- Stationarity is false: ∇L_old(θ*)·dθ < 0 in 40/40; restoring it doubles r
  and moves calibration 1.52 → 0.84; predicted loss-valley at s = 0.237
  matches measured 0.25.
- Diagonalisation destroys 99% of magnitude and all correlation.
- The dissociation: Fisher weights are near-optimal as *stiffness ranking*
  (transform sweep: F^0.5 ties F; rank(F) −3.1 pts; uniform −5.3 pts) while
  being worthless as *forecast*. EWC never forecasts; that is why it works.
- Constructive proof of the converse: two gauge methods (FBG closed-form AM–GM
  rescaling; MFBG matrix-AM–GM over GL(k) on factorised layers) that minimise
  the forecast exactly, verified to machine precision, remove 10× more
  predicted damage with the larger group — and gain nothing (n = 30). A
  forecast with r ≈ 0, optimised perfectly, is still noise.

## 4. Byte-honest accounting (C2)

- Exchange rate: ER-50 = tuned EWC (Δ = +0.0005, t = 0.05), at 39 KB vs 3.2 MB.
- Convention fixes: keep optimiser state across boundaries (+1.9, 10/10);
  uint8 buffers (bit-identical, 4× smaller) → at equal bytes ER-200-uint8
  beats ER-50-float32 by +10.0.
- Frontier table (bytes → ACC) re-ranking EWC below every replay point.

## 5. What a buffer is made of (C3)

- Identical-replay-budget oracle: +21.5 pts of headroom at buffer 50.
- Decomposition: balance ≤ 0 (two eviction designs); logits +5.0 at +1.3%
  bytes (DER++, reproduced as calibration); residual = coverage.
- Condensation dose–response: 0 steps 0.6975, 100 steps 0.6233, 400 steps
  0.6407 — gradient matching at a fitted state chases a noise-dominated
  target; trajectory/neighbourhood/prototype variants also fail (all
  pre-registered bar: abandoned).

## 6. Where the information runs out (C4)

Frozen-backbone split CIFAR-100: per-class diag Gaussian (2 KB/class) = 94.1%
of the 102 MB oracle (t = 86.8 vs byte-matched buffer); rank sweep closes the
residual — 70.5% at rank 4, **99.3% at rank 16** (18 KB/class, oracle
-indistinguishable, t = −1.95), saturated thereafter. Replicated on R50 and
ViT-B/16 (Table: saturation ~16 on all three; knee 162/250/216 → over-budget
10.1/15.6/13.5×; r16→r64 n.s. on R18 and R50, +0.0035 on ViT; residual at
saturation −0.002 n.s. / −0.006 / −0.005 p<0.01). Class-conditional
non-Gaussianity of frozen R18 features carries zero usable information for a
linear head — and the scope matters: under an MLP head the same memories lose
3× more (head capacity mines the memory's approximation error; measured design
rule: smallest head that reaches the ceiling), while the 95%-variance spectral
knee (rank ~162) over-budgets the true saturation rank (~16) by 10×.
Mechanisms here are known (PASS, SLDA, FeCAM, AdaGauss); the saturation point,
its byte price, its head-capacity boundary, and the spectral-knee mismatch
are, to our knowledge, unmeasured before.

## 7. Related work

R-EWC (rotation half of the gauge group — provably disjoint from FBG's PSD
half); ENorm; stability gap (reproduced: LINE vs PATH, 8/8 vs 0/8); DER++;
REMIND; PASS/SLDA/FeCAM/FeTrIL/AdaGauss/EFC; dataset condensation (Zhao et
al., MTT) and why single-state matching inverts its sign in CL.

## 8. Limitations

MNIST-scale for Part I (depth, not width, swept); one backbone for Part II;
linear heads; class-IL without task-ID only. The dissociation (§3) is a claim
about this regime's measurements, not a theorem.

## 9. Reproducibility

Every table's numbers regenerate from `results_*.json`; the report's
reconciliation scripts assert equality. Retractions (three) are kept visible
in the companion lab report rather than edited away.
