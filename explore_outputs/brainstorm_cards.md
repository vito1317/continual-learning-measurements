# Brainstorm addendum — Cards D–F (structured ideation pass, 2026-08-05)

Frameworks used: F5 (our measurements as "what changed"), F3 (tensions),
F2 (abstraction ladder), F9 (composition); converged per the skill's filters.
Full 12-candidate divergence recorded in the session transcript; survivors:

## Card D — the saturation law  ← WINNER (pending Card A result)

**Pitch.** Memory-based CL budgeting currently requires running the benchmark.
We measured (REPORT §8.8) that class-memory value saturates at a
backbone-specific Gaussian rank (16 for frozen R18@224 on CIFAR-100). If that
rank is predicted by a cheap spectral statistic of the class-conditional
covariance, memory budgets can be set from one forward pass, before any CL.

**Falsifiable prediction inherited from Part I.** The log-det analysis (§2)
argues low-variance directions carry discriminative information. If so, the
accuracy-saturation rank should systematically EXCEED the eigenspectrum knee.
Divergence of the two ranks is itself a finding; coincidence quantifies the
"obvious" version for the first time.

**Experiments.**
1. Cross-backbone saturation curves: R50, ViT-B/16, CLIP — one extraction
   each, rerun the §8.8 rank sweep. (New compute: ~30–60 min extraction per
   backbone, one-time.)
2. Spectral statistic vs saturation rank across backbones × task splits.
3. Separation test (PILOT, zero new extraction, runs on cached R18 features):
   per-rank cumulative explained variance vs cumulative accuracy recovery.

**Strongest objection & response.** "Saturation rank = noise-floor knee,
trivial." — Then the two curves in (3) coincide, which is the first
quantification of that claim; Part I predicts they do not.

**Gates.** single_variable_fit 0.9 (backbone is the variable in (1); rank in
(3)). interface_fit 1.0 (existing sweep code). eval_risk 0.3 (extraction
pipeline differences between backbones must be held fixed: resize, norm).
Budget: pilot (3) fits current campaign; (1)–(2) need a new campaign freeze.

## Card E — drift-indexed memory depth (parked)

Auto-select the deepest stationary layer for distributional memory by
measuring per-layer drift online. REMIND hand-picks the layer; the auto-select
delta is small and the gain unproven. Park until Card D resolves.

## Card F — killed candidates (recorded per skill guidance)

Affine-constrained plasticity (= linear adapter, ceiling-capped); two-timescale
backbone with Gaussian-validity distillation (complexity + CLS neighbours);
boundary warmup/β₂ scheduling (dead twice: C7, free-window retraction);
logit-space Gaussian DER (marginal); eigenbasis quantisation (engineering).
