# Scientific changelog — explore/head-capacity campaign

Candidate-only lane. Anchor: commit `7226658`. All comparisons paired by seed,
n = 10, on the frozen evaluation source (`experiments_feat.py`).

## Card A — head-capacity boundary of the rank-16 saturation claim

**Change**: single variable — classifier head, linear probe → 2-layer MLP
(512 hidden). One constructor argument (`FeatHead(hidden=512)`); three new
method registrations; no other code paths touched.

**Outcome — pre-registered gate 2 fired (measured onset):**

| comparison | Δ final ACC | t | seeds |
|---|---|---|---|
| mlp(gauss-r16) − mlp(oracle) | **−0.0139** | −4.48, p<0.01 | 1/10 |
| mlp(gauss-diag) − mlp(oracle) | −0.1124 | −18.67, p<0.01 | 0/10 |
| mlp(oracle) − linear(oracle) | +0.0043 | 1.17, n.s. | 7/10 |
| mlp(gauss-r16) − linear(gauss-r16) | −0.0093 | −7.37, p<0.01 | 0/10 |

**Scientific meaning.** REPORT §8.8's "class-conditional non-Gaussianity is
worth zero" is a *linear-head* statement and must be scoped as such. Under an
MLP head: (a) real features gain nothing (+0.4 n.s. — the backbone, not the
head, is the ceiling); (b) Gaussian-memory approximation error is *amplified*
— diag costs 3.6 pts under a linear head, 11.2 pts under MLP; rank-16 closes
87.7% of the gap vs 99.3% linear. Measured design rule: with distributional
memory, use the smallest head that reaches the ceiling; excess head capacity
only mines the memory's approximation error.

## Card D pilot — spectral knee vs accuracy saturation (zero new extraction)

Cumulative class-conditional eigenvalue fraction vs measured gap-closure on
the same cached R18 features: accuracy saturates at rank ~16 while the 95%
-variance spectral knee sits at rank ~162 (median over classes; IQR 155–168).
At rank 16 only 51.9% of variance is explained yet 99.4% of the accuracy gap
is closed (linear head).

**Scientific meaning.** (a) Naive spectral budgeting ("keep 95% variance")
over-budgets memory by ~10×. (b) Part I's extrapolation (low-variance
directions carry discriminative information → accuracy should saturate
*later* than variance) is falsified in the frozen-pretrained regime — the
opposite holds. (c) Methodological caveat recorded: the accuracy curve
measures the value of *correlation structure on top of a diagonal residual*,
while the spectral curve measures total variance; the strict comparison
should use the correlation-residual spectrum. Headline (10× over-budget)
unaffected.

## Retractions / scope corrections induced upstream

- REPORT §8.8 headline scoped: saturation-at-16 and "non-Gaussianity worth
  zero" hold for linear probes on this backbone; both fail under an MLP head
  (gate-2 numbers above).
