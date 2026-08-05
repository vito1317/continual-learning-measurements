# Continual-Learning Algorithm Search — Lab Report

**Part I (§1–§7): FBG, a novel gauge-based intervention — what it provably does,
where it measurably helps, and why it is still not worth shipping. Part II (§8):
the memory direction, mapped with calibrated yardsticks.**

Task: develop a genuinely *innovative* AI algorithm. This report covers two rounds
of ideation, the adversarial novelty vetting that killed the first round, the
algorithm that survived it, and the experiments that pinned down exactly where it
helps and where it does not.

The short version: the method is genuinely new, provably free, and does produce a real
**+1.2-point** gain over plain finetuning on networks of depth ≥ 4 — two independent
30-seed replications, against a *confident* null at depth 2. It is nonetheless **not
worth shipping**, because EWC — which reads the same Fisher — absorbs the entire
benefit (CI [−0.0043, +0.0038]), and replay beats both by 26.7 points.

Along the way two of my own bugs were caught by tests, and one experiment produced a
false positive that vanished only after an RNG confound was fixed. Both are documented
in §3 rather than quietly corrected, because the false positive was large (+1.3 points,
5/6 seeds) and entirely convincing until it was not.

> ### ⚠ Correction: the EWC baseline in §4 and §6 is under-tuned
>
> Every EWC number in §4 and §6 uses `lam=500`. A proper sweep (§7.3) shows that is
> roughly 200x too small. At depth 4, 10 seeds:
>
> | | ACC | beats finetune by |
> |---|---|---|
> | EWC `lam=500` (what §4/§6 report) | 0.5746 | +0.0140 |
> | EWC `lam=100000` (tuned) | **0.6949** | **+0.1342** |
>
> So wherever this report says EWC gains ~2-3 points, a properly tuned EWC gains ~13.
> Three consequences, stated plainly:
> * "FBG's effect is ~40% the size of EWC's" (§5) is wrong — it is closer to **9%**.
> * "replay beats both by 26.7 points" (§4.6) overstates the gap to EWC.
> * **The verdict on FBG does not change.** FBG is measured against *finetune*, never
>   against EWC, so §4.5 and §6 stand as written; and the finding that EWC fully
>   absorbs FBG's benefit (§4.6) can only get stronger with a stronger EWC.
>
> The affected tables are left as-run and flagged rather than silently regenerated.

---

## 1. Round one: three ideas, three kills

A multi-agent workflow surveyed the continual-learning literature (90 already-taken
mechanisms catalogued), generated candidate algorithms along three independent
axes, then judged each with an adversarial novelty hunter and a feasibility
engineer who re-derived and re-ran the claims rather than reading them.

| Idea | Claimed contribution | Verdict |
|---|---|---|
| **REC** — Residual-Entropy Consolidation | Penalize log-det of the Schur-complement residual covariance instead of feature MSE | **Novelty 4/10.** The object is Eq. (A.8) of CorInfoMax (Ozsoy et al., NeurIPS 2022, arXiv:2209.07999) — both Schur complements, ridged, in log-det form, already published. Feasibility judge also showed the "nats budget" is mis-calibrated: with independent features it reports 26.7% of capacity as retained. |
| **CLASP** — Contention-Limited Allocation of Plasticity | Per-unit consolidation state with a zero-sum, reversible plasticity budget | **Novelty 4/10.** Core object is Neuron-level Plasticity Control (Paik et al., AAAI-20, arXiv:1907.13322), uncited. Worse, the feasibility judge simulated the control loop and found the release term is a forgetting *accelerator*: contested units end the task at 1.53× plain-SGD learning rate on exactly the weights holding old knowledge. |
| **TARC** — Tangential Anchor Retraction | Slide toward an anchor inside the current batch Jacobian's null space | **Novelty 6/10** — genuinely unoccupied. But killed on mechanism: it only deletes null(J) displacement, which its own cited source (Hoffer et al., NeurIPS 2017) shows grows *logarithmically*, while forgetting is governed by the row-space overlap TARC never touches. |

Novel-but-ineffective versus effective-but-not-novel. None shipped. Round two
was run against these specific failure modes.

---

## 2. The idea

A ReLU network has an exact continuous symmetry. For hidden unit *j* with
incoming row **w**ⱼ, bias *b*ⱼ, and outgoing column **v**ⱼ:

```
w_j <- c_j w_j ,   b_j <- c_j b_j ,   v_j <- v_j / c_j      (c_j > 0)
```

leaves the computed function **bit-for-bit unchanged**, because ReLU(cz) = c·ReLU(z).
The reachable set is the network's *gauge orbit*.

Every point on that orbit is the same function, but they are **not the same
optimization problem**. SGD and Adam act in Euclidean coordinates and are not
equivariant to this reparametrization, so how much damage the next task inflicts
on the current function depends on *where on the orbit you sit*.

> The Fisher–Rao view says sharpness is reparametrization-invariant. That is true,
> and it is exactly why this lever exists: the invariant quantity is what a
> *natural-gradient* optimizer would see. Real optimizers see the coordinate-dependent
> one. The literature has spent its effort **removing** gauge dependence; FBG
> **exploits** it.

So: before training the next task, slide the network along its own gauge orbit to
the point that minimizes predicted forgetting. Zero function change, zero capacity
change, closed form.

### The objective

Take EWC's own damage model, forgetting ≈ Σᵢ Fᵢ(Δθᵢ)², with F the accumulated
diagonal Fisher. Model the optimizer's per-coordinate step as ∝|gᵢ|^α (α=0 for
Adam/sign-SGD, α=1 for plain SGD). A coordinate multiplied by *s* has its gradient
divided by *s*, so mass shrinks as M/s^p with p = 2(1+α), giving

```
D(c) = Σ_l Σ_ij (c^{l-1}_j / c^l_i)^p · M^l[i,j]  +  bias and head terms
```

with *c* pinned to 1 on the inputs and the head outputs. Holding other scales fixed,

```
min_c  A_i c^-p + B_i c^p     =>     c*_i = (A_i / B_i)^{1/(2p)}
```

and the minimum 2√(AᵢBᵢ) ≤ Aᵢ+Bᵢ by **AM–GM**, with equality iff the unit is already
balanced. A sweep therefore *never* increases predicted damage. The objective is
convex in log c, so coordinate descent reaches the unique optimum.

### Novelty position

Verified by literature search (searches and sources in §10):

- **ENorm** (Stock et al., ICLR 2019) does function-preserving rescaling, but balances
  the **ℓp norm** of consecutive matrices (i.e. weight decay), single-task, for
  generalization/compression. Not Fisher, not CL. *Implemented here as a control.*
- **Neural Mechanics** (Kunin et al., ICLR 2021) analyses these symmetries as conservation
  laws. **Dinh et al. (2017)** and the Fisher-geometric sharpness line use them to argue
  Euclidean sharpness is meaningless — i.e. to *discard* the degree of freedom.
- **Dead-Direction Conditioners** (arXiv:2606.29176, 2026) builds an optimizer that stops
  drifting along the orbit — removing gauge motion, not selecting a gauge.
- **Scale redundancy and soft gauge fixing** (Terin, arXiv:2602.14729, Feb 2026) — verified
  by fetching the paper: no Fisher, no continual learning, norm-based constraints only.

**Correction (found late, after the results below were already written).** My original
claim here was that the *category* — consolidation by coordinate choice — was unoccupied.
**That was wrong**, and the error is left visible rather than edited away:

- **Rotate your Networks / R-EWC** (Liu, Masana, Herranz, van de Weijer, López, Bagdanov,
  ICPR 2018, arXiv:1802.02950) reparametrizes the network to fight forgetting, using the
  Fisher, in continual learning. The category has been occupied since 2018.

What survives is a narrower and sharper claim, and it is provable rather than
rhetorical. R-EWC applies a **rotation**, chosen to *diagonalize* the FIM so that EWC's
diagonal approximation is more faithful. FBG applies a **positive-definite** map, chosen
to *shrink* tr F. These act on disjoint halves of the same group:

| | verified |
|---|---|
| Rotations preserve tr F exactly | max deviation **5.7e-14** over 500 random rotations |
| Rotations leave FBG's objective exactly invariant | max deviation **1.4e-12** — a null direction |
| Rotations can fully diagonalize F | off-diagonal mass 0.624 → **0.0000** (R-EWC's target) |
| A PSD (FBG-type) map does not diagonalize | off-diagonal mass 0.624 → 0.738 |

Formally, writing the gauge as a polar decomposition **G = X^{1/2}·R**: the damage
functional depends on G *only* through X = GGᵀ, so the orthogonal factor R is invisible
to FBG — and R is exactly what R-EWC optimizes. The two methods use provably
non-overlapping degrees of freedom of the same reparametrization group, and in principle
compose.

Still unoccupied as far as I can find: using Fisher to pick the *scale* part of the
gauge, and the GL(k) extension in §6.

---

## 3. Correctness: what is actually verified

Everything below is measured, not asserted. Scripts are in the repo.

| Check | Result | Script |
|---|---|---|
| Function preservation (float64) | max logit deviation **1.4e-16**; loss identical to 15 digits | `test_gauge_algebra.py` |
| Gradient law `grad' = grad/s` | max rel err **1.5e-15** across all blocks | `test_gauge_algebra.py` |
| Fisher transforms as M/s^p | rel err **~1e-6** on fixed batches | `test_gauge.py` (T4) |
| Solver optimum is reached by the applier | headroom → **1.0000** after one pass, stable | `test_gauge_direction.py` |
| Function preservation at depth 1–8 | ≤ **3.5e-7** (float32) | `depth_sweep.py` |
| Depth-general solver ≡ legacy depth-2 solver | identical to 4 decimals | refactor cross-check |

Two real bugs were caught by these tests, both worth recording:

1. **Sign inversion.** I first wrote the Fisher as *multiplying* by s² under
   reparametrization. It divides. T4 caught it. Note that the damage-ratio test
   could *not* have caught it: the objective is symmetric under c→1/c with a flipped
   exponent, so "predicted damage before/after" is identical for the solution and its
   reciprocal. `test_gauge_direction.py` was written specifically to close that hole.
2. **RNG confound in the causal experiment.** The three arms consumed different amounts
   of global RNG (Fisher passes iterate a shuffling loader), so they saw different data
   orders on the next task. Before the fix the experiment reported a *spurious* +1.3-point
   effect with 5/6 seeds; after reseeding immediately before each arm's training, the
   effect collapsed to +0.2 points, n.s. **This confound alone would have produced a
   false positive.**

---

## 4. Results

### 4.1 Main benchmark — rotated-MNIST, 5 tasks, shared head, 15 seeds

Paired by seed (the correct test — unpaired SDs overstate the noise). This is the
standard 2-hidden-layer MLP; §4.5 reruns it at depth 2/4/8 with n=30 and that is the
table to read for the final claim.

| Comparison | Δ ACC | t | p | seeds |
|---|---|---|---|---|
| **FBG − finetune** | **+0.0001** | 0.03 | n.s. | 9/15 |
| RandomGauge − finetune | −0.0183 | −4.52 | **<0.01** | 2/15 |
| NormGauge (ENorm) − finetune | −0.0108 | −2.53 | **<0.05** | 4/15 |
| EWC − finetune | +0.0261 | 6.66 | **<0.01** | 15/15 |
| FBG − RandomGauge | +0.0184 | 3.94 | **<0.01** | 13/15 |
| FBG − NormGauge | +0.0109 | 5.34 | **<0.01** | 14/15 |
| FBG+EWC − EWC | +0.0016 | 1.24 | n.s. | 11/15 |

**FBG has no effect: +0.0001, t=0.03.** An earlier 5-seed run showed +0.6 points; it
was noise, and the 15-seed run dissolved it.

What the controls *do* show is that the gauge is a real degree of freedom: a random
gauge costs 1.8 points (p<0.01) and ENorm-style ℓ2 balancing costs 1.1 points (p<0.05).
FBG beating them by 1.8 and 1.1 points is not FBG helping — it is FBG *not hurting*
while they do. The sanity ablation `EWC(noGauge) − EWC` is exactly 0.0000, and EWC
clears finetune 15/15, so the harness is measuring what it claims to.

### 4.2 Causal control — is gauge position causally responsible for forgetting?

From one trained, balanced checkpoint: (A) train next task; (B) inject a large random
gauge, then train; (C) inject the same gauge, repair it with FBG, then train. The
injection is exactly function-preserving, so any downstream difference is caused purely
by coordinates. All arms reseeded to the same data order.

```
injection is function-preserving: max acc change 0.00e+00
headroom: 1.000 -> 0.726 after injection -> 1.000 after repair   (repair verified post-hoc)

balanced - random gauge   +0.0022 +/- 0.0040   t= 1.33  n.s.  4/6
repaired - random gauge   +0.0015 +/- 0.0034   t= 1.06  n.s.  4/6
repaired - balanced       -0.0007 +/- 0.0019   t=-0.89  n.s.  2/6
```

Driving the predicted damage headroom from 1.000 down to 0.726 — a 27% swing in the
quantity the method minimizes — moves real forgetting by **0.2 points, not significant**.
`repaired − balanced ≈ 0` confirms the repair is a genuine round-trip, so this is a
falsification of the *premise*, not of the implementation.

### 4.3 Why depth 2 has nothing to gain: the imbalance is an init artifact

Per-boundary headroom during a 5-task FBG run: `[0.746, 0.974, 0.991, 0.998, 0.998]`.
Only the first boundary has anything to remove; after one regauge the network stays
balanced for the rest of the sequence.

I hypothesised Adam implicitly self-balances. **Measured, and false:**

| step | 0 | 1 | 5 | 20 | 80 | 320 | 470 |
|---|---|---|---|---|---|---|---|
| Adam | 0.765 | 0.795 | 0.903 | 0.638 | 0.736 | 0.778 | 0.762 |
| SGD | 0.765 | 0.765 | 0.769 | 0.871 | 0.926 | 0.861 | 0.826 |

Adam does *not* drive the network to the balanced gauge; it leaves it roughly where
initialization put it (~0.76). SGD drifts *closer* to balanced. So the imbalance is
inherited from the random init, training neither fixes nor worsens it, and one regauge
fixes it permanently — which is exactly why periodic regauging (`cont10`, `cont50`,
including Adam-moment transport) adds nothing.

### 4.4 Depth — the last theory-motivated regime

Imbalance should compound multiplicatively down the stack. It does:

| depth | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| headroom after one task | 0.784 | 0.727 | 0.715 | 0.642 | 0.656 | **0.609** |

At depth 8 there is 39% removable predicted damage versus 27% at depth 2 — the
theory's prediction holds on its own terms. Per-boundary headroom at depth 8 starts
lower (0.545 at the first boundary vs 0.746 at depth 2) but recovers to the same
place: `[0.545, 0.929, 0.978, 0.997, 0.996]`. One regauge, then nothing left.

Running the full benchmark at depth 8 (10 seeds):

| Comparison | Δ ACC | t | p | seeds |
|---|---|---|---|---|
| FBG − finetune | +0.0054 | 0.59 | n.s. | 4/10 |
| RandomGauge − finetune | −0.0104 | −1.74 | n.s. | 4/10 |
| **EWC − finetune** | **+0.0160** | **1.29** | **n.s.** | 7/10 |

The load-bearing row is the last one. At depth 8 the benchmark **can no longer detect
EWC** — an effect it resolved at 15/15, p<0.01 at depth 2 — because the per-seed SD
roughly doubles (0.039 vs 0.015). So the depth-8 comparison is *underpowered*, not a
clean negative: it cannot distinguish "FBG does nothing here" from "this setting is
too noisy to tell".

Rerunning at **30 seeds** restores the power, and the answer changes:

| Comparison | Δ ACC | t | p | seeds | 95% CI |
|---|---|---|---|---|---|
| **FBG − finetune** | **+0.0116** | **2.47** | **<0.05** | 18/30 | [+0.0020, +0.0211] |
| EWC − finetune | +0.0279 | 5.50 | <0.01 | 27/30 | [+0.0175, +0.0382] |

EWC is detectable again (27/30, p<0.01), confirming the power was the problem. And at
depth 8 **FBG has a small but significant effect: +1.2 points, CI excluding zero.**

This is the theory's own prediction, made in advance of the measurement and confirmed
on both legs: imbalance compounds down the stack (headroom 0.727 → 0.609 from depth 2
to depth 8), and the accuracy effect follows it (+0.0001 → +0.0116). That is a
dose-response relationship, not a fishing expedition — the depth experiment was
motivated by the mechanism before it was run.

### 4.5 The depth dependence, at matched power

A single p<0.05 at one depth does not survive the number of comparisons this project
ran. So all three depths were rerun at **n=30 seeds**, same protocol, same power:

| depth | headroom | **FBG − finetune** | t | p | signs | 95% CI | EWC − finetune | p |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.721 | **−0.0016** | −0.60 | n.s. | 12/30 | [−0.0071, +0.0039] | +0.0239 | <0.01 |
| 4 | 0.675 | **+0.0124** | 2.86 | **<0.01** | 18/30 | [+0.0035, +0.0212] | +0.0313 | <0.01 |
| 8 | 0.598 | **+0.0116** | 2.47 | **<0.05** | 18/30 | [+0.0020, +0.0211] | +0.0279 | <0.01 |

This is the clean version of the result.

- **Depth 2 is a confident null**, not an underpowered one: the CI is [−0.007, +0.004],
  which *excludes* the +0.012 measured at depths 4 and 8. The depth dependence is real.
- **Depths 4 and 8 replicate each other independently** — +0.0124 and +0.0116, two
  separate 30-seed runs, both significant.
- EWC is significant at all three depths, so the benchmark is well-powered throughout
  and the depth-2 null is not an artifact of the setting going noisy.

The shape is a **step, not a proportionality**: headroom keeps falling from 0.675 to
0.598 between depths 4 and 8, but the effect does not grow. So "forgetting reduction is
proportional to removable predicted damage" is *not* supported — the damage model
predicts *where* the method works, not *how much* it gains. That distinction is stated
because the data supports the weaker claim only.

Remaining caveats: 18/30 sign consistency is 60%, so the effect is a shift in the mean
rather than something that fires on every seed; and it is roughly 40% the size of EWC's
on the same runs.

### 4.6 Does it stack? (depth 4, n=30)

The practically decisive question: FBG works at depth ≥4 over plain finetuning, but
anyone who cares about forgetting already runs a regularizer. Does FBG add anything
on top?

| Comparison | Δ ACC | t | p | 95% CI |
|---|---|---|---|---|
| **FBG+EWC − EWC** | **−0.0002** | −0.12 | n.s. | **[−0.0043, +0.0038]** |
| FBG − finetune (same depth) | +0.0124 | 2.86 | <0.01 | [+0.0035, +0.0212] |
| ER(500) − EWC | +0.2669 | 72.13 | <0.01 | [+0.2593, +0.2745] |

**No.** The CI on `FBG+EWC − EWC` is tight and *excludes* the +0.0124 that FBG delivers
on its own — EWC absorbs the entire benefit. This is mechanistically unsurprising in
hindsight: both are driven by the same diagonal Fisher. EWC penalizes displacement in
high-Fisher directions directly; once movement there is already suppressed, re-gauging
those same directions has nothing left to buy.

And replay dominates the whole field by 26.7 points.

---

## 5. Verdict

**The algorithm is novel, correct, provably free, has a real effect in a regime the
theory predicted in advance — and is practically useless, because a regularizer you
already have absorbs all of it.**

What holds up:

- **Novel.** The category — consolidation by *coordinate choice* rather than by penalty,
  replay, or freezing — appears unoccupied. The closest prior work (ENorm) balances
  norms, not Fisher, single-task, not for CL. Verified by search and by fetching the
  nearest 2026 gauge paper.
- **Correct.** Function preservation to 1.4e-16 in float64 and ≤3.5e-7 at depths 1–8;
  the AM–GM guarantee holds; the solver reaches its unique optimum (headroom → 1.0000);
  the depth-general implementation reproduces the depth-2 one to 4 decimals.
- **Free.** No stored data, no penalty term, no plasticity cost, O(#units) per
  application, and accuracy change at the moment of application measured at exactly 0.
- **A real effect where predicted.** +1.24 points at depth 4 (p<0.01) and +1.16 at
  depth 8 (p<0.05), two independent 30-seed replications, against a *confident* null at
  depth 2 whose CI excludes them. The mechanism said imbalance compounds with depth
  before the measurement was taken, and it did (headroom 0.721 → 0.598).

What kills it:

- **Fully redundant with EWC.** `FBG+EWC − EWC` = −0.0002, CI [−0.0043, +0.0038] — the
  interval excludes FBG's own +0.0124. Both read the same diagonal Fisher, so once EWC
  suppresses movement in high-Fisher directions, re-gauging those directions buys nothing.
- **Dwarfed by replay, and by a tuned EWC.** ER(500) beats the lam=500 EWC by 26.7
  points; a tuned EWC alone recovers +13.4 over finetune against FBG's +1.2.
- **Structurally small.** The rescaling group has one scalar per hidden unit — ~1k degrees
  of freedom against ~270k parameters. There is a ceiling and it is low.
- **The damage model only locates the effect, it does not size it.** A solve promising
  27% damage reduction delivers ~5% of real damage (0.948 measured vs 0.727 predicted).
  Between depths 4 and 8 headroom keeps falling while the accuracy gain does not grow.
  Measured reasons: Adam's per-coordinate displacement is not uniform (p99/median = 6.3×,
  where α=0 assumes 1×), and the diagonal-Fisher quadratic is a crude proxy for forgetting.

**Would I ship it?** No. Not because it does not work — at depth ≥4 it does — but because
its entire benefit is already on the table for anyone running EWC, at no extra cost, and
replay beats both by an order of magnitude.

**What is worth keeping.** Gauge position is a real and, as far as I can tell,
previously unquantified degree of freedom for catastrophic forgetting. Moving a network
to a bad point on its own symmetry orbit costs 1.8 accuracy points (p<0.01) with the
function bit-for-bit untouched. Anyone doing function-preserving weight surgery —
pruning, model merging, quantization, ENorm-style normalization — is silently moving
along this orbit. §4.1 shows the direction is not consequence-free: **ENorm's
ℓ2-balanced gauge is measurably worse for forgetting than leaving the network alone**
(−1.1 points, p<0.05). That is a caution worth publishing even though the algorithm
built on top of it is not.

---

## 6. MFBG — testing the "the group is too small" hypothesis

§5 concluded that FBG is capped by the size of its symmetry group: for ReLU the
layer-local function-preserving maps are exactly the nonnegative monomial matrices
(permutation × positive diagonal), permutations are invisible to a per-coordinate
optimizer, so ~1k degrees of freedom face ~270k parameters. That is a testable
hypothesis, so it was tested.

**A much larger exact group.** Factorize each layer as W = U V with U ∈ R^{m×k},
V ∈ R^{k×n}. Then for **any** G ∈ GL(k),

```
U -> U G ,   V -> G^-1 V
```

leaves W — and therefore the function and every activation — literally unchanged.
That is k² gauge dimensions per layer instead of k: **65,536 instead of 256**. Because
W itself never moves, the layers do not couple, so each solves independently in one shot
(no coordinate descent).

**The objective has a closed form, and it is the matrix AM–GM.** With P = V C Vᵀ,
Q = Uᵀ R U, C = E[‖δ‖²xxᵀ], R = E[‖x‖²δδᵀ]:

```
D(G) = tr(P X^-1) + tr(Q X),         X = G Gᵀ
X*   = Q^{-1/2} (Q^{1/2} P Q^{1/2})^{1/2} Q^{-1/2}
D*   = 2 tr((P Q)^{1/2})   <=   tr(P) + tr(Q)
```

the exact matrix generalization of FBG's scalar 2√(AB) ≤ A+B. Verified: stationarity
to 4.6e-15, optimum matches 2tr((PQ)^{1/2}) to 10 digits, 4000 random probes never beat
it, function preservation 3.3e-16, curvature capture matches brute-force per-sample
gradients to 4e-16, and the predicted damage ratio equals the measured one exactly.

**A failure mode, diagnosed and fixed.** Unclamped, MFBG has a heavy left tail: 5/30
seeds lose 5–18 points while 12/30 gain >2, with 2.5× the control's variance. Cause:
cond(X*) grows 49 → 429 → 1802 → 3983 with depth, so G⁻¹V is badly conditioned in
float32 even though U·V is exact. Bounding cond(X) — the same trust region FBG's
`clamp` already applied to the diagonal case, and justified because the damage model is
a *local* quadratic — removes the tail completely (SD 0.0500 → 0.0169, blow-ups 5/30 → 0/30).

**And then the hypothesis fails.** rotated-MNIST, factorized depth 4, 30 seeds, all arms
on the identical architecture:

| method | gauge dims/layer | predicted damage removed | Δ ACC vs fact-finetune | p |
|---|---|---|---|---|
| MFBG-diag (= FBG's group) | 256 | 4.1% | +0.0057 | n.s. |
| MFBG clamp 2 | 65,536 | 15.3% | +0.0090 | n.s. |
| MFBG clamp 10 | 65,536 | 20.5% | +0.0060 | n.s. |
| MFBG unclamped | 65,536 | 41.5% | −0.0046 | n.s. |
| fact-EWC | — | — | **+0.0228** | **<0.01** |

Head-to-head against its own diagonal subgroup: `MFBG-c10 − MFBG-diag` = **+0.0004**
(t=0.10), `MFBG-c2 − MFBG-diag` = +0.0033 (t=0.94). Both n.s.

**A 10× increase in predicted damage removed buys no additional accuracy.** The group
was not the bottleneck. The bottleneck is the damage model itself — diagonal-Fisher ×
uniform-Adam-step is simply not a faithful predictor of forgetting, and enlarging the
set of coordinates you optimize it over only optimizes a wrong objective more thoroughly.

This is the cleanest negative in the whole project, because it *decouples* the two
explanations: group size and model fidelity were confounded in §5, and this experiment
separates them. Any future attempt down this road has to replace the damage model
first; a bigger symmetry group is demonstrably not enough.

---

## 7. Why none of it worked: the damage model, measured

§5 and §6 both end at the same place — the damage model, not the symmetry group, is
the binding constraint. So the model itself was taken apart. Every Fisher-based
consolidation method stacks the same four approximations:

```
true forgetting = L_old(θ+dθ) − L_old(θ)
  ≈(A1 quadratic)      ½ dθᵀH dθ
  ≈(A2 Fisher=Hessian) ½ dθᵀF dθ
  ≈(A3 diagonal)       ½ Σ F_ii dθ_i²        ← what EWC penalises
  ≈(A4 uniform step)   ½ κ² tr F             ← what FBG/MFBG minimise
```

### 7.1 Which link breaks (40 boundary instances, depth 4)

| predictor | corr with true ΔL | median pred/true |
|---|---|---|
| full 2nd order  `g·dθ + ½dθᵀHdθ` | **+0.366** | 0.84 |
| `½ dθᵀH dθ` (exact Hessian) | +0.142 | 1.52 |
| `½ dθᵀF dθ` | +0.131 | 1.69 |
| `½ Σ F_ii dθ_i²` (EWC's) | **−0.013** | 0.01 |
| `½ κ² tr F` (FBG's) | **+0.040** | 0.01 |

Two separate failures, both large.

**The dropped linear term is not zero.** Laplace/EWC expands around θ\* and discards
`g·dθ` on the grounds that θ\* is a minimum. Measured: `g·dθ` is negative in **40/40**
instances and is 0.46× the size of the quadratic term. Restoring it more than doubles
the correlation (0.142 → 0.366) and fixes the calibration (1.52 → 0.84). It also
predicts, from `−lin/quad` alone, that the old-task loss along `θ+s·dθ` should bottom
out at **s ≈ 0.237** — and the directly measured curve bottoms out at s ≈ 0.25:

| s | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|
| measured ΔL (normalised) | **−0.111** | −0.021 | +0.310 | 1.000 |
| a quadratic bowl at θ\* | +0.062 | +0.250 | +0.562 | 1.000 |

The old task *improves* over the first half of the displacement. No bowl centred at θ\*
produces that.

> **Read this curve narrowly.** It is measured along the straight line
> `θ* + s·dθ`, which is *not* the route Adam takes, and I initially over-read it as
> "the early part of a task is free". Measuring the real Adam iterates on the same
> runs (`free_window.py`, 8 seeds) shows the opposite — normalised to the endpoint,
> the path reaches **+1.223** by s=0.125 and dips below zero in **0/8** seeds against
> the line's **8/8**. Forgetting is front-loaded (peak +0.397, recovering to +0.287):
> the published stability gap (De Lange et al., ICLR 2023, arXiv:2205.13452),
> reproduced. What survives here is the narrow claim the section actually needs —
> the loss is not a quadratic bowl centred at θ\*, so the dropped linear term is
> real — and nothing about an exploitable early window.

**Diagonalising destroys the rest.** `½dθᵀFdθ → ½ΣF_ii dθ_i²` drops the predicted
magnitude to **1% of truth** and the correlation to zero. The diagonal approximation is
only valid for isotropic displacement; the real dθ is a coherent gradient direction that
lives precisely where the diagonal cannot see it.

Two hypotheses were tested and **falsified**: ReLU activation-pattern flips do not
explain the curve shape (flips grow linearly in s and vary only 0.120–0.163 across
instances, against a 4.4× spread in forgetting); and training each task to convergence
shrinks the linear term as predicted (0.48 → 0.22 as epochs go 1 → 10) but does **not**
make the quadratic predictive (corr ≤ 0.3), while forgetting itself nearly doubles.

### 7.2 The ceiling this puts on the whole approach

The best predictor found anywhere in this project explains **13%** of the variance in
real forgetting, and it needs the exact Hessian and the true old-task gradient. The
quantity FBG actually minimises explains **0.2%**. FBG returning ≈0 was not an
implementation failure — it was optimising a number essentially uncorrelated with its
goal.

### 7.3 So why does EWC work? Uniform stiffness is not enough

EWC's own damage model scores −0.013, yet EWC clearly works. If the Fisher carries no
predictive information, uniform stiffness should do just as well. It does not. Sweeping
λ for both to their peaks (depth 4, 10 seeds):

| | peak config | ACC | FGT |
|---|---|---|---|
| finetune | — | 0.5606 | 0.4533 |
| **EWC** (Fisher-weighted) | λ=1e5 | **0.6949** | 0.1546 |
| **L2Anchor** (uniform, Fisher-blind) | λ=1 | 0.6423 | 0.1893 |

Paired peak-vs-peak: **+0.0525 ± 0.0265, t=6.26, 9/10, CI [+0.034, +0.072]**, and EWC's
frontier dominates L2's at every matched forgetting level.

### 7.4 A claim I made here and then had to retract

On the strength of §7.3 I wrote that the Fisher is *"a good relative ranking of which
coordinates to stiffen, and a worthless quantitative predictor"* — i.e. that its
magnitude carries no information and could be thrown away. **That was wrong, and the
test that killed it was my own.**

Replace EWC's weight `F` with monotone transforms, each rescaled to matched mean and
each given its own λ sweep run to an interior peak (depth 4, 20 seeds at the peaks):

| weight | peak λ | ACC | FGT | vs `F`, paired |
|---|---|---|---|---|
| `F^0.5` | 3e4 | **0.7053** | 0.1238 | +0.0036, t=0.74, n.s. |
| `F` (standard EWC) | 1e5 | 0.7017 | 0.1486 | — |
| `F^0.25` | 3e4 | 0.6920 | 0.1171 | −0.0097, t=−1.86, n.s. |
| `rank(F)` (magnitude discarded) | 1e4 | 0.6705 | 0.2265 | **−0.0312, t=−5.71, p<0.01** |
| `F^2` | 1e8 | 0.6875 | 0.1808 | −0.0142, t=−2.75, p<0.05 |
| uniform (`p=0`, §7.3) | 1 | 0.6423 | 0.1893 | −0.0525, p<0.01 |

Discarding the magnitude costs **3.1 points** (1/20 seeds, p<0.01). The exponent has a
broad optimum over p ∈ [0.25, 1] — `F^0.5` beats `F` by +0.0036 with a CI of
[−0.007, +0.014], so it does not beat it — and both extremes hurt: p=0 (−5.3), rank
(−3.1), p=2 (−1.4). **Standard EWC is already at the optimum of this family.** No new
algorithm here.

Note also how the coarse pass misled: at 5 seeds `F^0.5` looked like it dominated
(0.6937 vs 0.6931 at *lower* forgetting). At 20 seeds it is a tie. That is the third
time in this project a promising effect evaporated when n grew, after the +0.6 at 5
seeds (§4.1) and the +3.4 at 2 seeds (§6).

**What actually survives.** The two facts are both real and are not in conflict:

* the Fisher quadratic form predicts the loss increase of an *observed* displacement
  with r = −0.013 (§7.1);
* the Fisher's per-coordinate values are near-optimal as *stiffness weights* (this
  section).

The resolution is not ranking-versus-magnitude. It is that these are different jobs.
Predicting the damage of a displacement you did not choose is not the same problem as
choosing weights that *shape* which displacement happens — EWC never has to forecast
anything, because it changes dθ rather than scoring it.

And that is the precise reason FBG failed. FBG is a *forecasting* method: it computes a
predicted damage and moves to reduce that number, so it inherits the r ≈ 0 accuracy of
the forecast in full. EWC is a *shaping* method and never pays that cost. The gauge
programme picked the one mode of using the Fisher that the Fisher cannot support.

---

## 8. Part II — the memory direction

After §7 closed the Fisher/parameter-space family, the user redirected the
project toward memory mechanisms. The pivot has a measured justification: the
strongest thing §7 established is that *forecasting* forgetting fails (r ≈ 0)
while replay never forecasts — it directly evaluates the old loss on stored
data. Everything below is groundwork measured on the same harness (rotated-
MNIST, depth 4, 10 seeds, paired), building the map before proposing methods.

### 8.1 The exchange rate: EWC ≈ 50 images, at 20× the storage

Sweeping the ER buffer against the tuned EWC from §7.3:

| buffer | ACC | vs tuned EWC (0.6949) |
|---|---|---|
| 20 | 0.6410 | −0.0539, p<0.01 |
| **50** | **0.6953** | **+0.0005, t=0.05 — dead heat** |
| 100 | 0.7474 | +0.0526, p<0.01 |
| 500 | 0.8538 | — |

And the storage accounting kills the usual framing: EWC stores Fisher + anchor
= **801,812 floats**; ER-50 stores **39,200**. Same accuracy, 20.5× the
storage — and the ratio worsens with model size, since the buffer is fixed by
the data while Fisher scales with parameters. "Regularisation is storage-free"
is false at this scale.

### 8.2 The ceiling, and what it is made of

An oracle arm with an unlimited buffer at an *identical replay budget* reaches
**0.9099**. Headroom from ER-50: **+21.5 points** — 1.6× EWC's entire
contribution. (This corrected an earlier over-reading of the smooth buffer
curve as "no special small-buffer regime": the curve is smooth, the distance
to the ceiling is not.)

The oracle confounds unlimited samples with per-task balance, so a balanced
buffer at ER's own storage separates them (random within-task eviction —
deterministic eviction cost 0.9 points and would have confounded the test):

| buffer | total gap | balance | diversity |
|---|---|---|---|
| 50 | 0.2146 | −0.0137 (n.s.) | **0.2282** |
| 200 | 0.1145 | −0.0007 (n.s.) | 0.1153 |
| 500 | 0.0561 | −0.0141 (p<0.05) | 0.0702 |

**Balance contributes ≤ 0 everywhere.** I initially wrote "the entire gap is
distribution coverage" here — §8.4 falsified that, and the corrected
decomposition is given there. What does survive: selection over real samples
(herding, MIR, GSS) adds neither balance (worthless) nor per-slot information
(they still store raw samples), so it remains bounded well below the ceiling.

### 8.3 Condensation: the obvious escape, measured to fail

Gradient-matching condensation (Zhao et al., ICLR 2021, simplified to matching
at the current model state) stores 50 *learned* images instead of 50 real
ones. After fixing two implementation bugs (jointly-optimised sets truncated
by prefix; replay budget not matched to ER), the dose-response over
optimisation steps — same replay path, same storage — is:

| condensation steps | ACC |
|---|---|
| 0 (= balanced real samples) | **0.6975** |
| 100 | 0.6233 |
| 400 | 0.6407 |

**Every step of gradient matching makes the buffer worse** (400 vs 0 steps:
−0.0568, t=−6.76, 0/10), and scale does not rescue it (DC-200 loses to ER-200
by 10.3 points, 0/10). Mechanism: matching at one θ tunes images into
θ-specific gradient-generators rather than data; when the model drifts, they
are worthless. Standard DC matches across random inits, but CL's relevant
future states are the unknowable training trajectory. State-robust
condensation is the open problem; the naive version is worse than nothing.

### 8.4 Attacking the coverage claim (DER arm)

If the gap were really *coverage* and nothing else, then enriching each slot
without adding coverage should buy nothing. DER++-style storage (sample +
logits at storage time, distillation on replay; Buzzega et al., NeurIPS 2020)
tests exactly that — same 50 slots, +10 floats (+1.3% storage) per slot:

| | ACC | vs ER, paired |
|---|---|---|
| DER-50 | **0.7452** | **+0.0499, t=8.33, 10/10, p<0.01** |
| DER-500 | 0.8834 | +0.0296, t=12.03, 10/10, p<0.01 |

**Falsified.** Ten extra floats per slot recover 23% of the 21.5-point gap with
zero added coverage — DER-50 lands at ER-100's level, i.e. logits ≈ a 2×
effective buffer for 1.3% more storage. The corrected decomposition of the
buffer-50 gap:

| component | points | share |
|---|---|---|
| task balance | ≤ 0 | — |
| per-slot information (logits) | +5.0 | 23% |
| residual coverage | ~16.5 | 77% |

Two things follow. First, honestly: DER++ is a published method — this arm is a
calibration point on the yardstick, not a contribution. Second, the direction
it points: the buffer's value is not just *which* samples but *how much
function information rides along with each one*, and the information-per-slot
axis (pixels → +logits → features → compressed features, cf. REMIND, Hayes et
al. 2020) has published points but, as far as I know, no measured frontier in
ACC-per-stored-float. The residual 16.5 points of coverage remains the open
target, and §8.3 shows the naive escape route is worse than nothing.

### 8.5 Attacking the coverage residual: three deaths and an accounting fix

The 16.5-point coverage residual was attacked with a pre-registered kill
criterion: recover ≥25% of it (ER-50 + 4 points = 0.735, n=10 paired, p<0.01)
or abandon. Three attacks, three failures, each with a measured cause:

| attack | ACC | cause of death |
|---|---|---|
| single-state gradient matching (§8.3) | 0.6407 | matches a near-zero, noise-dominated gradient at the fitted state |
| trajectory / neighbourhood matching | 0.64–0.65 | fixes state-robustness, but the matching target is still noise-dominated |
| cross-state feature-prototype matching | 0.6014 | first-order and stable — but collapses within-class variance, the very thing C8 says is missing |
| (real samples, 0 steps) | 0.6975 | — |

Best attempt sits 8+ points below the bar. **Abandoned per pre-registration.**
Pixel-space condensation at this budget appears to need the full Zhao-et-al.
apparatus (fresh-init trajectories, augmentation, per-class batching), which is
both expensive and already-published territory for CL.

**What fell out of the accounting instead.** All storage in this report was
denominated in floats — but MNIST pixels are natively uint8, and `ToTensor` is
just /255. Storing uint8 and dequantising on replay is **bit-identical**, 4×
smaller. Re-denominating the frontier in honest bytes:

| store | bytes | ACC |
|---|---|---|
| ER-50, float32 (as run) | 156,800 | 0.6953 |
| **ER-200, uint8 (bit-identical)** | **156,800** | **0.7954** |
| ER-500, uint8 | 392,000 | 0.8538 |
| DER-500, uint8 + f16 logits | 402,000 | 0.8834 |
| ER-2000, uint8 | 1,568,000 | 0.8913 |
| EWC, Fisher + anchor, float32 | 3,207,248 | 0.6949 |

At ER-50-float32's exact byte budget, ER-200-uint8 is **+10.0 points, free**.
And EWC's 3.2 MB buys deep-ER-4000 territory (>0.89) if spent on a buffer —
EWC is dominated ~20× in byte terms. Like "don't rebuild your optimizer at the
boundary" (C7), this is not an algorithm; it is a benchmark convention hiding a
double-digit win, and any storage-budget comparison that counts slots instead
of bytes is mis-ranking methods.

### 8.6 The last composition, and the final verdict

FBG — the one mechanism this project produced that is both novel and measurably
effective — was killed in §4.6 by absorption into EWC, and the absorption
argument ran through the shared Fisher. Replay reads no Fisher, so the argument
does not transfer, and FBG+ER was untested and unpublished. Pre-registered:
FBGER-50 − ER-50 ≥ +0.008 at p<0.05, n=30 paired, else final no.

| | ΔACC | t | 95% CI | seeds |
|---|---|---|---|---|
| FBGER-50 − ER-50 | −0.0018 | −0.31 | [−0.0136, +0.0101] | 13/30 |
| FBGER-500 − ER-500 | +0.0028 | 0.96 | [−0.0032, +0.0087] | 18/30 |

**FAIL — abandoned per pre-registration.** FBG adds nothing on top of replay
either. The likely mechanism, in hindsight: replay keeps old-task gradients
flowing, which keeps Adam's own second moment (a free running Fisher, C7)
calibrated on the protected coordinates — the balance FBG would impose is
maintained dynamically by the replayed gradients themselves.

### 8.7 The scale pivot: where condensation finally works — and is already taken

C9's autopsy said pixel condensation dies of model drift. A frozen pretrained
backbone removes the drift by construction, so the pivot harness is split
CIFAR-100 (10 tasks, class-incremental, single head) over frozen ImageNet
ResNet-18 features, extracted once and cached — runs cost what the MNIST
harness cost, same paired-seed discipline.

Pre-registered question: can O(d)-per-class Gaussian memory (mu, diag sigma^2,
f16 — 2,048 B/class, 204,800 B for all of CIFAR-100) replace O(n*d) sample
buffers? Bar: beat the byte-matched featER-200 by >= +2.0 (n=10, p<0.01) and
reach >= 90% of the full-feature oracle.

| arm | bytes | final ACC |
|---|---|---|
| head-finetune | 0 | 0.0884 |
| featER-200 (byte-matched) | 205,200 | 0.3080 |
| featER-5000 | 5,130,000 | 0.5925 |
| **gauss** | **204,800** | **0.5781** |
| feat-oracle | 102,400,000 | 0.6143 |

**PASS — the first of the project.** gauss − featER-200 = **+0.2701 ± 0.0098,
t=86.8, 10/10**; gauss/oracle = **0.941**. In byte terms the Gaussian summary
matches a 25× larger sample buffer, and sits 3.6 points under an oracle that
stores 500× more. Distribution-level memory is exactly what C8 said was
missing, and in a frozen space it works.

**And the novelty check kills the claim, §1-style.** Per-class Gaussian
feature replay on a frozen backbone is occupied territory: PASS (Zhu et al.,
CVPR 2021 — prototypes + Gaussian noise), Deep SLDA (Hayes & Kanan, 2020 —
streaming class means + shared covariance on frozen features), Generative
Feature Replay (Liu et al., 2020), and most directly Prototype Latent World
Model Replay (arXiv:2606.29465 — frozen encoder, per-class prototype-centred
distributions with class-specific variances). So the honest classification of
this PASS: a **reproduction and byte-honest quantification of a known effect
family**, not a new algorithm. What the pre-registration bought is that the
claim died at the correct stage — after replication, at the novelty gate —
rather than being shipped.

What remains genuinely open on this harness: the 3.6-point gauss→oracle
residual (the non-Gaussianity of class-conditional features), and whether any
fixed-byte summary richer than a diagonal Gaussian closes it — with the
warning that full-covariance (FeCAM) and mixture directions also have
published neighbours.

### 8.8 The residual, dissected: rank-16 Gaussians ARE the oracle

What is the 3.6-point gauss→oracle residual made of? A rank sweep answers it —
per-class (μ, top-r eigenpairs, diagonal residual), sampled exactly like §8.7's
diagonal Gaussian, 10 seeds paired:

| memory | bytes | ACC | gap closed |
|---|---|---|---|
| diag Gaussian | 204,800 | 0.5781 | — |
| rank-4 | 615,200 | 0.6037 | 70.5% (t=10.0, 10/10) |
| **rank-16** | **1,846,400** | **0.6141** | **99.3% (t=14.9, 10/10)** |
| rank-64 | 6,771,200 | 0.6122 | 94.1% (saturated) |
| full-feature oracle | 102,400,000 | 0.6143 | 100% |

`gauss-r256 − oracle = −0.0040, t=−1.95, n.s.` — statistically indistinguishable.

Two conclusions, both measured:

* **The residual is entirely second-moment structure, saturating at rank ≈ 16.**
  For training a linear head, the class-conditional distribution of frozen
  ResNet-18 features contains no usable information beyond (μ, 16 eigenpairs,
  diagonal residual): the non-Gaussianity of these features is worth **zero
  points**. 18 KB per class is the whole distribution.
* **The byte frontier on this harness ends at 55×**: rank-16 ties the oracle at
  1/55 its storage. Combined with §8.7 this closes the memory question for the
  frozen-backbone regime: diag Gaussian = 94% of oracle at 1/500 bytes,
  rank-16 = 100% at 1/55.

Novelty position, consistent with §8.7: covariance-based class memories are
occupied (FeCAM's Mahalanobis classification, Gaussian-sampling replay
variants); the contribution-shaped part is the **saturation measurement** —
where the information runs out, in bytes — not the mechanism.

### 8.9 Scope corrections from the explore campaign (branch `explore/head-capacity`)

Two boundary measurements, run under Rigor-Explore discipline (frozen campaign,
pre-registered interpretation gates, candidate-only lane; artifacts in
`explore_outputs/`), correct the scope of §8.8:

**The saturation claim is a linear-head statement.** Under a 2-layer MLP head
(the single varied factor, n=10 paired): real features gain nothing
(mlp-oracle − linear-oracle = +0.0043, n.s. — the backbone is the ceiling),
but Gaussian approximation error is *amplified* — diag costs 11.2 pts under
MLP vs 3.6 linear; rank-16 closes 87.7% of the gap vs 99.3% linear
(mlp-r16 − mlp-oracle = −0.0139, t=−4.48, p<0.01). Measured design rule:
with distributional memory, use the smallest head that reaches the ceiling —
excess capacity only mines the memory's approximation error.

**The spectral knee over-budgets by 10×.** On the same cached features,
accuracy saturates at rank ~16 while the 95%-variance knee sits at rank ~162;
rank 16 holds 51.9% of the variance but 99.4% of the accuracy. This also
falsifies Part I's extrapolation that low-variance directions carry the
discriminative information — in frozen pretrained features the opposite holds.
Open (Card D, not yet run): whether a cheap statistic exists that predicts the
saturation rank across backbones, so memory budgets can be set without running
CL at all.

### 8.10 Campaign D: the saturation law across backbones

Pre-registered on `explore/saturation-law` before extraction; three frozen
backbones, identical protocol, 10 seeds paired, linear probe.

| backbone | d | diag | r4 | r16 | r64 | oracle | r16 closure |
|---|---|---|---|---|---|---|---|
| R18 | 512 | 0.5781 | 0.6037 | 0.6141 | 0.6122 | 0.6143 | 99.3% |
| R50 | 2048 | 0.6331 | 0.6648 | 0.6791 | 0.6793 | 0.6849 | 88.8% |
| ViT-B/16 | 768 | 0.7187 | 0.7632 | 0.7727 | 0.7762 | 0.7808 | 87.0% |

**Gate D1 — PASS, and the effect grows with capacity.** The 95%-variance
spectral knee over-budgets the accuracy-saturation rank by **10.1× (R18),
15.6× (R50), 13.5× (ViT)**. Budgeting class memory from the eigenspectrum is
wrong on every backbone tested, and worst on the largest.

**Gate D2 — rank saturates at ~16 everywhere; what survives is not a rank
deficit.** Going r16 → r64 buys nothing on R18 (−0.0019, n.s.) or R50
(+0.0002, n.s.) and only +0.0035 on ViT. But the residual to the oracle
persists and is backbone-dependent: **r64 − oracle** = −0.0021 (n.s.) on R18,
−0.0056 (p<0.01) on R50, −0.0046 (p<0.01) on ViT. So the §8.8 result — a
rank-16 Gaussian *is* the oracle — is **R18-specific**. On larger backbones a
~0.5-point gap survives that *more rank cannot close*, i.e. it is a
**Gaussian-family** limit, not a covariance-rank limit: those features carry
genuine non-Gaussian class structure worth about half a point.

Byte frontier at saturation: R18 1.85 MB vs 102 MB oracle (55×); R50 7.4 MB vs
410 MB (55×); ViT 2.8 MB vs 154 MB (55×) — the compression ratio is
strikingly constant, while the *quality* attainable at that ratio is not.

**Scope discipline.** D2 was pre-registered as a consistency check, not a
fitted predictor (n = 3 backbones). What is established: the spectral knee is
the wrong budget rule (D1, three backbones, ratios 10–16×). What is not: any
formula predicting the saturation rank. That remains future work, and the
§8.9/8.10 head- and backbone-scoping shows why single-setting claims here
should be distrusted by default.

### 8.11 Campaign E: the residual is not multimodality

Campaign D left a ~0.5-point residual on R50/ViT that more covariance rank
cannot close — a Gaussian-family limit. The obvious candidate is multimodal
class-conditionals. Pre-registered bar: a per-class diagonal GMM at byte
parity with rank-16 beats it by >= +0.003, p<0.01, on either backbone.
(Mechanism is published — Continual GMM Distribution Modeling; arXiv:2307.04094;
multi-prototype latent replay — so this is a measurement, not a proposal.)

| backbone | rank-16 | GMM k=4 | k=8 | k=16 | oracle |
|---|---|---|---|---|---|
| R50 | **0.6791** (7.4 MB) | 0.6409 | 0.6443 (6.6 MB) | 0.6510 (13.1 MB) | 0.6849 |
| ViT-B/16 | **0.7727** (2.8 MB) | 0.7508 | 0.7583 (2.5 MB) | 0.7633 (4.9 MB) | 0.7808 |

**FAIL, decisively and in the wrong direction.** At byte parity the mixture
loses 3.5 points on R50 and 1.5 on ViT (0/10 seeds, p<0.01); doubling its
budget to k=16 still leaves it 2.8 and 0.9 points behind. The bar was +0.003;
the measurement is −0.035.

Mechanically this is coherent: every mixture component here is diagonal, so
the model approximates the class distribution with axis-aligned blobs, whereas
rank-16 spends its bytes directly on the leading correlation directions. **At
fixed storage, correlation structure is worth far more than modal structure.**

The residual's candidate explanations are now down to heavy tails / skew
(non-Gaussian but unimodal) and inter-class structure; both untested.

### 8.12 The shape of the residual: the Gaussian assumption degrades down the spectrum

Campaign E ruled out multimodality, leaving heavy tails/skew. Measuring
class-conditional moments in each class's own eigenbasis, by spectral band
(excess kurtosis, mean over 100 classes):

| backbone | dirs 0--4 | 4--16 | 16--64 | 64--256 |
|---|---|---|---|---|
| R18 | −0.232 | +0.207 | **+0.398** | +0.136 |
| R50 | −0.332 | +0.256 | **+0.638** | +0.468 |
| ViT-B/16 | −0.413 | +0.217 | **+0.781** | +0.427 |

**The leading directions are Gaussian-or-lighter-tailed; non-Gaussianity peaks
exactly in the 16--64 band the memory discards, and it is largest on the two
backbones that show a residual.** This explains both campaign-D findings with
one mechanism: rank-16 works because it captures precisely the subspace where
the Gaussian model is valid, and more rank cannot close the residual because
each direction added past ~16 is *less* Gaussian than the last — the model
degrades exactly where it would have to extend. The residual is therefore not
addressable by any richer *Gaussian* memory, at any rank.

**A discarded probe, reported for the record.** A logistic real-vs-sampled
discriminator was also run. In the raw feature space it returned AUCs
systematically *below* 0.5 (0.27--0.41) — an artifact of ~500 real samples per
class against $d=512$--$2048$, where the probe overfits a non-generalising
direction; the real-vs-real null control passes at 0.476 and does not catch
this. Restricted to 16-d subspaces it becomes well-posed and gives kept-16
$\approx$ 0.468 against a 0.476 null, i.e. indistinguishable — but the
discarded-subspace figure (0.415--0.429) still sits below the null, so the
probe retains a systematic bias and no claim is made from it. The moment
statistics above are the reliable measurement.

### Final verdict of the algorithm search

Fifteen candidate mechanisms were proposed and eliminated by measurement across
this project. The reconciled, one-per-intervention ledger is in
[`METHODS_ATTEMPTS.md`](METHODS_ATTEMPTS.md): REC, CLASP, TARC; FBG, periodic
regauging, MFBG, FBG+EWC, Fisher-transformed EWC, β₂ control, delayed onset,
and optimizer-state reset; three condensation variants; and FBG+ER. **None
cleared its pre-registered bar. The final answer to "is there a novel algorithm
with a positive result" is no.**

What the search produced instead is the map: the damage-model autopsy (§7),
the exchange rate (EWC ≈ 50 images at 20× the storage), the ceiling
decomposition (balance ≤ 0, per-slot information 23%, coverage 77%), two
benchmark-convention fixes worth +1.9 and +10 points (optimizer persistence,
byte-honest buffers), and one dissociation (Fisher works as stiffness, fails
as forecast — because EWC shapes and never predicts). Every number in this
report reconciles against raw results, every retraction is left visible, and
every kill criterion was written down before the experiment ran.

## 9. Repo map

```
clbench/fbg.py              FBG: solver, applier, learners, and the two controls
clbench/baselines.py        finetune / online EWC / ER, shared-head routing
clbench/{data,models,harness,metrics}.py
experiments.py              main benchmark (--bench, --depth, --seeds, --methods)
diagnose.py                 paired single-boundary test, damage-model check
causal_gauge.py             injected-gauge causal control (A/B/C arms)
selfbalance.py              headroom vs training step, Adam vs SGD
depth_sweep.py              headroom vs depth, function-preservation at depth
test_gauge_algebra.py       exact float64 algebra
test_gauge.py               T1-T4 function/damage/mass consistency
test_gauge_direction.py     solver-applier agreement (catches sign errors)

clbench/gauge_gl.py         MFBG: factorized arch, GL(k) closed form, controls
experiments_gl.py           factorized benchmark + clamp sweep
test_gl_gauge.py            G1-G4: function preservation, curvature capture,
                            predicted-vs-autograd Fisher trace, real damage drop

damage_model.py             A1-A4: which approximation in the chain breaks
free_window.py              LINE vs PATH: the stability gap, reproduced
boundary_transient.py       keep-vs-reset Adam state at the boundary
clbench/condense.py         gradient-matching condensation (measured harmful)
clbench/baselines.py        + ReplayOracle / ReplayBalanced / DERReplay /
                            Beta2CL arms
clbench/pretrained.py       frozen ResNet-18 feature cache, split CIFAR-100
clbench/feat_learners.py    feature-space learners incl. GaussReplay
experiments_feat.py         the pre-registered frozen-backbone benchmark
flip_hypothesis.py          ReLU activation-flip hypothesis (falsified)
linear_term.py              the dropped g.dtheta term, and the vertex prediction
clbench/baselines.py        L2Anchor + EWCTransform: the Fisher-blind and
                            monotone-transform controls for EWC
```

## 10. Sources

- [CorInfoMax — Self-Supervised Learning with an Information Maximization Criterion (NeurIPS 2022)](https://arxiv.org/abs/2209.07999)
- [Overcoming Catastrophic Forgetting by Neuron-level Plasticity Control (AAAI-20)](https://arxiv.org/pdf/1907.13322)
- [Equi-normalization of Neural Networks (ICLR 2019)](https://arxiv.org/pdf/1902.10416)
- [Dead-Direction Conditioners: Gauge-Equivariant Preconditioning for Deep Networks](https://arxiv.org/html/2606.29176)
- [Scale redundancy and soft gauge fixing in positively homogeneous neural networks](https://www.arxiv.org/pdf/2602.14729)
- [Fisher-Geometric Sharpness and the Implicit Bias of SGD toward Flat Minima](https://arxiv.org/abs/2606.20469)
- [Overcoming catastrophic forgetting in neural networks (EWC, PNAS 2017)](https://www.pnas.org/doi/10.1073/pnas.1611835114)
- [Rotate your Networks: Better Weight Consolidation and Less Catastrophic Forgetting (ICPR 2018)](https://arxiv.org/abs/1802.02950)
