# Idea cards — ranked, candidate-only

Hard gates per `idea-evaluation-framework.md`; provenance per field noted
inline (campaign | repo-analysis | lookup-cache | smoke).

## Card A — head-capacity boundary of the rank-16 saturation claim  ← SELECTED

**Single variable**: classifier head architecture (linear → 2-layer MLP, 512
hidden, ReLU). Everything else frozen: features, splits, replay budget,
memory forms, epochs, optimiser.

**Question**: §8.8 measured "class-conditional non-Gaussianity of frozen R18
features is worth zero" *for a linear head*. A nonlinear head can in principle
exploit higher-order structure that a Gaussian summary destroys. Does
gauss-r16 still tie the oracle when the head can use that structure?

**Pre-registered interpretation gates** (boundary measurement — both outcomes
reportable, neither is an "improvement" claim):
- mlp(gauss-r16) − mlp(oracle) n.s. at n=10 → saturation claim GENERALISES
  beyond linear heads (strengthens §8.8 substantially).
- gap ≥ 1.0 pt, p<0.01 → measured ONSET of higher-order information; report
  its size and byte-price implications.
- Secondary readout: mlp(oracle) − linear(oracle) quantifies what the linear
  head left on the table (context for all §8 numbers).

**Gates**: baseline gate = proceed (repo-analysis). single_variable_fit 1.0.
interface_fit 1.0 (FeatHead already isolates the head; one constructor arg).
patch_surface ~0.1 (one class + method registry). dependency_drag 0.
eval_risk 0.2 (same harness, same metric; MLP head adds optimisation variance
— mitigated by same epochs/lr for all arms and paired seeds).
short_run_feasibility: smoke = 1 seed, ~3 min (smoke-validation-policy).
expected_upside high; innovation_story: saturation frontier as a function of
head capacity — measurement-shaped, consistent with PAPER.md §6.
source_support: PASS/SLDA/FeCAM line trains linear/Bayes heads on Gaussian
memories (lookup-cache); none reports the head-capacity boundary.

## Card B — estimation robustness: samples-per-class at statistics time

Single variable: per-class sample count used to estimate (μ, Σ_r) — 500 → 50
→ 10 (few-shot boundary). Gates pass; eval_risk 0.3 (shrinkage confound —
would need a jitter/shrinkage control arm). RANKED 2nd: run only if budget
remains after Card A.

## Card C — task granularity: 100 tasks × 1 class

Single variable: split granularity. single_variable_fit 0.6 — epochs-per-task
and head-update schedule partially confound; needs a schedule-matched control.
RANKED 3rd; out of budget this campaign.
