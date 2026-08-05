# Measurements That Re-Rank Continual Learning

An experiment-driven continual-learning (CL) research artifact by **Weichen
Ko**. This repository began as a search for a genuinely new anti-forgetting
algorithm. It does **not** claim to have found one. Instead, it records the
candidate mechanisms, pre-registered tests, negative results, benchmark
corrections, and the resulting design constraints.

The central result is a useful negative one: a method can minimise a
Fisher-based forecast of forgetting exactly and still fail, because that
forecast has almost no correlation with realised forgetting. In this project,
tuned EWC helps by *shaping* optimisation trajectories rather than by
accurately predicting damage.

## What this repository establishes

| Finding | Evidence and scope |
|---|---|
| **Fifteen candidate mechanisms did not become a useful new CL algorithm.** | Three were stopped by novelty/feasibility review; the remaining candidates were rejected by pre-registered empirical tests. The complete accounting is in [METHODS_ATTEMPTS.md](METHODS_ATTEMPTS.md). |
| **FBG is novel and has a small standalone effect, but is not deployable.** | Fisher-Balanced Gauge gains +1.24 ACC points over finetuning at depth 4, but adds −0.0002 over tuned EWC and −0.0018 over ER-50. |
| **The usual Fisher damage story is not predictive.** | Across measured task boundaries, EWC's diagonal-Fisher quadratic has correlation approximately zero with realised old-task loss. |
| **Memory must be priced in bytes, not slots.** | On the MNIST harness, storing pixels as `uint8` makes ER-200 byte-identical in fidelity and equal in bytes to an ER-50 `float32` buffer, recovering about ten ACC points. |
| **Naive dataset condensation loses to real replay.** | Single-state gradient matching is state-specific and noise-dominated; trajectory-robust and prototype variants remain below the real-sample baseline. |
| **Frozen-feature class memory has a small effective rank.** | On split CIFAR-100 with frozen ImageNet features, rank-16 Gaussian class memory reaches the effective memory ceiling at roughly 1/55 of full-feature-oracle storage on ResNet-18. Across R18, R50, and ViT-B/16, the usual 95%-variance spectral knee over-budgets memory rank by 10--16x. This is a measurement of an existing method family, not a novel algorithm. |

## Honest status

The project answer to “did we find a novel algorithm with a positive,
practically useful result?” is **no**.

The useful outputs are a falsified damage-model explanation, byte-honest
memory frontiers, the decomposition of replay value into coverage and
information-per-slot, and clearly scoped measurements of Gaussian feature
memory. Claims that did not survive later experiments remain visible in the
[lab report](REPORT.md).

## Repository map

| Path | Purpose |
|---|---|
| [REPORT.md](REPORT.md) | Full lab report: protocols, raw statistics, pre-registered bars, retractions, and interpretation. |
| [METHODS_ATTEMPTS.md](METHODS_ATTEMPTS.md) | Auditable ledger of all 15 candidate mechanisms and why each stopped. |
| [PAPER.md](PAPER.md) | Plain-text manuscript overview. |
| [paper/main.pdf](paper/main.pdf) | JMLR-format paper PDF. |
| [paper/main.tex](paper/main.tex) | Paper source and bibliography. |
| `clbench/` | Benchmarks, learners, FBG/MFBG implementations, replay, condensation, and frozen-feature memory implementations. |
| `experiments.py` | MNIST algorithm-search benchmark. |
| `experiments_feat.py` | Frozen-backbone split-CIFAR-100 memory benchmark. |
| `results_*.json`, `explore_outputs/` | Immutable experiment outputs and campaign artifacts. |

## Setup

The code is a compact research harness, not a packaged library. It needs
Python 3.10+ and PyTorch with torchvision. A CPU runs the code; Apple Silicon
uses MPS automatically when available.

```bash
git clone https://github.com/vito1317/continual-learning-measurements.git
cd continual-learning-measurements

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy
```

MNIST and CIFAR-100 are downloaded on first use into `./data/`, which is
intentionally excluded from version control. Frozen ImageNet weights are also
downloaded by torchvision on first feature extraction.

## Reproduce a quick MNIST run

```bash
python smoke_test.py
```

For a small paired rotated-MNIST comparison:

```bash
python experiments.py \
  --bench rotated \
  --depth 4 \
  --epochs 2 \
  --seeds 3 \
  --methods finetune,EWC,FBG,FBG+EWC \
  --out reproduction_rotated.json
```

The script writes mean ACC/FGT and per-seed runs to the requested JSON file.
Published conclusions use the larger, paired multi-seed campaigns already
stored in the repository; do not interpret a three-seed smoke run as a result.

## Reproduce frozen-feature memory measurements

The following command downloads CIFAR-100 and ImageNet-pretrained
ResNet-18 weights once, caches its features in `data/cifar100_r18.pt`, then
runs the byte-accounted comparison:

```bash
python experiments_feat.py \
  --backbone r18 \
  --epochs 3 \
  --seeds 10 \
  --methods featER-200,gauss,gauss-r16,feat-oracle \
  --out reproduction_features_r18.json
```

Other cached backbone choices are `r50` and `vitb16`. The scripts report stored
bytes next to accuracy; comparisons should preserve this accounting.

## Paper

The compiled paper is available at [paper/main.pdf](paper/main.pdf). To rebuild
it with Tectonic:

```bash
cd paper
tectonic main.tex
```

The document uses the maintained CTAN `jmlr` class. See
[paper/README.md](paper/README.md) for source-level notes.

## Citation

If you build on the measurements or reuse the harness, please cite the paper
source in this repository until archival publication metadata is available:

```bibtex
@article{ko2026measurements,
  author  = {Weichen Ko},
  title   = {Measurements That Re-Rank Continual-Learning Methods: An Autopsy
             of the Damage Model, the Byte Price of Regularisation, and Where
             Class-Memory Information Runs Out},
  year    = {2026},
  note    = {Independent research artifact}
}
```

## Reproducibility notes

- Each principal claim is linked to a checked-in JSON result; the full
  provenance map is in [REPORT.md](REPORT.md).
- Data, pretrained weights, and virtual environments are intentionally ignored
  by Git. No raw training data are committed.
- The reported algorithmic verdict is negative by design: do not use the
  Gaussian-replay measurements to imply a new memory algorithm, since that
  family has established prior art.
