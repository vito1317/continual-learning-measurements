"""Split CIFAR-100, frozen ResNet-18 features, class-incremental, 10 tasks.

The pre-registered question (the condensation question at the scale where it
is well-posed): can O(d)-per-class Gaussian memory replace O(n*d) sample
buffers once the feature space is frozen?

  success bar : GaussReplay (204,800 B fixed) beats the byte-matched FeatER-200
                (205,200 B) by >= +2.0 points final ACC, n=10 paired, p<0.01,
                AND reaches >= 90% of FeatOracle's final ACC.
  else        : the Gaussian summary is not a condensation win; report as-is.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import time

import torch

from clbench.feat_learners import (FeatER, FeatOracle, GaussLowRank,
                                   GaussMixture, GaussReplay, HeadFinetune,
                                   StudentTResidualLowRank,
                                   TailSpectralQuantileReplay,
                                   QueryEvokedComplementaryMemory)
from clbench.harness import set_seed
from clbench.pretrained import split_cifar100_feat

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

METHODS = {
    "head-finetune": (HeadFinetune, {}),
    "featER-50":     (FeatER, {"buffer_size": 50}),
    "featER-200":    (FeatER, {"buffer_size": 200}),
    "featER-1000":   (FeatER, {"buffer_size": 1000}),
    "featER-5000":   (FeatER, {"buffer_size": 5000}),
    "gauss":         (GaussReplay, {}),
    "gauss-r4": (GaussLowRank, {"rank": 4}),
    "gauss-r16": (GaussLowRank, {"rank": 16}),
    "student-t-r16": (StudentTResidualLowRank, {"rank": 16}),
    "tsqr-r16": (TailSpectralQuantileReplay, {"rank": 16}),
    "qecm-r12a4": (QueryEvokedComplementaryMemory, {"rank": 12}),
    "gauss-r64": (GaussLowRank, {"rank": 64}),
    "gauss-r256": (GaussLowRank, {"rank": 256}),
    "gmm-k4": (GaussMixture, {"k_comp": 4}),
    "gmm-k8": (GaussMixture, {"k_comp": 8}),
    "gmm-k16": (GaussMixture, {"k_comp": 16}),
    "feat-oracle":   (FeatOracle, {}),
    "mlp-gauss":     (GaussReplay, {"head_hidden": 512}),
    "mlp-gauss-r16": (GaussLowRank, {"rank": 16, "head_hidden": 512}),
    "mlp-oracle":    (FeatOracle, {"head_hidden": 512}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--methods", default="")
    ap.add_argument("--backbone", default="r18")
    ap.add_argument("--out", default="results_feat.json")
    args = ap.parse_args()

    names = args.methods.split(",") if args.methods else list(METHODS)
    res = {n: [] for n in names}

    for seed in range(args.seeds):
        tasks = split_cifar100_feat(seed=seed, backbone=args.backbone)
        dim = tasks[0]["Xtr"].shape[1]
        for name in names:
            cls, kw = METHODS[name]
            set_seed(seed)
            learner = cls(DEVICE, epochs=args.epochs, dim=dim, **kw)
            t0 = time.time()
            anytime = []
            for t, task in enumerate(tasks):
                learner.observe_task(t, task["Xtr"], task["ytr"], task["seen"])
                anytime.append(learner.evaluate(
                    task["Xte_seen"], task["yte_seen"], task["seen"]))
            res[name].append({"seed": seed, "final": anytime[-1],
                              "anytime": anytime,
                              "avg_anytime": st.mean(anytime),
                              "bytes": learner.stored_bytes()})
            print(f"  seed {seed} {name:14s} final {anytime[-1]:.4f} "
                  f"avg {st.mean(anytime):.4f} "
                  f"bytes {learner.stored_bytes():,}  ({time.time()-t0:.0f}s)",
                  flush=True)

    print(f"\n=== split CIFAR-100, frozen {args.backbone} features, class-IL, "
          f"{args.seeds} seeds ===")
    A = {n: [r["final"] for r in sorted(res[n], key=lambda r: r["seed"])]
         for n in names}
    for n in names:
        by = res[n][0]["bytes"]
        print(f"{n:14s} final {st.mean(A[n]):.4f} +/- "
              f"{st.stdev(A[n]) if len(A[n]) > 1 else 0:.4f}   bytes {by:,}")

    if "gauss" in names and "featER-200" in names:
        d = [a - b for a, b in zip(A["gauss"], A["featER-200"])]
        n = len(d)
        m, sd = st.mean(d), (st.stdev(d) if n > 1 else 0.0)
        t = m / (sd / math.sqrt(n)) if sd else 0.0
        print(f"\nPRE-REGISTERED: gauss - featER-200 (byte-matched): "
              f"{m:+.4f} +/- {sd:.4f}  t={t:.2f}  {sum(v>0 for v in d)}/{n}")
        if "feat-oracle" in names:
            frac = st.mean(A["gauss"]) / st.mean(A["feat-oracle"])
            print(f"gauss / oracle = {frac:.3f}  (bar: >=0.90)")
            ok = m >= 0.02 and t > 2.821 and frac >= 0.90
            print(f"verdict: {'PASS' if ok else 'FAIL'}")

    json.dump(res, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
