"""Benchmark for the GL(k) gauge (MFBG) on the factorized architecture.

All arms share the SAME factorized architecture, so the comparison isolates
the gauge and not the factorization:

  fact-finetune  no gauge at all                      (control for factorizing)
  MFBG           optimal GL(k) gauge                  (the method)
  MFBG-diag      the diagonal subgroup = FBG's group  (control for group size)
  MFBG-random    random gauge, matched spectrum       (control for the objective)
  fact-EWC       online EWC on the same architecture  (reference)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import time

import torch

from clbench.baselines import EWC
from clbench.data import rotated_mnist, split_mnist
from clbench.gauge_gl import (FactorizedFinetune, FactorizedMLP, MFBG,
                              MFBGDiag, MFBGRandom)
from clbench.harness import run_sequence, set_seed

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

METHODS = {
    "fact-finetune": (FactorizedFinetune, {}),
    "MFBG":          (MFBG, {}),
    "MFBG-c2":       (MFBG, {"clamp": 2.0}),
    "MFBG-c3":       (MFBG, {"clamp": 3.0}),
    "MFBG-c10":      (MFBG, {"clamp": 10.0}),
    "MFBG-diag":     (MFBGDiag, {}),
    "MFBG-random":   (MFBGRandom, {}),
    "fact-EWC":      (EWC, {"lam": 500.0}),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="rotated", choices=["split", "rotated"])
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--methods", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    names = args.methods.split(",") if args.methods else list(METHODS)
    res: dict[str, list[dict]] = {n: [] for n in names}

    for seed in range(args.seeds):
        if args.bench == "split":
            tasks = build = split_mnist(root="./data", seed=seed)
            mkw, shared = dict(heads=5, head_dim=2, depth=args.depth), False
        else:
            tasks = rotated_mnist(root="./data", seed=seed)
            mkw, shared = dict(heads=1, head_dim=10, depth=args.depth), True
        for name in names:
            cls, kw = METHODS[name]
            set_seed(seed)
            model = FactorizedMLP(**mkw)
            learner = cls(model, DEVICE, epochs=args.epochs,
                          shared_head=shared, **kw)
            t0 = time.time()
            r = run_sequence(learner, tasks, verbose=False)
            r["seed"] = seed
            if getattr(learner, "gauge_log", None):
                r["damage_ratios"] = [g["damage_ratio"] for g in learner.gauge_log]
            res[name].append(r)
            print(f"  seed {seed} {name:14s} ACC {r['ACC']:.4f} "
                  f"FGT {r['FGT']:.4f}  ({time.time()-t0:.0f}s)")

    print(f"\n=== {args.bench}-MNIST, FACTORIZED depth {args.depth}, "
          f"{args.seeds} seeds ===")
    A = {n: [r["ACC"] for r in sorted(res[n], key=lambda r: r["seed"])]
         for n in names}
    for n in names:
        print(f"{n:15s} ACC {st.mean(A[n]):.4f} +/- "
              f"{st.stdev(A[n]) if len(A[n]) > 1 else 0:.4f}")

    if "fact-finetune" in names:
        print(f"\npaired vs fact-finetune:")
        for n in names:
            if n == "fact-finetune":
                continue
            d = [x - y for x, y in zip(A[n], A["fact-finetune"])]
            k = len(d)
            m, sd = st.mean(d), (st.stdev(d) if k > 1 else 0.0)
            se = sd / math.sqrt(k) if sd else 0.0
            t = m / se if se else 0.0
            sig = "<0.01" if abs(t) > 2.98 else ("<0.05" if abs(t) > 2.14 else "n.s.")
            print(f"  {n:14s} {m:+.4f} +/- {sd:.4f}  t={t:6.2f} {sig:>6s}  "
                  f"{sum(v>0 for v in d):2d}/{k}")

    for n in names:
        rr = res[n][0].get("damage_ratios")
        if rr:
            print(f"\n{n} per-solve damage ratio (seed 0): "
                  f"{[round(x,3) for x in rr[:8]]}")

    out = args.out or f"results_gl_{args.bench}_d{args.depth}.json"
    json.dump({n: {"ACC": A[n], "runs": res[n]} for n in names},
              open(out, "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
