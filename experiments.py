"""Main benchmark: FBG vs baselines and controls, multi-seed.

Protocols
  split-MNIST   5 binary tasks, multi-head (task-incremental)
  rotated-MNIST 5 rotations, single shared head (domain-incremental)
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time

import torch

from clbench.baselines import (Beta2CL, EWC, EWCTransform, Finetune,
                               DERReplay, L2Anchor, Replay, ReplayBalanced,
                               ReplayOracle)
from clbench.condense import CondensedReplay
from clbench.data import rotated_mnist, split_mnist
from clbench.fbg import (FBG, FBG_ER, FBG_EWC, EWCNoGauge, NormGauge,
                         RandomGauge)
from clbench.harness import run_sequence, set_seed
from clbench.models import MLP

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

METHODS = {
    "finetune":     (Finetune,   {}),
    "EWC":          (EWC,        {"lam": 500.0}),
    "L2-0.003":    (L2Anchor,   {"lam": 0.003}),
    "L2-0.01":     (L2Anchor,   {"lam": 0.01}),
    "L2-0.03":     (L2Anchor,   {"lam": 0.03}),
    "L2-0.1":      (L2Anchor,   {"lam": 0.1}),
    "L2-0.3":      (L2Anchor,   {"lam": 0.3}),
    "EWC-50":      (EWC,        {"lam": 50}),
    "EWC-200":     (EWC,        {"lam": 200}),
    "EWC-2000":    (EWC,        {"lam": 2000}),
    "EWC-10000":   (EWC,        {"lam": 10000}),
    "L2-1":        (L2Anchor,   {"lam": 1}),
    "L2-3":        (L2Anchor,   {"lam": 3}),
    "L2-10":       (L2Anchor,   {"lam": 10}),
    "L2-30":       (L2Anchor,   {"lam": 30}),
    "EWC-30000":   (EWC,        {"lam": 30000}),
    "EWC-100000":  (EWC,        {"lam": 100000}),
    "EWC-300000":  (EWC,        {"lam": 300000}),
    "EWC-1e+06":   (EWC,        {"lam": 1000000}),
    "EWC-1000000": (EWC,        {"lam": 1000000}),
    "Tp0.25-10000": (EWCTransform, {"mode": "pow", "p": 0.25, "lam": 10000}),
    "Tp0.5-10000": (EWCTransform, {"mode": "pow", "p": 0.5, "lam": 10000}),
    "Tp1-10000": (EWCTransform, {"mode": "pow", "p": 1.0, "lam": 10000}),
    "Tp2-10000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 10000}),
    "Trank-10000": (EWCTransform, {"mode": "rank", "lam": 10000}),
    "Tp0.25-30000": (EWCTransform, {"mode": "pow", "p": 0.25, "lam": 30000}),
    "Tp0.5-30000": (EWCTransform, {"mode": "pow", "p": 0.5, "lam": 30000}),
    "Tp1-30000": (EWCTransform, {"mode": "pow", "p": 1.0, "lam": 30000}),
    "Tp2-30000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 30000}),
    "Trank-30000": (EWCTransform, {"mode": "rank", "lam": 30000}),
    "Tp0.25-100000": (EWCTransform, {"mode": "pow", "p": 0.25, "lam": 100000}),
    "Tp0.5-100000": (EWCTransform, {"mode": "pow", "p": 0.5, "lam": 100000}),
    "Tp1-100000": (EWCTransform, {"mode": "pow", "p": 1.0, "lam": 100000}),
    "Tp2-100000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 100000}),
    "Trank-100000": (EWCTransform, {"mode": "rank", "lam": 100000}),
    "Tp0.25-300000": (EWCTransform, {"mode": "pow", "p": 0.25, "lam": 300000}),
    "Tp0.5-300000": (EWCTransform, {"mode": "pow", "p": 0.5, "lam": 300000}),
    "Tp1-300000": (EWCTransform, {"mode": "pow", "p": 1.0, "lam": 300000}),
    "Tp2-300000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 300000}),
    "Trank-300000": (EWCTransform, {"mode": "rank", "lam": 300000}),
    "Trank-1000": (EWCTransform, {"mode": "rank", "lam": 1000}),
    "Trank-3000": (EWCTransform, {"mode": "rank", "lam": 3000}),
    "Tp2-1000000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 1000000}),
    "Tp2-3000000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 3000000}),
    "Tp2-10000000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 10000000}),
    "Tp0.5-50000": (EWCTransform, {"mode": "pow", "p": 0.5, "lam": 50000}),
    "Tp2-30000000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 30000000}),
    "Tp2-100000000": (EWCTransform, {"mode": "pow", "p": 2.0, "lam": 100000000}),
    "B2-0.9": (Beta2CL, {"beta2": 0.9}),
    "B2-0.99": (Beta2CL, {"beta2": 0.99}),
    "B2-0.999": (Beta2CL, {"beta2": 0.999}),
    "B2-0.9999": (Beta2CL, {"beta2": 0.9999}),
    "B2-0.99999": (Beta2CL, {"beta2": 0.99999}),
    "B2-0.999999": (Beta2CL, {"beta2": 0.999999}),
    "B2-reset": (Beta2CL, {"beta2": 0.999, "reset_at_boundary": True}),
    "ER-1": (Replay, {"buffer_size": 1}),
    "ER-2": (Replay, {"buffer_size": 2}),
    "ER-5": (Replay, {"buffer_size": 5}),
    "ER-10": (Replay, {"buffer_size": 10}),
    "ER-20": (Replay, {"buffer_size": 20}),
    "ER-50": (Replay, {"buffer_size": 50}),
    "ER-100": (Replay, {"buffer_size": 100}),
    "ER-200": (Replay, {"buffer_size": 200}),
    "ER-500": (Replay, {"buffer_size": 500}),
    "ER-2000": (Replay, {"buffer_size": 2000}),
    "ERbal-50": (ReplayBalanced, {"buffer_size": 50}),
    "ERbal-200": (ReplayBalanced, {"buffer_size": 200}),
    "ERbal-500": (ReplayBalanced, {"buffer_size": 500}),
    "DC-50": (CondensedReplay, {"buffer_size": 50}),
    "DC-200": (CondensedReplay, {"buffer_size": 200}),
    "DC0-50": (CondensedReplay, {"buffer_size": 50, "inner_steps": 0}),
    "DC100-50": (CondensedReplay, {"buffer_size": 50, "inner_steps": 100}),
    "DER-50": (DERReplay, {"buffer_size": 50}),
    "DER-500": (DERReplay, {"buffer_size": 500}),
    "DCtraj-50": (CondensedReplay, {"buffer_size": 50, "robust": "traj"}),
    "DCnoise-50": (CondensedReplay, {"buffer_size": 50, "robust": "noise"}),
    "DM-50": (CondensedReplay, {"buffer_size": 50, "robust": "noise", "match": "dm"}),
    "FBGER-50": (FBG_ER, {"buffer_size": 50}),
    "FBGER-500": (FBG_ER, {"buffer_size": 500}),
    "ER-oracle": (ReplayOracle, {}),
    "ER(500)":      (Replay,     {"buffer_size": 500}),
    "FBG":          (FBG,        {}),
    "FBG(cont50)":  (FBG,        {"regauge_every": 50}),
    "FBG(cont10)":  (FBG,        {"regauge_every": 10}),
    "FBG+EWC":      (FBG_EWC,    {"lam": 500.0}),
    "FBG(c50)+EWC": (FBG_EWC,    {"lam": 500.0, "regauge_every": 50}),
    "EWC(noGauge)": (EWCNoGauge, {"lam": 500.0}),
    "RandomGauge":  (RandomGauge, {}),
    "NormGauge":    (NormGauge,  {}),
}


def build(bench: str, seed: int, depth: int = 2):
    if bench == "split":
        tasks = split_mnist(root="./data", seed=seed)
        return tasks, dict(heads=5, head_dim=2, depth=depth), False
    tasks = rotated_mnist(root="./data", seed=seed)
    return tasks, dict(heads=1, head_dim=10, depth=depth), True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="split", choices=["split", "rotated"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--methods", default="")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    names = args.methods.split(",") if args.methods else list(METHODS)
    all_res: dict[str, list[dict]] = {n: [] for n in names}

    for seed in range(args.seeds):
        tasks, mkw, shared = build(args.bench, seed, args.depth)
        for name in names:
            cls, kw = METHODS[name]
            set_seed(seed)
            model = MLP(**mkw)
            learner = cls(model, DEVICE, epochs=args.epochs,
                          shared_head=shared, **kw)
            t0 = time.time()
            res = run_sequence(learner, tasks, verbose=False)
            res["seed"] = seed
            if hasattr(learner, "gauge_log") and learner.gauge_log:
                res["damage_ratios"] = [g.get("damage_ratio")
                                        for g in learner.gauge_log]
            all_res[name].append(res)
            print(f"  seed {seed} {name:14s} ACC {res['ACC']:.4f} "
                  f"FGT {res['FGT']:.4f}  ({time.time()-t0:.0f}s)")

    print(f"\n=== {args.bench}-MNIST, depth {args.depth}, {args.seeds} seeds, "
          f"{args.epochs} epochs/task ===")
    print(f"{'method':15s} {'ACC':>16s} {'FGT':>16s}")
    summary = {}
    for name in names:
        accs = [r["ACC"] for r in all_res[name]]
        fgts = [r["FGT"] for r in all_res[name]]
        sd = (lambda v: st.stdev(v) if len(v) > 1 else 0.0)
        summary[name] = {"ACC_mean": st.mean(accs), "ACC_sd": sd(accs),
                         "FGT_mean": st.mean(fgts), "FGT_sd": sd(fgts),
                         "runs": all_res[name]}
        print(f"{name:15s} {st.mean(accs):.4f} +/- {sd(accs):.4f}   "
              f"{st.mean(fgts):.4f} +/- {sd(fgts):.4f}")

    out = args.out or f"results_{args.bench}.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
