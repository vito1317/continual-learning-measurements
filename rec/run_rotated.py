"""Rotated-MNIST, shared single head (domain-IL): a setting with REAL forgetting.

split-MNIST task-IL multi-head barely forgets (~1.6% for finetune), so it
cannot discriminate methods. Here forgetting is 10-30% and the beta sweep
is meaningful.
"""
from __future__ import annotations

import sys, time, json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/Users/vito/development/continual-learning-research")
sys.path.insert(0, "/Users/vito/development/continual-learning-research/rec")
from clbench.data import rotated_mnist
from clbench.baselines import Finetune, EWC, Replay
from clbench.harness import run_sequence, set_seed
from tarc import TARC

ROOT = "/Users/vito/development/continual-learning-research/data"
DEV = torch.device("cpu")


class SharedMLP(nn.Module):
    """Single 10-way head; task id ignored (domain-incremental)."""

    def __init__(self, hidden=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(784, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, 10)

    def forward(self, x, task=0):
        return self.head(self.body(x))


def build(name, seed):
    set_seed(seed)
    m = SharedMLP(256)
    kw = dict(device=DEV, lr=1e-3, epochs=2)
    if name == "finetune":
        return Finetune(m, **kw)
    if name == "ewc":
        return EWC(m, lam=500.0, **kw)
    if name == "er200":
        return Replay(m, buffer_size=200, **kw)
    _, var, b = name.split(":")
    cfg = dict(beta_max=float(b), k_cg=1, every=1)
    cfg.update({"full": dict(use_proj=True, use_g=True),
                "l2": dict(use_proj=False, use_g=False),
                "g": dict(use_proj=False, use_g=True),
                "fullk3": dict(use_proj=True, use_g=True, k_cg=3)}[var])
    return TARC(m, **kw, **cfg)


def main():
    which = sys.argv[1]
    seeds = [0, 1] if len(sys.argv) < 3 else list(range(int(sys.argv[2])))
    names = which.split(",") if which != "sweep" else (
        ["finetune", "ewc", "er200"] +
        [f"tarc:{v}:{b}" for b in (0.05, 0.1, 0.2, 0.4, 0.8)
         for v in ("l2", "g", "full")])
    out = {}
    for name in names:
        A, Fg, La, Rh, Dl, Ts = [], [], [], [], [], []
        for s in seeds:
            tasks = rotated_mnist(root=ROOT, batch_size=128, seed=s,
                                  n_train_per_task=10000)
            ln = build(name, s)
            t0 = time.time()
            r = run_sequence(ln, tasks, verbose=False)
            Ts.append(time.time() - t0)
            A.append(r["ACC"]); Fg.append(r["FGT"]); La.append(r["R"][-1][-1])
            if isinstance(ln, TARC) and ln.log["rho"]:
                rr = [v for v in ln.log["rho"] if v == v]
                if rr:
                    Rh.append(float(np.mean(rr)))
                Dl.append(float(np.sum(ln.log["dL_true"])))
        out[name] = dict(ACC=float(np.mean(A)), ACC_sd=float(np.std(A)),
                         FGT=float(np.mean(Fg)), last=float(np.mean(La)),
                         rho=float(np.mean(Rh)) if Rh else None,
                         dL=float(np.mean(Dl)) if Dl else None,
                         sec=float(np.mean(Ts)))
        o = out[name]
        print(f"{name:18s} ACC={o['ACC']:.4f}+-{o['ACC_sd']:.3f} FGT={o['FGT']:.4f} "
              f"lastT={o['last']:.4f} rho={o['rho'] and round(o['rho'],3)} "
              f"dL={o['dL'] and round(o['dL'],1)} {o['sec']:.0f}s", flush=True)
    with open("/Users/vito/development/continual-learning-research/rec/"
              f"rot_{which.replace(':','_').replace(',','+')}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
