"""The decisive ablation + baselines on split-MNIST task-IL."""
from __future__ import annotations

import sys, time, json
import numpy as np
import torch

sys.path.insert(0, "/Users/vito/development/continual-learning-research")
sys.path.insert(0, "/Users/vito/development/continual-learning-research/rec")
from clbench.data import split_mnist
from clbench.models import MLP
from clbench.baselines import Finetune, EWC, Replay
from clbench.harness import run_sequence, set_seed
from tarc import TARC

ROOT = "/Users/vito/development/continual-learning-research/data"
DEV = torch.device("cpu")   # small MLP: CPU beats MPS on kernel-launch overhead


def build(name, seed):
    set_seed(seed)
    m = MLP(hidden=256, heads=5, head_dim=2)
    kw = dict(device=DEV, lr=1e-3, epochs=2)
    if name == "finetune":
        return Finetune(m, **kw)
    if name == "ewc":
        return EWC(m, lam=500.0, **kw)
    if name == "er200":
        return Replay(m, buffer_size=200, **kw)
    if name.startswith("tarc"):
        # tarc:<variant>:<beta>
        _, var, b = name.split(":")
        b = float(b)
        cfg = dict(beta_max=b, k_cg=1, every=1)
        if var == "full":
            cfg.update(use_proj=True, use_g=True)
        elif var == "l2":          # no projection at all
            cfg.update(use_proj=False, use_g=False)
        elif var == "g":           # step-4 only (A-GEM-shaped)
            cfg.update(use_proj=False, use_g=True)
        elif var == "fullk3":
            cfg.update(use_proj=True, use_g=True, k_cg=3)
        return TARC(m, **kw, **cfg)
    raise ValueError(name)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    seeds = [0, 1, 2]
    if which == "sweep":
        betas = [0.05, 0.1, 0.2, 0.4, 0.8]
        names = ["finetune", "ewc", "er200"]
        names += [f"tarc:{v}:{b}" for b in betas for v in ("l2", "g", "full")]
    else:
        names = which.split(",")
        seeds = [0]

    out = {}
    for name in names:
        accs, fgts, lasts, rhos, dls, ts = [], [], [], [], [], []
        for s in seeds:
            tasks = split_mnist(root=ROOT, batch_size=128, seed=s)
            ln = build(name, s)
            t0 = time.time()
            r = run_sequence(ln, tasks, verbose=False)
            ts.append(time.time() - t0)
            accs.append(r["ACC"]); fgts.append(r["FGT"])
            lasts.append(r["R"][-1][-1])   # plasticity: last task acc
            if isinstance(ln, TARC) and ln.log["rho"]:
                rr = [v for v in ln.log["rho"] if v == v]
                if rr:
                    rhos.append(float(np.mean(rr)))
                dls.append(float(np.sum(ln.log["dL_true"])))
        out[name] = dict(
            ACC=float(np.mean(accs)), ACC_sd=float(np.std(accs)),
            FGT=float(np.mean(fgts)), last=float(np.mean(lasts)),
            rho=float(np.mean(rhos)) if rhos else None,
            dL_true_sum=float(np.mean(dls)) if dls else None,
            sec=float(np.mean(ts)))
        o = out[name]
        print(f"{name:20s} ACC={o['ACC']:.4f}+-{o['ACC_sd']:.3f} "
              f"FGT={o['FGT']:.4f} lastT={o['last']:.4f} "
              f"rho={o['rho'] if o['rho'] is None else round(o['rho'],4)} "
              f"dLtrue={o['dL_true_sum'] if o['dL_true_sum'] is None else round(o['dL_true_sum'],2)} "
              f"{o['sec']:.0f}s", flush=True)

    with open(f"/Users/vito/development/continual-learning-research/rec/res_{which.replace(':','_').replace(',','+')}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
