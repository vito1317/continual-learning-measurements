"""Does gauge imbalance compound with depth?

The rescaling group has one scalar per hidden unit, so a 2-hidden-layer MLP
gives the optimizer only 2 layers' worth of gauge freedom. The theory says
imbalance accumulates multiplicatively down the stack, so deeper networks
should sit further from the Fisher-balanced gauge and give FBG more to do.
This is the last theory-motivated regime where the method could matter.

Reports, per depth: headroom at init, headroom after one task, and a
function-preservation check on the depth-general implementation.
"""
from __future__ import annotations

import statistics as st

import torch
import torch.nn.functional as F

from clbench.data import rotated_mnist
from clbench.fbg import apply_gauge_n, diagonal_fisher, solve_gauge_n
from clbench.harness import set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DEPTHS = [1, 2, 3, 4, 6, 8]


def headroom(model, probe):
    f = diagonal_fisher(model, probe, 0, DEV)
    _, info = solve_gauge_n(model, f, sweeps=80)
    return info["damage_ratio"]


print(f"{'depth':>6s} {'init':>10s} {'after 1 task':>14s} {'fn-preserved':>14s}")
for depth in DEPTHS:
    at_init, after, fnerr = [], [], []
    for seed in range(3):
        set_seed(seed)
        tasks = rotated_mnist(root="./data", seed=seed)
        probe = [b for _, b in zip(range(20), tasks[0]["train_loader"])]
        model = MLP(heads=1, head_dim=10, depth=depth).to(DEV)
        at_init.append(headroom(model, probe))

        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        for x, y in tasks[0]["train_loader"]:
            opt.zero_grad()
            F.cross_entropy(model(x.to(DEV), 0), y.to(DEV)).backward()
            opt.step()
        after.append(headroom(model, probe))

        # function preservation of the depth-general implementation
        xb = next(iter(tasks[0]["test_loader"]))[0].to(DEV)
        model.eval()
        with torch.no_grad():
            o0 = model(xb, 0).clone()
        f = diagonal_fisher(model, probe, 0, DEV)
        cs, _ = solve_gauge_n(model, f, sweeps=80)
        apply_gauge_n(model, cs)
        with torch.no_grad():
            o1 = model(xb, 0)
        fnerr.append(((o1 - o0).abs().max() / o0.abs().max()).item())

    print(f"{depth:6d} {st.mean(at_init):10.3f} {st.mean(after):14.3f} "
          f"{max(fnerr):14.2e}")

print("\nheadroom 1.0 = already Fisher-balanced (FBG has nothing to remove);")
print("lower = more predicted forgetting-damage removable by regauging.")
