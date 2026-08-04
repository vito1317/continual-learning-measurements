"""Does the optimizer implicitly self-balance the network in the Fisher gauge?

FBG's headroom on a task boundary is the AM-GM gap: how much predicted
forgetting-damage a function-preserving regauge could remove. Measured in a
5-task run that gap was large at the FIRST boundary (ratio ~0.73) and then
essentially vanished (~0.99). That says the network arrives at, and stays
at, the Fisher-balanced gauge on its own.

This script measures the gap directly as a function of training step, for
Adam vs SGD, starting from a standard random init. If Adam drives the ratio
to 1.0 and SGD does not, the implicit self-balancing is an Adam effect —
which would also explain exactly why FBG has so little left to do.

ratio = predicted_damage(optimal gauge) / predicted_damage(current gauge)
        1.0  => already Fisher-balanced, nothing to gain
        <1.0 => imbalanced, FBG has headroom
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from clbench.data import rotated_mnist
from clbench.fbg import diagonal_fisher, solve_gauge
from clbench.harness import set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
PROBE_STEPS = [0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 470]


def run(opt_name: str, seed: int, lr: float) -> list[tuple[int, float]]:
    set_seed(seed)
    tasks = rotated_mnist(root="./data", seed=seed)
    loader = tasks[0]["train_loader"]
    probe = [b for _, b in zip(range(20), loader)]   # fixed Fisher probe set

    model = MLP(heads=1, head_dim=10).to(DEV)
    opt = (torch.optim.Adam(model.parameters(), lr=lr) if opt_name == "adam"
           else torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9))

    out = []
    step = 0

    def measure():
        f = diagonal_fisher(model, probe, 0, DEV)
        _, _, info = solve_gauge(model, f, alpha=0.0, sweeps=60)
        out.append((step, info["damage_ratio"]))

    measure()
    done = False
    while not done:
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad()
            F.cross_entropy(model(x, 0), y).backward()
            opt.step()
            step += 1
            if step in PROBE_STEPS:
                measure()
            if step >= max(PROBE_STEPS):
                done = True
                break
    return out


results = {}
for opt_name, lr in [("adam", 1e-3), ("sgd", 1e-2)]:
    per_seed = [run(opt_name, s, lr) for s in range(3)]
    steps = [p[0] for p in per_seed[0]]
    mean = [sum(ps[i][1] for ps in per_seed) / len(per_seed)
            for i in range(len(steps))]
    results[opt_name] = {"steps": steps, "ratio": mean}
    print(f"\n{opt_name.upper()} (lr={lr})")
    print("  step  : " + " ".join(f"{s:>6d}" for s in steps))
    print("  ratio : " + " ".join(f"{r:6.3f}" for r in mean))

json.dump(results, open("results_selfbalance.json", "w"), indent=1)
print("\nratio -> 1.0 means the optimizer has moved the network onto the")
print("Fisher-balanced gauge by itself, leaving FBG nothing to remove.")
print("wrote results_selfbalance.json")
