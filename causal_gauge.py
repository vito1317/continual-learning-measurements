"""Positive control: does gauge position CAUSALLY affect forgetting?

The observational result (FBG helps a little) is weak because trained nets
sit fairly close to the Fisher-balanced gauge already. This experiment
manufactures the counterfactual instead of waiting for it.

From one trained, regauged (balanced) checkpoint, three arms:
  A  train the next task directly                       [balanced start]
  B  apply a random gauge, then train the next task     [imbalanced start]
  C  apply the same random gauge, then FBG-regauge,
     then train the next task                           [FBG must undo it]

Arm B's perturbation is EXACTLY function-preserving: at the moment it is
applied, accuracy on every task is bit-identical to arm A. Any difference
in what happens next is therefore caused purely by the coordinates, which
is the whole claim of the method.

Prediction if the theory is right:  B forgets more than A;  C recovers A.
"""
from __future__ import annotations

import copy
import math
import statistics as st

import torch
import torch.nn.functional as F

from clbench.data import rotated_mnist
from clbench.fbg import apply_gauge, diagonal_fisher, solve_gauge
from clbench.harness import set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SIGMA = 0.35          # log-normal spread of the injected random gauge


def train(model, loader, epochs=1, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad()
            F.cross_entropy(model(x, 0), y).backward()
            opt.step()


@torch.no_grad()
def acc(model, loader):
    c = n = 0
    model.eval()
    for x, y in loader:
        c += (model(x.to(DEV), 0).argmax(1).cpu() == y).sum().item()
        n += len(y)
    return c / n


rows = []
for seed in range(6):
    set_seed(seed)
    tasks = rotated_mnist(root="./data", seed=seed)
    model = MLP(heads=1, head_dim=10).to(DEV)
    train(model, tasks[0]["train_loader"])

    # put it on the balanced gauge first, so arm A is a fair "already good" start
    f = diagonal_fisher(model, tasks[0]["train_loader"], 0, DEV)
    c1, c2, _ = solve_gauge(model, f, sweeps=60)
    apply_gauge(model, c1, c2)
    base = copy.deepcopy(model)
    probe = [b for _, b in zip(range(20), tasks[0]["train_loader"])]
    a_start = acc(base, tasks[0]["test_loader"])

    g = torch.Generator().manual_seed(1000 + seed)
    r1 = (torch.randn(256, generator=g) * SIGMA).exp()
    r2 = (torch.randn(256, generator=g) * SIGMA).exp()

    # Every arm must see the SAME data order on task 1, otherwise we are
    # measuring shuffling noise. The arms consume different amounts of
    # global RNG (the Fisher passes iterate a shuffling loader), so reseed
    # immediately before each train() call.
    TRAIN_SEED = 5000 + seed

    # ---- A: balanced
    mA = copy.deepcopy(base)
    set_seed(TRAIN_SEED)
    train(mA, tasks[1]["train_loader"])
    accA = acc(mA, tasks[0]["test_loader"])

    # ---- B: random gauge injected (function identical at injection time)
    mB = copy.deepcopy(base)
    apply_gauge(mB, r1, r2)
    a_inject = acc(mB, tasks[0]["test_loader"])
    fB = diagonal_fisher(mB, probe, 0, DEV)
    _, _, infoB = solve_gauge(mB, fB, sweeps=60)
    set_seed(TRAIN_SEED)
    train(mB, tasks[1]["train_loader"])
    accB = acc(mB, tasks[0]["test_loader"])

    # ---- C: random gauge, then FBG repairs it
    mC = copy.deepcopy(base)
    apply_gauge(mC, r1, r2)
    fC = diagonal_fisher(mC, probe, 0, DEV)
    c1c, c2c, _ = solve_gauge(mC, fC, sweeps=60)
    apply_gauge(mC, c1c, c2c)
    # verify the repair actually landed on the balanced point
    fC2 = diagonal_fisher(mC, probe, 0, DEV)
    _, _, infoC = solve_gauge(mC, fC2, sweeps=60)
    set_seed(TRAIN_SEED)
    train(mC, tasks[1]["train_loader"])
    accC = acc(mC, tasks[0]["test_loader"])

    rows.append({"seed": seed, "start": a_start, "inject": a_inject,
                 "A": accA, "B": accB, "C": accC,
                 "gapB": infoB["damage_ratio"], "gapC": infoC["damage_ratio"]})
    r = rows[-1]
    print(f"seed {seed}: start {a_start:.4f} (inject preserved {a_inject:.4f}) | "
          f"A(bal) {accA:.4f}  B(rand-gauge) {accB:.4f}  C(repaired) {accC:.4f} | "
          f"headroom B {infoB['damage_ratio']:.3f} -> AFTER repair {infoC['damage_ratio']:.3f}")


def stats(key_a, key_b):
    d = [r[key_a] - r[key_b] for r in rows]
    n = len(d)
    m, sd = st.mean(d), st.stdev(d)
    t = m / (sd / math.sqrt(n))
    return m, sd, t, sum(x > 0 for x in d), n


print("\n=== SUMMARY over 6 seeds ===")
print(f"injection is function-preserving: max acc change "
      f"{max(abs(r['inject']-r['start']) for r in rows):.2e}")
for a, b, label in [("A", "B", "balanced  -  random gauge  (>0: gauge position matters)"),
                    ("C", "B", "repaired  -  random gauge  (>0: FBG repairs it)"),
                    ("C", "A", "repaired  -  balanced      (~0: full recovery)")]:
    m, sd, t, pos, n = stats(a, b)
    sig = "<0.05" if abs(t) > 2.57 else "n.s."
    print(f"{label:52s} {m:+.4f} +/- {sd:.4f}  t={t:5.2f} {sig:>6s}  {pos}/{n}")
print(f"\nmean FBG headroom after random gauge : "
      f"{st.mean(r['gapB'] for r in rows):.3f}")
print(f"mean FBG headroom AFTER repair applied: "
      f"{st.mean(r['gapC'] for r in rows):.3f}")
