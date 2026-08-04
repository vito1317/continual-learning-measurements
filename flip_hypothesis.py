"""Is forgetting driven by ReLU activation-pattern flips rather than drift?

damage_model.py found the old-task loss along theta0 + s*dtheta is not
quadratic at all: it DIPS for the first half of the displacement and only then
rises steeply (mean normalised -0.111, -0.021, +0.310, +1.000 at s=0.25..1).
No quadratic centred at theta0 produces that shape, which is why every
Fisher-quadratic predictor correlates ~0 with real forgetting.

Mechanistic hypothesis. While the ReLU activation patterns on the old task's
data stay fixed, the network is an affine map in theta and the old loss moves
smoothly and mildly. Forgetting arrives when patterns start FLIPPING: each flip
switches which linear region an input sits in, and that is invisible to any
local quadratic model. If true:

  * flip fraction should stay near zero over the s range where the loss dips
  * it should take off exactly where the loss takes off
  * flip fraction at s=1 should predict true forgetting far better than
    1/2 dtheta^T H dtheta does (corr 0.218) -- and much better than the
    diagonal/uniform predictors FBG minimises (corr ~0)

This measures all three. A cheap flip counter is also something a method could
actually optimise, unlike tr F, since it needs only stored activation signs.
"""
from __future__ import annotations

import json
import math
import statistics as st

import torch
import torch.nn.functional as F

from clbench.data import rotated_mnist
from clbench.harness import set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
S_GRID = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]


def get_params(m):
    return [p.detach().clone() for p in m.parameters()]


@torch.no_grad()
def set_params(m, ps):
    for p, q in zip(m.parameters(), ps):
        p.copy_(q)


@torch.no_grad()
def patterns(m, batches):
    """Boolean ReLU activation pattern over all hidden units, per sample."""
    out = []
    for x, _ in batches:
        h = x.to(DEV)
        pat = []
        for i, layer in enumerate(m.body):
            h = layer(h)
            if isinstance(layer, torch.nn.ReLU):
                pat.append(h > 0)
        out.append(torch.cat(pat, dim=1).cpu())
    return torch.cat(out)


@torch.no_grad()
def loss_and_acc(m, batches, task=0):
    tot = n = c = 0.0
    for x, y in batches:
        x, y = x.to(DEV), y.to(DEV)
        o = m(x, task)
        tot += F.cross_entropy(o, y, reduction="sum").item()
        c += (o.argmax(1) == y).sum().item()
        n += len(y)
    return tot / n, c / n


def hvp_quadform(m, batches, task, dvec):
    m.zero_grad()
    tot = nb = 0.0
    for x, y in batches:
        x, y = x.to(DEV), y.to(DEV)
        g = torch.autograd.grad(F.cross_entropy(m(x, task), y),
                                list(m.parameters()), create_graph=True)
        gd = sum((gi * di).sum() for gi, di in zip(g, dvec))
        h = torch.autograd.grad(gd, list(m.parameters()))
        tot += sum((hi * di).sum() for hi, di in zip(h, dvec)).item()
        nb += 1
    m.zero_grad()
    return tot / max(nb, 1)


def train(m, loader, task=0, epochs=1, lr=1e-3):
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    m.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad()
            F.cross_entropy(m(x, task), y).backward()
            opt.step()


rows = []
for seed in range(10):
    set_seed(seed)
    tasks = rotated_mnist(root="./data", seed=seed)
    m = MLP(heads=1, head_dim=10, depth=4).to(DEV)
    train(m, tasks[0]["train_loader"])

    for t in range(4):
        probe = [b for _, b in zip(range(16), tasks[t]["train_loader"])]
        th0 = get_params(m)
        m.eval()
        L0, a0 = loss_and_acc(m, probe)
        P0 = patterns(m, probe)

        train(m, tasks[t + 1]["train_loader"])
        m.eval()
        th1 = get_params(m)
        d = [b - a for a, b in zip(th0, th1)]

        curve = []
        for s in S_GRID:
            set_params(m, [a + s * di for a, di in zip(th0, d)])
            L, a = loss_and_acc(m, probe)
            flip = (patterns(m, probe) != P0).float().mean().item()
            curve.append({"s": s, "dL": L - L0, "dacc": a0 - a, "flip": flip})

        set_params(m, th0)
        qH = 0.5 * hvp_quadform(m, probe, 0, d)
        set_params(m, th1)

        rows.append({"seed": seed, "boundary": t, "curve": curve, "qH": qH,
                     "true_dL": curve[-1]["dL"], "true_dacc": curve[-1]["dacc"],
                     "flip1": curve[-1]["flip"]})
    print(f"seed {seed}: flip@s=1 "
          f"{[round(r['flip1'],3) for r in rows[-4:]]}  true dL "
          f"{[round(r['true_dL'],3) for r in rows[-4:]]}")


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb + 1e-30)


print(f"\n=== {len(rows)} boundary instances ===")
print("\n1. Shape: does the flip fraction take off where the loss does?")
print(f"{'s':>7s} {'mean dL (norm)':>15s} {'mean flip frac':>15s} {'quadratic':>10s}")
for i, s in enumerate(S_GRID):
    dl = st.mean(r["curve"][i]["dL"] / (r["true_dL"] + 1e-12) for r in rows)
    fl = st.mean(r["curve"][i]["flip"] for r in rows)
    print(f"{s:7.3f} {dl:15.3f} {fl:15.4f} {s*s:10.3f}")

print("\n2. Predicting true forgetting at s=1 (n=%d)" % len(rows))
T = [r["true_dL"] for r in rows]
A = [r["true_dacc"] for r in rows]
for name, P in [("1/2 dth^T H dth", [r["qH"] for r in rows]),
                ("flip fraction", [r["flip1"] for r in rows])]:
    print(f"  {name:20s} corr w/ dL {corr(P, T):+.3f}   "
          f"corr w/ acc drop {corr(P, A):+.3f}")

print("\n3. Is the relationship tight enough to be a damage model?")
fl = [r["flip1"] for r in rows]
print(f"   flip fraction range : {min(fl):.3f} - {max(fl):.3f}")
print(f"   true dL range       : {min(T):.3f} - {max(T):.3f}")
lo = [r for r in rows if r["flip1"] < st.median(fl)]
hi = [r for r in rows if r["flip1"] >= st.median(fl)]
print(f"   low-flip  half: mean dL {st.mean(r['true_dL'] for r in lo):+.4f}  "
      f"mean acc drop {st.mean(r['true_dacc'] for r in lo):+.4f}")
print(f"   high-flip half: mean dL {st.mean(r['true_dL'] for r in hi):+.4f}  "
      f"mean acc drop {st.mean(r['true_dacc'] for r in hi):+.4f}")

json.dump(rows, open("results_flip.json", "w"), indent=1)
print("\nwrote results_flip.json")
