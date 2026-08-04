"""The missing term is linear, and everyone assumes it is zero.

Laplace/EWC expands the old-task loss around theta_old and drops the gradient
term because theta_old is taken to be a minimum:

    L_old(theta+dth) - L_old(theta)  ~  g.dth + 1/2 dth^T H dth
                                            ^^^^^ assumed 0

flip_hypothesis.py showed the real curve along theta_old + s*dth dips negative
before rising, and that its second half matches a quadratic centred near
s ~ 0.5 rather than s = 0. A bowl whose minimum is halfway along the
displacement is exactly what a large NEGATIVE g.dth looks like. Tasks here are
related (rotations), and one epoch does not reach a minimum, so g is not zero
and it points, on average, in a direction that first HELPS the old task.

Predictions if this is the story:
  1. g.dth is negative and comparable in size to 1/2 dth^T H dth
  2. g.dth + 1/2 dth^T H dth predicts true forgetting far better than the
     quadratic term alone (corr 0.14-0.22 in the earlier runs)
  3. the implied vertex -g.dth / (dth^T H dth) should land near s ~ 0.5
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


def get_params(m):
    return [p.detach().clone() for p in m.parameters()]


@torch.no_grad()
def set_params(m, ps):
    for p, q in zip(m.parameters(), ps):
        p.copy_(q)


@torch.no_grad()
def loss_of(m, batches, task=0):
    tot = n = 0.0
    for x, y in batches:
        x, y = x.to(DEV), y.to(DEV)
        tot += F.cross_entropy(m(x, task), y, reduction="sum").item()
        n += len(y)
    return tot / n


def grad_dot(m, batches, dvec, task=0):
    """g . dtheta with g the true old-task gradient at the current point."""
    m.zero_grad()
    tot = nb = 0.0
    for x, y in batches:
        x, y = x.to(DEV), y.to(DEV)
        g = torch.autograd.grad(F.cross_entropy(m(x, task), y),
                                list(m.parameters()))
        tot += sum((gi * di).sum() for gi, di in zip(g, dvec)).item()
        nb += 1
    m.zero_grad()
    return tot / max(nb, 1)


def hvp_quadform(m, batches, dvec, task=0):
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


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb + 1e-30)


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
        L0 = loss_of(m, probe)
        train(m, tasks[t + 1]["train_loader"])
        m.eval()
        th1 = get_params(m)
        d = [b - a for a, b in zip(th0, th1)]
        true_dL = loss_of(m, probe) - L0

        set_params(m, th0)
        lin = grad_dot(m, probe, d)
        quad = hvp_quadform(m, probe, d)
        set_params(m, th1)
        rows.append({"seed": seed, "b": t, "true_dL": true_dL, "lin": lin,
                     "quad": quad, "taylor2": lin + 0.5 * quad,
                     "vertex": (-lin / quad) if quad else float("nan")})
    print(f"seed {seed}: lin {[round(r['lin'],3) for r in rows[-4:]]}  "
          f"vertex_s {[round(r['vertex'],2) for r in rows[-4:]]}")

T = [r["true_dL"] for r in rows]
print(f"\n=== {len(rows)} boundary instances ===")

print("\n1. Is the dropped linear term actually negligible?")
print(f"   mean g.dth              {st.mean(r['lin'] for r in rows):+.4f}")
print(f"   mean 1/2 dth^T H dth    {st.mean(0.5*r['quad'] for r in rows):+.4f}")
print(f"   mean |lin| / |quad/2|   "
      f"{st.mean(abs(r['lin'])/abs(0.5*r['quad']) for r in rows):.2f}")
print(f"   instances with lin < 0  {sum(r['lin'] < 0 for r in rows)}/{len(rows)}")

print("\n2. Does restoring it predict forgetting?")
for name, key in [("quadratic only  1/2 dth^T H dth", "quad"),
                  ("linear only     g.dth", "lin"),
                  ("full 2nd order  g.dth + 1/2 dth^T H dth", "taylor2")]:
    P = [r[key] * (0.5 if key == "quad" else 1.0) for r in rows]
    ratio = st.median(p / t for p, t in zip(P, T))
    print(f"   {name:42s} corr {corr(P, T):+.3f}   median pred/true {ratio:6.2f}")

print("\n3. Where does the implied vertex sit? (predicted from -lin/quad)")
v = [r["vertex"] for r in rows if not math.isnan(r["vertex"])]
print(f"   median {st.median(v):.3f}   mean {st.mean(v):.3f}   "
      f"IQR [{sorted(v)[len(v)//4]:.3f}, {sorted(v)[3*len(v)//4]:.3f}]")
print("   (the measured loss curve bottoms out around s ~ 0.25-0.5)")

json.dump(rows, open("results_linear_term.json", "w"), indent=1)
print("\nwrote results_linear_term.json")
