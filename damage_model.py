"""Which approximation in the damage model is actually broken?

Every Fisher-based consolidation method -- EWC, FBG, MFBG -- rests on the same
chain of approximations:

    true forgetting  =  L_old(theta + dtheta) - L_old(theta)
      ~(A1 quadratic)~        1/2 dtheta^T H dtheta
      ~(A2 Fisher=Hessian)~   1/2 dtheta^T F dtheta
      ~(A3 diagonal)~         1/2 sum_i F_ii dtheta_i^2
      ~(A4 uniform step)~     1/2 kappa^2 tr F          <- what FBG/MFBG minimise

FBG's own results say the chain fails somewhere: a solve promising 27% less
damage delivers 5%, and in the GL(k) experiment removing 10x more predicted
damage bought no accuracy at all. But "the model is wrong" is not actionable.
This measures WHICH LINK breaks, because the fix is different for each:

  A1 broken -> the whole Laplace/quadratic framework is the problem, and no
               better curvature estimate helps (this would indict EWC too)
  A2 broken -> use the Hessian / Gauss-Newton instead of the Fisher
  A3 broken -> off-diagonal structure matters (K-FAC-style)
  A4 broken -> the step model is the problem; predict dtheta better

All four predictors are cheap:
  dtheta^T H dtheta  -- one Hessian-vector product
  dtheta^T F dtheta  -- = E[(g_i . dtheta)^2], per-sample directional
                        derivatives via central differences
  diagonal / trace   -- already available

It also walks the actual segment L_old(theta + s*dtheta) for s in [0,1], which
tests A1 directly rather than by proxy.
"""
from __future__ import annotations

import copy
import json
import math
import statistics as st

import torch
import torch.nn.functional as F

from clbench.data import rotated_mnist
from clbench.fbg import diagonal_fisher
from clbench.harness import set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def flat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


def get_params(m):
    return [p.detach().clone() for p in m.parameters()]


@torch.no_grad()
def set_params(m, ps):
    for p, q in zip(m.parameters(), ps):
        p.copy_(q)


def loss_on(m, batches, task):
    tot = n = 0.0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.to(DEV), y.to(DEV)
            tot += F.cross_entropy(m(x, task), y, reduction="sum").item()
            n += len(y)
    return tot / n


def acc_on(m, loader, task):
    c = n = 0
    with torch.no_grad():
        for x, y in loader:
            c += (m(x.to(DEV), task).argmax(1).cpu() == y).sum().item()
            n += len(y)
    return c / n


def hvp_quadform(m, batches, task, dvec):
    """dtheta^T H dtheta at the current parameters, exact."""
    m.zero_grad()
    tot = 0.0
    n = 0
    for x, y in batches:
        x, y = x.to(DEV), y.to(DEV)
        loss = F.cross_entropy(m(x, task), y)
        g = torch.autograd.grad(loss, list(m.parameters()), create_graph=True)
        gd = sum((gi * di).sum() for gi, di in zip(g, dvec))
        h = torch.autograd.grad(gd, list(m.parameters()))
        tot += sum((hi * di).sum() for hi, di in zip(h, dvec)).item()
        n += 1
    m.zero_grad()
    return tot / max(n, 1)


def fisher_quadform(m, batches, task, dvec, eps=1e-3):
    """dtheta^T F dtheta = E[(g_i . dtheta)^2], per-sample.

    (g_i . dtheta) is the directional derivative of the per-sample loss along
    dtheta, so a central difference gives all of them in two forward passes.
    """
    base = get_params(m)
    outs = {}
    for sgn in (+1, -1):
        set_params(m, [p + sgn * eps * d for p, d in zip(base, dvec)])
        ls = []
        with torch.no_grad():
            for x, y in batches:
                x, y = x.to(DEV), y.to(DEV)
                ls.append(F.cross_entropy(m(x, task), y, reduction="none").cpu())
        outs[sgn] = torch.cat(ls)
    set_params(m, base)
    dirderiv = (outs[+1] - outs[-1]) / (2 * eps)
    return (dirderiv ** 2).mean().item()


def persample_diag_fisher(m, batches, task):
    """Exact per-sample diagonal Fisher.

    clbench.fbg.diagonal_fisher squares the BATCH-MEAN gradient, which
    underestimates the per-sample Fisher by roughly the batch size. That is
    harmless for EWC (absorbed into lambda) and for FBG (the gauge depends
    only on ratios), but here absolute magnitudes are being compared across
    predictors, so it has to be exact.

    For a linear layer, the per-sample gradient is delta_i x_i^T, hence
    diag F = E[ delta_i^2 (x) x_i^2 ], computed with hooks in one pass.
    """
    store, hs = {}, []
    lins = [mod for mod in m.modules() if isinstance(mod, torch.nn.Linear)]

    def fwd(mod, inp, out):
        mod._x = inp[0].detach()

    def bwd(mod, gin, gout):
        x, d = mod._x, gout[0].detach() * mod._x.shape[0]
        w = store.setdefault(mod, [0.0, 0.0, 0])
        w[0] = w[0] + (d ** 2).T @ (x ** 2)
        w[1] = w[1] + (d ** 2).sum(0)
        w[2] += x.shape[0]

    for lin in lins:
        hs.append(lin.register_forward_hook(fwd))
        hs.append(lin.register_full_backward_hook(bwd))
    for x, y in batches:
        m.zero_grad()
        F.cross_entropy(m(x.to(DEV), task), y.to(DEV)).backward()
    for h in hs:
        h.remove()
    m.zero_grad()
    out = {}
    for lin in lins:
        gw, gb, n = store[lin]
        out[lin] = (gw / n, gb / n)
    return out


def train(m, loader, task, epochs=1, lr=1e-3):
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
    train(m, tasks[0]["train_loader"], 0)

    for t in range(4):                      # boundaries 0->1, 1->2, 2->3, 3->4
        probe = [b for _, b in zip(range(20), tasks[t]["train_loader"])]
        theta0 = get_params(m)
        L0 = loss_on(m, probe, 0)
        a0 = acc_on(m, tasks[t]["test_loader"], 0)
        pf = persample_diag_fisher(m, probe, 0)
        byname = {}
        for mod, (gw, gb) in pf.items():
            for nm, p_ in m.named_parameters():
                if p_ is mod.weight:
                    byname[nm] = gw
                elif p_ is mod.bias:
                    byname[nm] = gb
        fd = flat([byname[n] for n, _ in m.named_parameters()])

        train(m, tasks[t + 1]["train_loader"], 0)
        theta1 = get_params(m)
        d = [b - a for a, b in zip(theta0, theta1)]
        dflat = flat(d)

        L1 = loss_on(m, probe, 0)
        a1 = acc_on(m, tasks[t]["test_loader"], 0)
        true_dL = L1 - L0

        # predictors, all evaluated AT theta0
        set_params(m, theta0)
        qH = 0.5 * hvp_quadform(m, probe, 0, d)
        qF = 0.5 * fisher_quadform(m, probe, 0, d)
        qD = 0.5 * (fd * dflat ** 2).sum().item()
        kap2 = (dflat ** 2).mean().item()
        qU = 0.5 * kap2 * fd.sum().item()

        # A1 directly: walk the segment
        seg = []
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            set_params(m, [a + s * di for a, di in zip(theta0, d)])
            seg.append(loss_on(m, probe, 0) - L0)
        set_params(m, theta1)

        rows.append(dict(seed=seed, boundary=t, true_dL=true_dL,
                         true_dacc=a0 - a1, qH=qH, qF=qF, qD=qD, qU=qU,
                         seg=seg))
        print(f"seed {seed} b{t}: true dL {true_dL:+.4f} (dacc {a0-a1:+.4f}) | "
              f"H {qH:+.4f}  F {qF:+.4f}  diagF {qD:+.4f}  unif {qU:+.4f}")


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb + 1e-30)


T = [r["true_dL"] for r in rows]
print(f"\n=== {len(rows)} boundary instances ===")
print(f"{'predictor':28s} {'corr w/ true dL':>16s} {'median ratio pred/true':>24s} "
      f"{'spearman':>10s}")
for key, label in [("qH", "A1      1/2 dth^T H dth"),
                   ("qF", "A1+A2   1/2 dth^T F dth"),
                   ("qD", "A1-A3   1/2 sum F_ii dth_i^2"),
                   ("qU", "A1-A4   1/2 kappa^2 tr F")]:
    P = [r[key] for r in rows]
    ratio = st.median(p / t if t else float("nan") for p, t in zip(P, T))
    print(f"{label:28s} {corr(P, T):16.3f} {ratio:24.2f} "
          f"{corr(rank(P), rank(T)):10.3f}")

print(f"\ncorrelation with true accuracy drop:")
A = [r["true_dacc"] for r in rows]
for key in ["qH", "qF", "qD", "qU"]:
    print(f"  {key:4s} {corr([r[key] for r in rows], A):+.3f}")

print("\nA1 checked directly: L_old along theta0 + s*dtheta, normalised to s=1")
print(f"{'s':>6s} {'0.25':>9s} {'0.50':>9s} {'0.75':>9s} {'1.00':>9s}")
norm = [[r["seg"][i] / (r["seg"][-1] + 1e-12) for i in range(1, 5)] for r in rows]
print(f"{'mean':>6s} " + " ".join(f"{st.mean(c):9.3f}" for c in zip(*norm)))
print(f"{'quad':>6s} " + " ".join(f"{s**2:9.3f}" for s in [0.25, 0.5, 0.75, 1.0]))
print("  (a purely quadratic bowl centred at theta0 would follow the 'quad' row)")

json.dump(rows, open("results_damage_model.json", "w"), indent=1)
print("\nwrote results_damage_model.json")
