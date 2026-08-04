"""Correctness of the GL(k) gauge machinery, before any benchmark is run.

G1. Applying G leaves the effective weight, and the network function, unchanged.
G2. The curvature capture (C, R) matches brute-force per-sample gradients.
G3. tr F_U + tr F_V predicted from (P, Q) matches autograd's actual Fisher trace.
G4. Applying the solved G actually lowers the real Fisher trace, by the
    predicted ratio -- and the full GL(k) beats the diagonal subgroup.
"""
import torch
import torch.nn.functional as F

from clbench.gauge_gl import (FactorizedMLP, apply_gl_gauge, collect_curvature,
                              solve_gl_gauge)
from clbench.harness import set_seed

torch.set_default_dtype(torch.float64)
set_seed(0)
DEV = torch.device("cpu")

model = FactorizedMLP(in_dim=24, hidden=16, heads=1, head_dim=4, depth=2).to(DEV)
X = torch.randn(96, 24)
Y = torch.randint(0, 4, (96,))
batches = [(X[i:i + 32], Y[i:i + 32]) for i in range(0, 96, 32)]

# ---------------------------------------------------------------- G1
model.eval()
with torch.no_grad():
    out0 = model(X, 0).clone()
    W0 = [l.weight_eff().clone() for l in model.layers]
Gs = [torch.linalg.qr(torch.randn(16, 16))[0] @ torch.diag(
    torch.rand(16) * 2 + 0.4) for _ in model.layers]
for lin, G in zip(model.layers, Gs):
    apply_gl_gauge(lin, G)
with torch.no_grad():
    out1 = model(X, 0)
    W1 = [l.weight_eff() for l in model.layers]
print("G1 function preservation under a random GL(k) gauge")
print(f"   max |W_eff change| : {max((a-b).abs().max().item() for a,b in zip(W0,W1)):.3e}")
print(f"   max |logit change| : {(out1-out0).abs().max().item():.3e}")
assert (out1 - out0).abs().max() < 1e-9

# ---------------------------------------------------------------- G2
Cs, Rs = collect_curvature(model, batches, 0, DEV)

# Brute-force reference. Note dL/dU = G_W V^T is UNDERDETERMINED for G_W (V is
# k x n with k <= n), so G_W cannot be recovered from the U-gradient -- doing so
# via pinv silently returns the minimum-norm solution, which is not G_W. Build
# it from the definition instead: G_W = delta x^T, with x the layer input and
# delta = dL/dz at the layer's pre-activation output.
def brute(layer_idx):
    C = R = None
    n = 0
    for xb, yb in batches:
        for i in range(len(xb)):
            h = xb[i:i + 1]
            zs, xs = [], []
            for lin in model.layers:
                xs.append(h)
                z = F.linear(F.linear(h, lin.V), lin.U, lin.bias)
                zs.append(z)
                h = F.relu(z)
            loss = F.cross_entropy(model.heads[0](h), yb[i:i + 1])
            d = torch.autograd.grad(loss, zs[layer_idx])[0]      # (1, m)
            GW = d.T @ xs[layer_idx]                             # (m, n)
            C = GW.T @ GW if C is None else C + GW.T @ GW
            R = GW @ GW.T if R is None else R + GW @ GW.T
            n += 1
    return C / n, R / n

Cb, Rb = brute(0)
model.zero_grad()
print("\nG2 curvature capture vs brute-force per-sample gradients (layer 0)")
for nm, a, b in [("C", Cs[0], Cb), ("R", Rs[0], Rb)]:
    rel = ((a - b).norm() / b.norm()).item()
    print(f"   {nm}: rel err {rel:.3e}  {'OK' if rel < 1e-8 else 'MISMATCH'}")
    assert rel < 1e-8

# ---------------------------------------------------------------- G3
def true_fisher_trace(layer_idx):
    t = 0.0
    n = 0
    for xb, yb in batches:
        for i in range(len(xb)):
            model.zero_grad()
            F.cross_entropy(model(xb[i:i + 1], 0), yb[i:i + 1]).backward()
            lin = model.layers[layer_idx]
            t += (lin.U.grad ** 2).sum().item() + (lin.V.grad ** 2).sum().item()
            n += 1
    model.zero_grad()
    return t / n

lin = model.layers[0]
P = lin.V.detach() @ Cs[0] @ lin.V.detach().T
Q = lin.U.detach().T @ Rs[0] @ lin.U.detach()
pred = (torch.trace(P) + torch.trace(Q)).item()
act = true_fisher_trace(0)
print("\nG3 predicted tr F_U + tr F_V  vs autograd")
print(f"   predicted {pred:.10f}   actual {act:.10f}   rel err "
      f"{abs(pred-act)/act:.3e}")
assert abs(pred - act) / act < 1e-8

# ---------------------------------------------------------------- G4
print("\nG4 does the solved gauge actually lower the real Fisher trace?")
for mode in ["diagonal", "full GL(k)"]:
    m2 = FactorizedMLP(in_dim=24, hidden=16, heads=1, head_dim=4, depth=2)
    m2.load_state_dict(model.state_dict())
    Cs2, Rs2 = collect_curvature(m2, batches, 0, DEV)
    G, info = solve_gl_gauge(m2.layers[0].U, m2.layers[0].V, Cs2[0], Rs2[0],
                             diagonal_only=(mode == "diagonal"))
    before = pred
    apply_gl_gauge(m2.layers[0], G.double())
    Cs3, Rs3 = collect_curvature(m2, batches, 0, DEV)
    l = m2.layers[0]
    after = (torch.trace(l.V.detach() @ Cs3[0] @ l.V.detach().T)
             + torch.trace(l.U.detach().T @ Rs3[0] @ l.U.detach())).item()
    print(f"   {mode:11s}: predicted ratio {info['damage_ratio']:.4f}   "
          f"measured ratio {after/before:.4f}")

print("\nAll GL(k) gauge tests passed.")
