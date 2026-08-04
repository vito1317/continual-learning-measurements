"""Verify TARC's math claims numerically against exact linear algebra.

Small model => we can form J_B explicitly (nC x P) and compute the EXACT
projector Pi_B = I - J^T (J J^T)^+ J. Then check:
  C1. grad L lies in row(J_B)                       [claim (1)]
  C2. Pi_B u gives dF = 0, dL = 0 to first order    [claim (2)]
  C3. alpha = ||w||^2/||z||^2 is the exact 1-D minimiser [claim (3)]
  C4. how much of h does the EXACT projector remove? (fraction in row space)
  C5. rho_t: residual left by the CHEAP K-step projector vs exact
  C6. Step 4 gives <g, h_par> = 0 exactly
"""
from __future__ import annotations

import sys
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

sys.path.insert(0, "/Users/vito/development/continual-learning-research")
from clbench.data import split_mnist
from clbench.models import MLP

torch.manual_seed(0)
dev = torch.device("cpu")  # need float64 + exact linalg -> CPU


def flat(d, names):
    return torch.cat([d[n].reshape(-1) for n in names])


def unflat(v, ref, names):
    out, i = {}, 0
    for n in names:
        k = ref[n].numel()
        out[n] = v[i:i + k].view_as(ref[n])
        i += k
    return out


def build_exact_jacobian(model, params, names, x, task):
    """Explicit J_B of shape (n*C, P) via per-output backward. float64."""
    P = sum(params[n].numel() for n in names)
    outs = []

    def fwd(pv):
        pd = unflat(pv, params, names)
        return functional_call(model, pd, (x, task)).reshape(-1)

    pv = flat(params, names).requires_grad_(True)
    Fv = fwd(pv)
    nC = Fv.numel()
    J = torch.zeros(nC, P, dtype=torch.float64)
    for i in range(nC):
        g, = torch.autograd.grad(Fv[i], pv, retain_graph=(i < nC - 1))
        J[i] = g
    return J.detach(), Fv.detach()


def main():
    # small net + small batch so the exact Jacobian is tractable
    tasks = split_mnist(root="/Users/vito/development/continual-learning-research/data",
                        batch_size=16, seed=0)
    x, y = next(iter(tasks[0]["train_loader"]))
    x, y = x.double(), y

    model = MLP(hidden=32, heads=5, head_dim=2).double()
    params = {n: p.detach().clone() for n, p in model.named_parameters()}
    names = list(params.keys())
    P = sum(params[n].numel() for n in names)
    n, C = x.shape[0], 2
    nC = n * C
    print(f"P = {P}, n = {n}, C = {C}, nC = {nC}, dim null(J_B) = {P - nC}")
    print(f"null space is {100*(P-nC)/P:.3f}% of parameter space\n")

    # ---- exact Jacobian ------------------------------------------------
    J, Fv = build_exact_jacobian(model, params, names, x, 0)
    rank = torch.linalg.matrix_rank(J, tol=1e-9).item()
    svals = torch.linalg.svdvals(J)
    print(f"rank(J_B) = {rank} (max possible {min(nC,P)})")
    print(f"sigma_max = {svals[0]:.4e}  sigma_min = {svals[rank-1]:.4e}  "
          f"cond = {svals[0]/svals[rank-1]:.3e}")
    print(f"G = J J^T cond = {(svals[0]/svals[rank-1])**2:.3e}\n")

    # ---- C1: gradient lies in row(J) ----------------------------------
    pv = flat(params, names).requires_grad_(True)

    def loss_fn(pvec):
        pd = unflat(pvec, params, names)
        return F.cross_entropy(functional_call(model, pd, (x, 0)), y)

    g, = torch.autograd.grad(loss_fn(pv), pv)
    g = g.detach()
    # projector onto row(J) = J^T (JJ^T)^+ J
    Gm = J @ J.T
    Ginv = torch.linalg.pinv(Gm, rtol=1e-10)
    row_of = lambda u: J.T @ (Ginv @ (J @ u))
    g_row = row_of(g)
    print(f"C1  ||g - P_row g|| / ||g|| = {(g-g_row).norm()/g.norm():.3e}  "
          f"(claim: ~0, gradient is entirely in row space)")

    # ---- C2: exact projector kills dF and dL to first order -----------
    Pi = lambda u: u - row_of(u)
    u = torch.randn(P, dtype=torch.float64)
    u = Pi(u)
    print(f"C2  ||J (Pi u)|| / ||J|| ||u|| = "
          f"{(J@u).norm()/(J.norm()*u.norm()):.3e}   (dF = 0 to 1st order)")
    print(f"C2  <g, Pi u> / (||g|| ||u||)   = "
          f"{(g@u/(g.norm()*u.norm())).item():.3e}   (dL = 0 exactly)\n")

    # ---- build a REALISTIC h: train a bit so theta drifts from anchor --
    anchor = flat(params, names).clone()
    m2 = MLP(hidden=32, heads=5, head_dim=2).double()
    m2.load_state_dict({k: v.clone() for k, v in model.state_dict().items()})
    opt = torch.optim.Adam(m2.parameters(), lr=1e-3)
    for ep in range(2):
        for xb, yb in tasks[0]["train_loader"]:
            opt.zero_grad()
            F.cross_entropy(m2(xb.double(), 0), yb).backward()
            opt.step()
    theta = torch.cat([p.detach().reshape(-1) for p in m2.parameters()])
    h = anchor - theta
    print(f"realistic h = a - theta:  ||h|| = {h.norm():.4f}, "
          f"||theta - a|| / ||a|| = {h.norm()/anchor.norm():.4f}")

    # Jacobian at the TRAINED point (that's where homing happens)
    params2 = {n_: p.detach().clone() for n_, p in m2.named_parameters()}
    J2, _ = build_exact_jacobian(m2, params2, names, x, 0)
    G2 = J2 @ J2.T
    G2inv = torch.linalg.pinv(G2, rtol=1e-10)
    row2 = lambda u_: J2.T @ (G2inv @ (J2 @ u_))
    sv2 = torch.linalg.svdvals(J2)
    r2 = torch.linalg.matrix_rank(J2, tol=1e-9).item()

    pv2 = flat(params2, names).requires_grad_(True)

    def loss2(pvec):
        pd = unflat(pvec, params2, names)
        return F.cross_entropy(functional_call(m2, pd, (x, 0)), y)

    g2, = torch.autograd.grad(loss2(pv2), pv2)
    g2 = g2.detach()

    # ---- C4: how much of h is in row(J_B)? ----------------------------
    h_row = row2(h)
    frac = h_row.norm() / h.norm()
    rand = torch.randn(P, dtype=torch.float64)
    frac_rand = row2(rand).norm() / rand.norm()
    print(f"\nC4  ||P_row h|| / ||h||        = {frac:.5f}   <- TARC removes this")
    print(f"C4  ||P_row rand|| / ||rand||  = {frac_rand:.5f}   <- random-vector baseline")
    print(f"C4  sqrt(nC/P) (isotropic)     = {(nC/P)**0.5:.5f}")
    print(f"C4  alignment ratio h vs random = {frac/frac_rand:.3f}x")
    print(f"C4  cos(g2, h) = {(g2@h/(g2.norm()*h.norm())).item():+.5f}")

    # ---- C3 + C5: cheap Krylov projector vs exact ---------------------
    print("\nC5  cheap K-step Krylov projector, residual rho = ||J h_k||/||J h||")
    hk = h.clone()
    v0n = (J2 @ h).norm()
    for k in range(1, 11):
        v = J2 @ hk
        w = J2.T @ v
        z = J2 @ w
        alpha = (w @ w) / (z @ z + 1e-300)
        # C3: verify alpha is the exact 1-D minimiser
        if k == 1:
            import numpy as np
            f = lambda a_: ((v - a_ * z) ** 2).sum().item()
            eps_ = alpha.item() * 1e-4
            num = (f(alpha.item() + eps_) - f(alpha.item() - eps_)) / (2 * eps_)
            print(f"    C3 d/dalpha ||J(h-alpha w)||^2 at alpha* = {num:.3e} (should be ~0) OK")
            print(f"    C3 alpha* = ||w||^2/||z||^2 = {alpha.item():.6e}")
        hk = hk - alpha * w
        rho = (J2 @ hk).norm() / v0n
        exact_rho = (J2 @ Pi(h) if False else J2 @ (h - h_row)).norm() / v0n
        if k <= 5 or k == 10:
            print(f"    K={k:2d}  rho = {rho:.6f}   "
                  f"||h_k - Pi_exact h||/||h|| = {(hk-(h-h_row)).norm()/h.norm():.6f}")
    print(f"    exact projector rho = {((J2@(h-h_row)).norm()/v0n).item():.3e}")

    # ---- C6: Step 4 exactness -----------------------------------------
    hp = hk.clone()
    hp = hp - (g2 @ hp) / (g2 @ g2 + 1e-12) * g2
    print(f"\nC6  <g, h_par> after step 4 = {(g2@hp).item():.3e} "
          f"(rel {(g2@hp/(g2.norm()*hp.norm())).item():.3e}) -> exact, OK")

    # ---- what does step 4 ALONE achieve vs step 3+4? -------------------
    h4only = h - (g2 @ h) / (g2 @ g2) * g2
    print(f"\nSTEP-4-ONLY vs STEP-3+4 (the ablation that actually matters):")
    print(f"    ||h - h_step4only|| / ||h|| = {(h-h4only).norm()/h.norm():.5f}")
    print(f"    ||h - h_step34||   / ||h|| = {(h-hp).norm()/h.norm():.5f}")
    print(f"    ||J h||        = {(J2@h).norm():.4e}")
    print(f"    ||J h_4only||  = {(J2@h4only).norm():.4e}")
    print(f"    ||J h_34||     = {(J2@hp).norm():.4e}")
    print(f"    ||J Pi_exact h||= {(J2@(h-h_row)).norm():.4e}")


if __name__ == "__main__":
    main()
