"""TARC at realistic scale: hidden=256, batch=128 (nC=256), P~270k.

Forms J_B explicitly (256 x 270k float32 = 276MB) to get the EXACT projector,
then compares: cheap K-step Krylov, step-4-only, and exact.
Also times the real matrix-free implementation on MPS.
"""
from __future__ import annotations

import sys, time
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

sys.path.insert(0, "/Users/vito/development/continual-learning-research")
from clbench.data import split_mnist
from clbench.models import MLP

ROOT = "/Users/vito/development/continual-learning-research/data"
torch.manual_seed(0)


def flat_p(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def exact_jacobian(model, x, task):
    """J_B (nC x P) by nC backward passes."""
    model.zero_grad()
    out = model(x, task).reshape(-1)
    nC = out.numel()
    ps = [p for p in model.parameters()]
    P = sum(p.numel() for p in ps)
    J = torch.zeros(nC, P)
    for i in range(nC):
        gs = torch.autograd.grad(out[i], ps, retain_graph=(i < nC - 1),
                                 allow_unused=True)
        J[i] = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                          for g, p in zip(gs, ps)])
    return J.detach()


def main():
    tasks = split_mnist(root=ROOT, batch_size=128, seed=0)
    x, y = next(iter(tasks[0]["train_loader"]))

    model = MLP(hidden=256, heads=5, head_dim=2)
    anchor = flat_p(model).clone()

    # train task 0 so theta drifts from the anchor (realistic h)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(2):
        for xb, yb in tasks[0]["train_loader"]:
            opt.zero_grad()
            F.cross_entropy(model(xb, 0), yb).backward()
            opt.step()
    theta = flat_p(model)
    h = anchor - theta
    P = theta.numel()
    nC = x.shape[0] * 2
    print(f"P = {P},  nC = {nC},  null dim = {P-nC} ({100*(P-nC)/P:.3f}% of space)")
    print(f"||h|| = {h.norm():.4f}\n")

    t0 = time.time()
    J = exact_jacobian(model, x, 0)
    print(f"exact J built in {time.time()-t0:.1f}s, shape {tuple(J.shape)}")
    sv = torch.linalg.svdvals(J.double())
    rank = int((sv > sv[0] * 1e-7).sum())
    print(f"rank(J) = {rank}/{nC}, sigma_max={sv[0]:.3e}, sigma_min(eff)={sv[rank-1]:.3e}, "
          f"cond(J)={sv[0]/sv[rank-1]:.3e}, cond(G)={(sv[0]/sv[rank-1])**2:.3e}\n")

    Jd = J.double(); hd = h.double()
    G = Jd @ Jd.T
    Ginv = torch.linalg.pinv(G, rtol=1e-9)
    h_row = Jd.T @ (Ginv @ (Jd @ hd))

    # gradient at theta
    model.zero_grad()
    F.cross_entropy(model(x, 0), y).backward()
    g = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).reshape(-1)
                   for p in model.parameters()]).double()

    rnd = torch.randn(P, dtype=torch.float64)
    rnd_row = Jd.T @ (Ginv @ (Jd @ rnd))
    print("HOW MUCH OF h LIVES IN row(J_B)  (what TARC removes)")
    print(f"  ||P_row h||/||h||       = {h_row.norm()/hd.norm():.5f}")
    print(f"  ||P_row rand||/||rand|| = {rnd_row.norm()/rnd.norm():.5f}")
    print(f"  sqrt(nC/P) isotropic    = {(nC/P)**0.5:.5f}")
    print(f"  alignment vs random     = {(h_row.norm()/hd.norm())/(rnd_row.norm()/rnd.norm()):.2f}x")
    print(f"  cos(g,h) = {(g@hd/(g.norm()*hd.norm())).item():+.5f}\n")

    print("CHEAP KRYLOV PROJECTOR (rho = ||J h_k|| / ||J h||)")
    hk = hd.clone(); v0 = (Jd @ hd).norm()
    for k in range(1, 21):
        v = Jd @ hk; w = Jd.T @ v; z = Jd @ w
        a = (w @ w) / (z @ z)
        hk = hk - a * w
        if k in (1, 2, 3, 5, 10, 20):
            print(f"  K={k:2d}  rho={((Jd@hk).norm()/v0).item():.6f}   "
                  f"dist to exact ||h_k-Pi h||/||h|| = {(hk-(hd-h_row)).norm()/hd.norm():.6f}")

    # step 4 only vs step 3+4
    h34 = hk - (g @ hk) / (g @ g) * g
    h4 = hd - (g @ hd) / (g @ g) * g
    hex_ = hd - h_row
    print(f"\nPREDICTION CHANGE ||J h_par||  (lower = more prediction-neutral)")
    print(f"  raw h        : {(Jd@hd).norm():.4e}   (norm removed: 0.0%)")
    print(f"  step4 only   : {(Jd@h4).norm():.4e}   (norm removed: {100*(hd-h4).norm()/hd.norm():.2f}%)")
    print(f"  step3+4 (K=1): {(Jd@(hk if False else h34)).norm():.4e}   (norm removed: {100*(hd-h34).norm()/hd.norm():.2f}%)")
    print(f"  exact Pi     : {(Jd@hex_).norm():.4e}   (norm removed: {100*(hd-hex_).norm()/hd.norm():.2f}%)")

    # ---- TIMING: matrix-free, on the best available device -------------
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = MLP(hidden=256, heads=5, head_dim=2).to(dev)
    xb = x.to(dev); yb = y.to(dev)
    names = [n for n, _ in m.named_parameters()]
    pd = {n: p.detach().clone() for n, p in m.named_parameters()}

    def baseline_step():
        m.zero_grad()
        F.cross_entropy(m(xb, 0), yb).backward()

    def tarc_extra():
        # v = J h  (jvp), w = J^T v (vjp), z = J w (jvp)
        tang = {n: torch.randn_like(p) for n, p in pd.items()}
        f = lambda pp: functional_call(m, pp, (xb, 0)).reshape(-1)
        _, v = jvp(f, (pd,), (tang,))
        out = functional_call(m, {n: p.requires_grad_(True) for n, p in pd.items()}, (xb, 0)).reshape(-1)
        w = torch.autograd.grad((out * v.detach()).sum(), list(pd.values()), allow_unused=True)
        w = [torch.zeros_like(p) if wi is None else wi for wi, p in zip(w, pd.values())]
        wd = {n: wi for n, wi in zip(names, w)}
        _, z = jvp(f, (pd,), (wd,))
        return z

    for fn, tag in ((baseline_step, "baseline fwd+bwd"), (tarc_extra, "TARC extra 2xJVP+1xVJP")):
        for _ in range(3):
            fn()
        if dev.type == "mps":
            torch.mps.synchronize()
        t = time.time()
        for _ in range(20):
            fn()
        if dev.type == "mps":
            torch.mps.synchronize()
        print(f"\n  {tag:26s}: {1000*(time.time()-t)/20:.2f} ms/step on {dev.type}")


if __name__ == "__main__":
    main()
