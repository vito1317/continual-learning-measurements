"""MFBG — Matrix Fisher-Balanced Gauge, over the full GL(k) group.

WHY THIS EXISTS
---------------
FBG (clbench/fbg.py) works but is capped: for ReLU the layer-local
function-preserving maps are exactly the nonnegative monomial matrices
(permutation x positive diagonal), and permutations are invisible to a
per-coordinate optimizer. That leaves one scalar per hidden unit -- ~1k
degrees of freedom against ~270k parameters, which is why the measured
effect tops out around +1.2 points.

Factorizing a layer buys a vastly larger exact symmetry. With W = U V,
U in R^{m x k}, V in R^{k x n}:

    U -> U G ,   V -> G^-1 V        for ANY G in GL(k)

leaves W -- and therefore the function, and therefore every activation in
the network -- literally unchanged. That is k^2 gauge dimensions per layer
instead of k. For k = 256: 65,536 instead of 256.

A useful consequence of W being untouched: the layers DO NOT COUPLE. In the
ReLU case rescaling a unit rewrites two adjacent weight matrices, so the
solve needs coordinate descent. Here each layer's gauge is internal, so
every layer is solved independently, in one shot.

THE OBJECTIVE, AND ITS CLOSED FORM
----------------------------------
Per-sample gradient wrt the effective weight is G_W = delta x^T, with x the
layer input and delta = dL/dy. Then grad_U = G_W V^T and grad_V = U^T G_W, so
the Adam damage (alpha=0, |dtheta_i| ~ kappa) is kappa^2 (tr F_U + tr F_V) with

    tr F_U = tr(V C V^T),   C = E[G_W^T G_W] = E[ ||x||^2  delta delta^T ]... no:
                            C = E[G_W^T G_W] = E[ ||delta||^2  x x^T ]   (n x n)
    tr F_V = tr(U^T R U),   R = E[G_W G_W^T] = E[ ||x||^2  delta delta^T ]  (m x m)

Under the gauge, with P = V C V^T and Q = U^T R U (both k x k PSD):

    D(G) = tr(P X^-1) + tr(Q X),      X = G G^T

D depends on G ONLY through X, so the orthogonal factor of G is a null
direction (verified: 1.4e-12 over 500 random rotations). Stationarity gives
P = X Q X, hence

    X* = Q^{-1/2} ( Q^{1/2} P Q^{1/2} )^{1/2} Q^{-1/2}
    D* = 2 tr( (P Q)^{1/2} )   <=   tr(P) + tr(Q) = D(I)

the MATRIX AM-GM -- exactly the matrix generalization of FBG's scalar
2*sqrt(AB) <= A+B. Verified numerically: stationarity to 4.6e-15, the optimum
matches 2tr((PQ)^{1/2}) to 10 digits, and 4000 random probes never beat it.

RELATION TO R-EWC
-----------------
Rotate your Networks (Liu et al., ICPR 2018) also reparametrizes a network
to fight forgetting using the Fisher -- but with a ROTATION, chosen to
diagonalize the FIM so EWC's diagonal approximation is more faithful.
Rotations preserve tr F exactly (5.7e-14 measured), so R-EWC's lever cannot
move this objective, and this objective's optimum is blind to R-EWC's lever.
Writing G = X^{1/2} R, R-EWC optimizes R and MFBG optimizes X. Disjoint
halves of the same group.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import BaseLearner


# ----------------------------------------------------------------------
# Architecture
# ----------------------------------------------------------------------
class FactorizedLinear(nn.Module):
    """y = U V x + b, initialised to match a dense Linear in distribution."""

    def __init__(self, n_in: int, n_out: int, k: int | None = None):
        super().__init__()
        self.k = k or min(n_in, n_out)
        dense = nn.Linear(n_in, n_out)
        # balanced SVD factorisation of the dense init: exactly equal function
        with torch.no_grad():
            Um, S, Vh = torch.linalg.svd(dense.weight, full_matrices=False)
            r = self.k
            s = S[:r].clamp_min(1e-12).sqrt()
            self.U = nn.Parameter(Um[:, :r] * s)
            self.V = nn.Parameter(s[:, None] * Vh[:r])
            self.bias = nn.Parameter(dense.bias.detach().clone())
        self._x = None
        self._d = None

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            x = x.detach().requires_grad_(True) if not x.requires_grad else x
        y = F.linear(F.linear(x, self.V), self.U, self.bias)
        return y

    def weight_eff(self):
        return self.U @ self.V


class FactorizedMLP(nn.Module):
    """Same shape as clbench.models.MLP, body layers factorized.

    Heads stay dense: they are tiny (2-10 outputs) and factorizing them would
    add no gauge freedom worth having.
    """

    def __init__(self, in_dim: int = 784, hidden: int = 256, heads: int = 5,
                 head_dim: int = 2, depth: int = 2, k: int | None = None):
        super().__init__()
        self.depth = depth
        self.layers = nn.ModuleList()
        d = in_dim
        for _ in range(depth):
            self.layers.append(FactorizedLinear(d, hidden, k))
            d = hidden
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, head_dim) for _ in range(heads)])

    def forward(self, x, task: int = 0):
        for lin in self.layers:
            x = F.relu(lin(x))
        return self.heads[task](x)


# ----------------------------------------------------------------------
# Curvature capture: C = E[||delta||^2 x x^T],  R = E[||x||^2 delta delta^T]
# ----------------------------------------------------------------------
class _Capture:
    """Accumulate the two second-moment factors per factorized layer.

    The per-sample gradient wrt the effective weight of a linear map is the
    outer product delta_i x_i^T, so
        R = E[ (delta x^T)(delta x^T)^T ] = E[ ||x||^2 delta delta^T ]
        C = E[ (delta x^T)^T(delta x^T) ] = E[ ||delta||^2 x x^T ]
    Both are exact -- no Kronecker factorization is being assumed here, unlike
    K-FAC, because only these two matrices are ever needed.
    """

    def __init__(self, model: FactorizedMLP):
        self.model = model
        self.C = [None] * len(model.layers)
        self.R = [None] * len(model.layers)
        self.n = 0
        self._h = []

    def __enter__(self):
        for i, lin in enumerate(self.model.layers):
            self._h.append(lin.register_forward_hook(self._mk_fwd(i)))
            self._h.append(lin.register_full_backward_hook(self._mk_bwd(i)))
        return self

    def __exit__(self, *a):
        for h in self._h:
            h.remove()
        self._h = []

    def _mk_fwd(self, i):
        def hook(mod, inp, out):
            mod._x = inp[0].detach()
        return hook

    def _mk_bwd(self, i):
        def hook(mod, gin, gout):
            x = mod._x                       # (B, n)
            d = gout[0].detach()             # (B, m), already averaged by 1/B
            B = x.shape[0]
            d = d * B                        # recover per-sample gradients
            xn = (x * x).sum(1)              # ||x||^2
            dn = (d * d).sum(1)              # ||delta||^2
            Ci = (x * dn[:, None]).T @ x     # (n, n)
            Ri = (d * xn[:, None]).T @ d     # (m, m)
            self.C[i] = Ci if self.C[i] is None else self.C[i] + Ci
            self.R[i] = Ri if self.R[i] is None else self.R[i] + Ri
            if i == 0:
                self.n += B
        return hook

    def finish(self):
        n = max(self.n, 1)
        return ([c / n for c in self.C], [r / n for r in self.R])


def collect_curvature(model: FactorizedMLP, loader, task, device,
                      max_batches: int = 1_000_000):
    model.train()          # hooks need the training path; no optimizer step
    cap = _Capture(model)
    with cap:
        for nb, (x, y) in enumerate(loader):
            if nb >= max_batches:
                break
            model.zero_grad()
            F.cross_entropy(model(x.to(device), task), y.to(device)).backward()
    model.zero_grad()
    return cap.finish()


# ----------------------------------------------------------------------
# The GL(k) solve
# ----------------------------------------------------------------------
def _sym(M):
    return (M + M.transpose(-1, -2)) / 2


def _sqrtm(M, eps=1e-10):
    w, V = torch.linalg.eigh(_sym(M))
    return V @ torch.diag(w.clamp_min(eps).sqrt()) @ V.T


def _invsqrtm(M, eps=1e-10):
    w, V = torch.linalg.eigh(_sym(M))
    return V @ torch.diag(w.clamp_min(eps).rsqrt()) @ V.T


def _clamp_cond(X, clamp: float):
    """Bound the anisotropy of X: eigenvalues clipped to [g/c, g*c] around
    their geometric mean g, so cond(X) <= clamp^2.

    Not a numerical band-aid. The damage model is a LOCAL quadratic
    approximation, and an unconstrained X* can be wildly anisotropic -- which
    both leaves the region where the model is valid and destroys the float32
    conditioning of U and G^-1 V even though their product is exact. This is
    the same trust region FBG already applies to its diagonal gauge.
    """
    if not clamp or clamp <= 1:
        return X
    w, Vx = torch.linalg.eigh(_sym(X))
    w = w.clamp_min(1e-30)
    g = w.log().mean().exp()
    w = w.clamp(g / clamp, g * clamp)
    return Vx @ torch.diag(w) @ Vx.T


def solve_gl_gauge(U, V, C, R, ridge: float = 1e-6, diagonal_only: bool = False,
                   clamp: float = 0.0):
    """Closed-form optimal G for one factorized layer. Returns (G, info)."""
    # MPS has no float64, and the eigendecompositions here need the headroom
    U, V, C, R = (t.detach().cpu().double() for t in (U, V, C, R))
    k = U.shape[1]
    P = _sym(V @ C @ V.T)
    Q = _sym(U.T @ R @ U)
    sc = (P.diagonal().mean() + Q.diagonal().mean()).clamp_min(1e-30)
    P = P + ridge * sc * torch.eye(k, dtype=P.dtype)
    Q = Q + ridge * sc * torch.eye(k, dtype=Q.dtype)

    d0 = torch.trace(P) + torch.trace(Q)
    if diagonal_only:
        # FBG's subgroup inside GL(k): X restricted to positive diagonal.
        # min_x sum_i (P_ii/x_i + Q_ii x_i) -> x_i = sqrt(P_ii/Q_ii)
        x = (P.diagonal() / Q.diagonal()).clamp_min(1e-12).sqrt()
        X = torch.diag(x)
    else:
        Qh, Qmh = _sqrtm(Q), _invsqrtm(Q)
        X = _sym(Qmh @ _sqrtm(Qh @ P @ Qh) @ Qmh)
    cond_raw = float(torch.linalg.cond(X))
    X = _clamp_cond(X, clamp)
    d1 = torch.trace(P @ torch.linalg.inv(X)) + torch.trace(Q @ X)
    G = _sqrtm(X)
    return G.float(), {"damage_before": float(d0), "damage_after": float(d1),
                       "damage_ratio": float(d1 / d0),
                       "cond_X_unclamped": cond_raw,
                       "cond_X": float(torch.linalg.cond(X))}


@torch.no_grad()
def apply_gl_gauge(lin: FactorizedLinear, G: torch.Tensor) -> None:
    """U <- U G, V <- G^-1 V. The effective weight U V is unchanged."""
    dt, dev = lin.U.dtype, lin.U.device
    # invert in float64 on the CPU (MPS has neither float64 nor a stable inv)
    G64 = G.detach().cpu().double()
    Ginv = torch.linalg.inv(G64).to(device=dev, dtype=dt)
    Gd = G64.to(device=dev, dtype=dt)
    lin.U.copy_(lin.U @ Gd)
    lin.V.copy_(Ginv @ lin.V)


# ----------------------------------------------------------------------
# Learners
# ----------------------------------------------------------------------
class FactorizedFinetune(BaseLearner):
    """Control: the factorized architecture, no gauge intervention."""

    def _regauge(self, task, loader) -> None:
        pass

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                F.cross_entropy(self.model(x, self._h(task)), y).backward()
                opt.step()
        self._regauge(task, loader)


class MFBG(FactorizedFinetune):
    """Optimal GL(k) gauge at every task boundary."""

    def __init__(self, *args, diagonal_only: bool = False,
                 ridge: float = 1e-6, clamp: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.diagonal_only = diagonal_only
        self.ridge = ridge
        self.clamp = clamp
        self.gauge_log: list[dict] = []

    def _gauges(self, task, loader):
        Cs, Rs = collect_curvature(self.model, loader, self._h(task),
                                   self.device, max_batches=40)
        out = []
        for lin, C, R in zip(self.model.layers, Cs, Rs):
            out.append(solve_gl_gauge(lin.U, lin.V, C, R, self.ridge,
                                      self.diagonal_only, self.clamp))
        return out

    def _regauge(self, task, loader) -> None:
        for lin, (G, info) in zip(self.model.layers, self._gauges(task, loader)):
            apply_gl_gauge(lin, G)
            self.gauge_log.append(info)


class MFBGDiag(MFBG):
    """FBG's diagonal subgroup, inside the same factorized architecture.

    Isolates how much of the gain comes from going full-matrix rather than
    from factorizing or from regauging at all.
    """

    def __init__(self, *args, **kw):
        super().__init__(*args, diagonal_only=True, **kw)


class MFBGRandom(MFBG):
    """Control: a random gauge of the same spectral magnitude as the optimal
    one. If this matches MFBG, the effect is not the objective."""

    def _regauge(self, task, loader) -> None:
        for lin, (G, info) in zip(self.model.layers, self._gauges(task, loader)):
            w = torch.linalg.eigvalsh(_sym(G.double() @ G.double().T)).clamp_min(1e-12)
            perm = w[torch.randperm(len(w))]
            Rr, _ = torch.linalg.qr(torch.randn(len(w), len(w), dtype=torch.float64))
            Grand = (Rr @ torch.diag(perm.sqrt()) @ Rr.T).float()
            apply_gl_gauge(lin, Grand)
            info["control"] = "random gauge, matched spectrum"
            self.gauge_log.append(info)
