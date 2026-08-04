"""FBG — Fisher-Balanced Gauge.

A continual-learning consolidation step that changes NOTHING about the
function the network computes, and NOTHING about what it can still learn,
yet provably lowers the forgetting a subsequent Euclidean optimizer inflicts.

------------------------------------------------------------------------
THE IDEA
------------------------------------------------------------------------
A ReLU network has an exact continuous symmetry. For a hidden unit j with
incoming row w_j (and bias b_j) and outgoing column v_j, the map

    w_j <- c_j w_j ,  b_j <- c_j b_j ,  v_j <- v_j / c_j      (c_j > 0)

leaves the computed function bit-for-bit unchanged, because
ReLU(c z) = c ReLU(z) for c > 0. The set of parameter vectors reachable
this way is the network's *gauge orbit*.

Every point on the orbit is the same function, but they are NOT the same
optimization problem. SGD and Adam act in Euclidean coordinates, so they
are not equivariant to this reparametrization: how much damage the next
task's updates do to the current function depends on WHERE ON THE ORBIT
we are sitting. The Fisher-Rao / Riemannian view says sharpness is
gauge-invariant — true, and precisely why this lever exists: the
invariant quantity is what a *natural-gradient* optimizer would see. Real
optimizers see the coordinate-dependent one.

So: before training the next task, slide the network along its own gauge
orbit to the point that minimizes predicted forgetting. Zero function
change, zero capacity change, closed form.

------------------------------------------------------------------------
THE OBJECTIVE
------------------------------------------------------------------------
Take EWC's own damage model: forgetting ~ sum_i F_i (dtheta_i)^2, with F
the accumulated diagonal Fisher of everything learned so far.

The optimizer decides dtheta. Model its per-coordinate step magnitude as
proportional to |g_i|^alpha:

    alpha = 0 : Adam / sign-SGD — step size is scale-free, |dtheta_i| ~ k
    alpha = 1 : plain SGD       — |dtheta_i| ~ k |g_i|

Under the gauge map, weight W^l[i,j] (from unit j in layer l-1 to unit i
in layer l) is multiplied by s = c^l_i / c^{l-1}_j. Reparametrizing a
coordinate by s divides its gradient by s, hence

    F^l[i,j] <- F^l[i,j] / s^2          (F is a mean of squared grads)
    (F g^2)^l[i,j] <- (F g^2)^l[i,j] / s^4

so both damage models shrink the mass as M / s^p, and

    D(c) = sum_l sum_{i,j} (c^{l-1}_j / c^l_i)^p * M^l[i,j]
    p = 2(1 + alpha),   M = F  (alpha=0)  or  M = F * g^2  (alpha=1)

with c fixed to 1 on the input units and on the output units (the head's
outputs are not positively homogeneous under softmax, and the input
dimensions are data). The sign is worth reading twice: inflating a unit's
incoming weights makes a fixed-size Adam step relatively smaller and so
does LESS damage — but the orbit forces the unit's outgoing weights down
by the same factor, which does more. The optimum is the balance point.

Holding the other scales fixed, each c^l_i solves

    min_c  A_i c^-p + B_i c^p     =>     c*_i = (A_i / B_i)^(1/(2p))

    A_i = incoming mass of unit i (its damage falls as c grows)
    B_i = outgoing mass of unit i (its damage rises as c grows)

and the minimum is 2 sqrt(A_i B_i) <= A_i + B_i by AM-GM, with equality
iff the unit is already balanced. So a sweep NEVER increases predicted
damage, and strictly decreases it unless the network is already at the
Fisher-balanced gauge. The layers couple (unit i's outgoing mass is unit
k's incoming mass), so we run a few coordinate-descent sweeps — the same
alternating scheme ENorm uses for its l_p objective.

------------------------------------------------------------------------
RELATION TO PRIOR WORK
------------------------------------------------------------------------
Equi-normalization (Stock et al., ICLR 2019) performs function-preserving
rescaling too, but balances the l_p NORM of consecutive matrices (i.e.
weight decay), for generalization/compression in single-task training.
Neural Mechanics (Kunin et al., ICLR 2021) analyses these symmetries as
conservation laws; Dinh et al. (2017) and the Fisher-geometric sharpness
line use them to argue Euclidean sharpness is meaningless. Dead-Direction
Conditioners (2026) build an optimizer that stops drifting along the
orbit. None of them *select* a gauge, none use Fisher as the balancing
weight, and none apply it to continual learning. Here the orbit is the
intervention: consolidation without a penalty, without stored data,
without frozen weights, and without any loss of plasticity.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F_nn

from .baselines import BaseLearner


# ----------------------------------------------------------------------
# Fisher / mass estimation
# ----------------------------------------------------------------------
def diagonal_fisher(model, loader, task, device, alpha: float = 0.0,
                    max_batches: int = 1_000_000) -> dict[str, torch.Tensor]:
    """Empirical diagonal Fisher (mean of squared true-label gradients).

    For alpha=1 the returned mass is F_i * g_i^2 where g is the mean
    gradient over the pass (SGD damage model); for alpha=0 it is F_i.
    """
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    gsum = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    model.eval()
    nb = 0
    for x, y in loader:
        if nb >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        F_nn.cross_entropy(model(x, task), y).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
                gsum[n] += p.grad.detach()
        nb += 1
    model.zero_grad()
    nb = max(nb, 1)
    for n in fisher:
        fisher[n] /= nb
        gsum[n] /= nb
    if alpha == 0.0:
        return fisher
    return {n: fisher[n] * gsum[n] ** 2 for n in fisher}


# ----------------------------------------------------------------------
# Gauge solve + apply, for the MLP in clbench.models
# ----------------------------------------------------------------------
def _depth(model) -> int:
    return getattr(model, "depth", 2)


def _mlp_layers(model):
    """Return the rescalable structure of clbench.models.MLP.

    hidden layers: body.0, body.2, ... (one rescalable unit group each)
    terminal layers (parallel, all read the last hidden layer): heads.k
    """
    d = _depth(model)
    out = {f"L{l}": (f"body.{2*l}.weight", f"body.{2*l}.bias")
           for l in range(d)}
    out["hidden"] = [out[f"L{l}"] for l in range(d)]
    out["heads"] = [(f"heads.{k}.weight", f"heads.{k}.bias")
                    for k in range(len(model.heads))]
    return out


def solve_gauge_n(model, mass: dict[str, torch.Tensor], alpha: float = 0.0,
                  sweeps: int = 20, clamp: float = 10.0,
                  eps: float = 1e-12) -> tuple[list[torch.Tensor], dict]:
    """Depth-general gauge solve. Returns (list of per-layer scales, info).

    Objective, with c^{-1} == 1 (inputs) and the head outputs fixed:
        D(c) = sum_l sum_{i,j} (c^{l-1}_j / c^l_i)^p M^l[i,j]
             + sum_l sum_i M^l_bias[i] / (c^l_i)^p
             + sum_{m,i} (c^{L-1}_i)^p Mhead[m,i]
    convex in log c, so coordinate descent converges to the unique optimum.
    """
    p = 2.0 * (1.0 + alpha)
    lay = _mlp_layers(model)
    L = _depth(model)
    W = [mass[w].detach().cpu().double() for w, _ in lay["hidden"]]
    B = [mass[b].detach().cpu().double() for _, b in lay["hidden"]]
    Mh = sum(mass[w] for w, _ in lay["heads"]).detach().cpu().double()
    cs = [torch.ones(W[l].shape[0], dtype=torch.float64) for l in range(L)]
    one = torch.ones(W[0].shape[1], dtype=torch.float64)

    def cin(l):
        return one if l == 0 else cs[l - 1]

    def damage():
        d = torch.zeros((), dtype=torch.float64)
        for l in range(L):
            d = d + (W[l] * (cin(l) ** p)[None, :] / (cs[l] ** p)[:, None]).sum()
            d = d + (B[l] / cs[l] ** p).sum()
        return d + (Mh * (cs[-1] ** p)[None, :]).sum()

    d0 = damage()
    for _ in range(sweeps):
        for l in range(L):
            A = (W[l] * (cin(l) ** p)[None, :]).sum(1) + B[l]
            if l < L - 1:
                Bo = (W[l + 1] / (cs[l + 1] ** p)[:, None]).sum(0)
            else:
                Bo = Mh.sum(0)
            cs[l] = (((A + eps) / (Bo + eps)) ** (1.0 / (2.0 * p))
                     ).clamp(1.0 / clamp, clamp)
    d1 = damage()
    info = {"damage_before": float(d0), "damage_after": float(d1),
            "damage_ratio": float(d1 / (d0 + eps)),
            "log10_spread": [float(c.log10().std()) for c in cs]}
    return [c.float() for c in cs], info


@torch.no_grad()
def apply_gauge_n(model, cs: list[torch.Tensor]) -> None:
    """Depth-general, exactly function-preserving gauge application."""
    sd = dict(model.named_parameters())
    lay = _mlp_layers(model)
    L = _depth(model)
    for l in range(L):
        w, b = lay["hidden"][l]
        c = cs[l].to(sd[w].device)
        sd[w].mul_(c[:, None])
        sd[b].mul_(c)
        if l < L - 1:
            sd[lay["hidden"][l + 1][0]].div_(c[None, :])
        else:
            for hw, _ in lay["heads"]:
                sd[hw].div_(c[None, :])


def solve_gauge(model, mass: dict[str, torch.Tensor], alpha: float = 0.0,
                sweeps: int = 20, clamp: float = 10.0,
                eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Depth-2 convenience wrapper over solve_gauge_n. Returns (c1, c2, info)."""
    cs, info = solve_gauge_n(model, mass, alpha=alpha, sweeps=sweeps,
                             clamp=clamp, eps=eps)
    info["c1_log10_spread"], info["c2_log10_spread"] = info["log10_spread"][:2]
    return cs[0], cs[1], info


def _solve_gauge_depth2_legacy(model, mass, alpha=0.0, sweeps=20,
                               clamp=10.0, eps=1e-12):
    """Original hand-rolled depth-2 solver, kept as an independent
    implementation to cross-check the depth-general one."""
    p = 2.0 * (1.0 + alpha)
    lay = _mlp_layers(model)
    M0 = mass[lay["L0"][0]]                       # (h1, in)
    M0b = mass[lay["L0"][1]]                      # (h1,)
    M1 = mass[lay["L1"][0]]                       # (h2, h1)
    M1b = mass[lay["L1"][1]]                      # (h2,)
    Mh = sum(mass[w] for w, _ in lay["heads"])    # (out, h2) summed over heads

    # the gauge solve is tiny and needs float64 headroom (masses span many
    # orders of magnitude); MPS has no float64, so do it on the CPU
    h1, h2 = M0.shape[0], M1.shape[0]
    M0, M0b, M1, M1b, Mh = (t.detach().cpu().double()
                            for t in (M0, M0b, M1, M1b, Mh))
    c1 = torch.ones(h1, dtype=torch.float64)
    c2 = torch.ones(h2, dtype=torch.float64)

    def damage(c1, c2):
        # layer 0: in-units are the data (c=1), out-units are h1
        d = (M0 / (c1 ** p)[:, None]).sum() + (M0b / c1 ** p).sum()
        # layer 1: in-units h1, out-units h2
        d += (M1 * (c1 ** p)[None, :] / (c2 ** p)[:, None]).sum()
        d += (M1b / c2 ** p).sum()
        # heads: in-units h2, out-units are logits (c=1)
        d += (Mh * (c2 ** p)[None, :]).sum()
        return d

    d0 = damage(c1, c2)
    for _ in range(sweeps):
        # ---- units of h1: incoming = row of M0 (+bias); outgoing = col of M1
        A1 = M0.sum(1) + M0b
        B1 = (M1 / (c2 ** p)[:, None]).sum(0)
        c1 = ((A1 + eps) / (B1 + eps)) ** (1.0 / (2.0 * p))
        c1 = c1.clamp(1.0 / clamp, clamp)
        # ---- units of h2: incoming = row of M1 * c1^p (+bias); outgoing = heads
        A2 = (M1 * (c1 ** p)[None, :]).sum(1) + M1b
        B2 = Mh.sum(0)
        c2 = ((A2 + eps) / (B2 + eps)) ** (1.0 / (2.0 * p))
        c2 = c2.clamp(1.0 / clamp, clamp)
    d1 = damage(c1, c2)
    info = {"damage_before": float(d0), "damage_after": float(d1),
            "damage_ratio": float(d1 / (d0 + eps)),
            "c1_log10_spread": float(c1.log10().std()),
            "c2_log10_spread": float(c2.log10().std())}
    return c1.float(), c2.float(), info


def apply_gauge(model, c1: torch.Tensor, c2: torch.Tensor) -> None:
    """Depth-2 convenience wrapper over apply_gauge_n."""
    apply_gauge_n(model, [c1, c2])


# ----------------------------------------------------------------------
# Learners
# ----------------------------------------------------------------------
class FBG(BaseLearner):
    """Plain finetuning + a Fisher-balanced regauge at every task boundary."""

    def __init__(self, *args, alpha: float = 0.0, sweeps: int = 20,
                 clamp: float = 10.0, gamma: float = 1.0,
                 regauge_every: int = 0, **kw):
        super().__init__(*args, **kw)
        self.alpha = alpha
        self.sweeps = sweeps
        self.clamp = clamp
        self.gamma = gamma          # decay on accumulated mass
        self.regauge_every = regauge_every   # 0 = boundaries only
        self.mass: dict[str, torch.Tensor] = {}
        self.gauge_log: list[dict] = []

    def _scale_map(self, cs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Per-parameter multiplier s induced by the gauge cs."""
        lay = _mlp_layers(self.model)
        L = len(cs)
        cs = [c.to(self.device) for c in cs]
        s: dict[str, torch.Tensor] = {}
        for l in range(L):
            w, b = lay["hidden"][l]
            s[w] = (cs[l][:, None] if l == 0
                    else cs[l][:, None] / cs[l - 1][None, :])
            s[b] = cs[l]
        for w, _ in lay["heads"]:
            s[w] = (1.0 / cs[-1])[None, :]
        return s

    @torch.no_grad()
    def _rescale_adam_state(self, opt, cs: list[torch.Tensor]) -> None:
        """Keep Adam's moments consistent with the new coordinates.

        A coordinate multiplied by s has its gradient divided by s, so the
        first moment scales as 1/s and the second as 1/s^2. Without this the
        optimizer would take a step sized for the old parametrization.
        """
        s = self._scale_map(cs)
        for n, p in self.model.named_parameters():
            if n not in s or p not in opt.state:
                continue
            st = opt.state[p]
            if "exp_avg" in st:
                st["exp_avg"] /= s[n]
                st["exp_avg_sq"] /= s[n] ** 2

    def _train_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        step = 0
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                F_nn.cross_entropy(self.model(x, self._h(task)), y).backward()
                opt.step()
                step += 1
                # Adam drifts off the optimal gauge as it trains, so for
                # regauge_every > 0 we slide back onto it periodically. Still
                # exactly function-preserving, so this cannot cost accuracy.
                if (self.regauge_every and self.mass
                        and step % self.regauge_every == 0):
                    cs, _ = solve_gauge_n(
                        self.model, self.mass, alpha=self.alpha,
                        sweeps=self.sweeps, clamp=self.clamp)
                    apply_gauge_n(self.model, cs)
                    self._transform_mass(cs)
                    self._rescale_adam_state(opt, cs)

    def _accumulate_mass(self, task: int, loader) -> None:
        m = diagonal_fisher(self.model, loader, self._h(task), self.device, self.alpha)
        for n, v in m.items():
            self.mass[n] = self.gamma * self.mass[n] + v if n in self.mass else v

    def _regauge(self) -> None:
        cs, info = solve_gauge_n(self.model, self.mass, alpha=self.alpha,
                                 sweeps=self.sweeps, clamp=self.clamp)
        apply_gauge_n(self.model, cs)
        # the gauge moves the mass too — keep the ledger consistent
        self._transform_mass(cs)
        self.gauge_log.append(info)

    @torch.no_grad()
    def _transform_mass(self, cs: list[torch.Tensor]) -> None:
        """Mass is a function of gradients, so it moves with the gauge:
        a coordinate multiplied by s has its mass divided by s^p."""
        p = 2.0 * (1.0 + self.alpha)
        for n, s in self._scale_map(cs).items():
            self.mass[n] /= s ** p

    def observe_task(self, task: int, loader) -> None:
        self._train_task(task, loader)
        self._accumulate_mass(task, loader)
        self._regauge()


class FBG_EWC(FBG):
    """FBG stacked on online EWC — the two are mechanically orthogonal.

    EWC restricts WHERE the optimizer may go; FBG changes the COORDINATES
    it goes there in. Nothing stops us doing both.
    """

    def __init__(self, *args, lam: float = 500.0, **kw):
        super().__init__(*args, **kw)
        self.lam = lam
        self.star: dict[str, torch.Tensor] = {}

    def _penalty(self) -> torch.Tensor:
        if not self.star:
            return torch.zeros((), device=self.device)
        loss = torch.zeros((), device=self.device)
        for n, p in self.model.named_parameters():
            if n in self.star:
                loss = loss + (self.mass[n] * (p - self.star[n]) ** 2).sum()
        return 0.5 * self.lam * loss

    @torch.no_grad()
    def _transform_anchor(self, cs: list[torch.Tensor]) -> None:
        """Move the EWC anchor along the gauge: it must keep denoting the
        same function, so it transforms exactly like the weights do."""
        for n, s in self._scale_map(cs).items():
            self.star[n] *= s

    def _train_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        step = 0
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                (F_nn.cross_entropy(self.model(x, self._h(task)), y)
                 + self._penalty()).backward()
                opt.step()
                step += 1
                if (self.regauge_every and self.mass
                        and step % self.regauge_every == 0):
                    cs, _ = solve_gauge_n(
                        self.model, self.mass, alpha=self.alpha,
                        sweeps=self.sweeps, clamp=self.clamp)
                    apply_gauge_n(self.model, cs)
                    self._transform_mass(cs)
                    self._rescale_adam_state(opt, cs)
                    # the EWC anchor lives in parameter space, so it has to
                    # be carried along the gauge too or the penalty would
                    # start pulling toward a point that is no longer the
                    # same function
                    if self.star:
                        self._transform_anchor(cs)

    def observe_task(self, task: int, loader) -> None:
        super().observe_task(task, loader)
        # anchor AFTER regauging, so the penalty is expressed in the new gauge
        self.star = {n: p.detach().clone()
                     for n, p in self.model.named_parameters()}


class EWCNoGauge(FBG_EWC):
    """Ablation: identical code path, regauge disabled (pure online EWC)."""

    def _regauge(self) -> None:
        self.gauge_log.append({"damage_ratio": 1.0})


# ----------------------------------------------------------------------
# Controls that isolate WHICH PART of the intervention does the work
# ----------------------------------------------------------------------
class RandomGauge(FBG):
    """Control: move along the orbit by the same amount, but in a random
    direction. If this matches FBG, the gain is from perturbation/rescaling
    per se and the Fisher objective is doing nothing."""

    def _regauge(self) -> None:
        cso, info = solve_gauge_n(self.model, self.mass, alpha=self.alpha,
                                  sweeps=self.sweeps, clamp=self.clamp)
        # random gauge with the SAME log-scale magnitude, shuffled
        cs = [c.log()[torch.randperm(len(c))].exp() for c in cso]
        apply_gauge_n(self.model, cs)
        self._transform_mass(cs)
        info["control"] = "random-permuted gauge"
        self.gauge_log.append(info)


class NormGauge(FBG):
    """Control: ENorm (Stock et al., ICLR 2019) — balance the l2 norms of
    consecutive weight matrices instead of the Fisher mass.

    ENorm minimizes sum (c_out/c_in)^2 W^2, which is our own objective with
    mass = W^2 and c inverted, so we reuse the identical solver. This is the
    direct prior-art control: same mechanism, different balancing weight.
    """

    def _regauge(self) -> None:
        wsq = {n: p.detach() ** 2 for n, p in self.model.named_parameters()}
        cs, info = solve_gauge_n(self.model, wsq, alpha=0.0,
                                 sweeps=self.sweeps, clamp=self.clamp)
        cs = [1.0 / c for c in cs]           # ENorm objective is the inverse
        apply_gauge_n(self.model, cs)
        self._transform_mass(cs)
        info["control"] = "ENorm l2-norm balancing"
        self.gauge_log.append(info)


class FBG_ER(BaseLearner):
    """FBG stacked on experience replay — the untested composition.

    FBG died against EWC because both read the same diagonal Fisher: once EWC
    suppresses movement on high-Fisher coordinates, regauging them buys nothing
    (REPORT.md 4.6, CI excluding FBG's solo gain). Replay reads no Fisher, so
    that absorption argument does not transfer: the gauge lowers the damage the
    new-task gradient stream does to fragile coordinates, while replay keeps
    the old loss in the objective. Mechanistically disjoint channels.

    Pre-registered: FBG+ER50 - ER50 >= +0.008, n=30 paired, p<0.05, else dead.
    """

    def __init__(self, *args, buffer_size: int = 50, alpha: float = 0.0,
                 sweeps: int = 20, clamp: float = 10.0, **kw):
        super().__init__(*args, **kw)
        from .baselines import Replay
        self._er = Replay.__new__(Replay)
        # share model/device/config with the wrapper
        self._er.__dict__.update(self.__dict__)
        self._er.buffer_size = buffer_size
        self._er.buf_x, self._er.buf_y, self._er.buf_t = [], [], []
        self._er._seen = 0
        self.alpha = alpha
        self.sweeps = sweeps
        self.clamp = clamp
        self.mass: dict[str, torch.Tensor] = {}
        self.gauge_log: list[dict] = []

    def observe_task(self, task: int, loader) -> None:
        self._er.model = self.model
        self._er.observe_task(task, loader)
        # accumulate Fisher mass and regauge, exactly as FBG does
        m = diagonal_fisher(self.model, loader, self._h(task), self.device,
                            self.alpha)
        for n, v in m.items():
            self.mass[n] = self.mass[n] + v if n in self.mass else v
        cs, info = solve_gauge_n(self.model, self.mass, alpha=self.alpha,
                                 sweeps=self.sweeps, clamp=self.clamp)
        apply_gauge_n(self.model, cs)
        p = 2.0 * (1.0 + self.alpha)
        lay = _mlp_layers(self.model)
        csd = [c.to(self.device) for c in cs]
        L = len(csd)
        for l in range(L):
            w, b = lay["hidden"][l]
            sw = (csd[l][:, None] if l == 0
                  else csd[l][:, None] / csd[l - 1][None, :])
            self.mass[w] /= sw ** p
            self.mass[b] /= csd[l] ** p
        for w, _ in lay["heads"]:
            self.mass[w] /= ((1.0 / csd[-1])[None, :]) ** p
        self.gauge_log.append(info)
