"""TARC implemented as specified, plus its ablations, on the clbench API.

Variants (via flags):
  use_proj=False, use_g=False  -> plain L2 homing  (TARC-noProj)
  use_proj=False, use_g=True   -> step-4 only      (A-GEM-shaped 1-D projection)
  use_proj=True,  use_g=True   -> full TARC
"""
from __future__ import annotations

import sys
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

sys.path.insert(0, "/Users/vito/development/continual-learning-research")
from clbench.baselines import BaseLearner


def _flat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


class TARC(BaseLearner):
    def __init__(self, *a, beta_max: float = 0.5, k_cg: int = 1,
                 use_proj: bool = True, use_g: bool = True,
                 every: int = 1, anchor_mode: str = "mean",
                 polish: bool = False, **kw):
        super().__init__(*a, **kw)
        self.beta_max = beta_max
        self.k_cg = k_cg
        self.use_proj = use_proj
        self.use_g = use_g
        self.every = every
        self.anchor_mode = anchor_mode
        self.polish = polish
        self.names = [n for n, _ in self.model.named_parameters()]
        self.plist = [p for _, p in self.model.named_parameters()]
        self.anchor = _flat([p.detach() for p in self.plist]).clone()
        self.k_tasks = 0
        self.log = {"rho": [], "pi": [], "dL_pred": [], "dL_true": []}

    # ---- flat <-> dict helpers -------------------------------------
    def _get_theta(self):
        return _flat([p.detach() for p in self.plist])

    def _set_theta(self, v):
        i = 0
        with torch.no_grad():
            for p in self.plist:
                k = p.numel()
                p.copy_(v[i:i + k].view_as(p))
                i += k

    def _to_dict(self, v):
        out, i = {}, 0
        for n, p in zip(self.names, self.plist):
            k = p.numel()
            out[n] = v[i:i + k].view_as(p)
            i += k
        return out

    def _grads_flat(self):
        return _flat([(torch.zeros_like(p) if p.grad is None else p.grad.detach())
                      for p in self.plist])

    # ---- Jacobian-vector products ----------------------------------
    def _jvp(self, pdict, x, task, tang_flat):
        f = lambda pp: functional_call(self.model, pp, (x, task)).reshape(-1)
        _, v = jvp(f, (pdict,), (self._to_dict(tang_flat),))
        return v

    def _vjp(self, out, v):
        gs = torch.autograd.grad((out * v).sum(), self.plist,
                                 retain_graph=True, allow_unused=True)
        return _flat([(torch.zeros_like(p) if g is None else g)
                      for g, p in zip(gs, self.plist)])

    # ---- one homing (retraction) step ------------------------------
    def _home(self, x, task, g, beta):
        theta = self._get_theta()
        h = self.anchor - theta
        hn0 = h.norm()
        rho = float("nan")

        if self.use_proj:
            pdict = {n: p.detach() for n, p in zip(self.names, self.plist)}
            out = functional_call(self.model, pdict, (x, task)).reshape(-1)
            # need a graph on the real params for the VJP
            out_g = self.model(x, task).reshape(-1)
            v0n = None
            for _ in range(self.k_cg):
                v = self._jvp(pdict, x, task, h)
                if v0n is None:
                    v0n = v.norm()
                w = self._vjp(out_g, v.detach())
                z = self._jvp(pdict, x, task, w)
                alpha = (w @ w) / (z @ z + 1e-12)
                h = h - alpha * w
            rho = float((self._jvp(pdict, x, task, h).norm() /
                         (v0n + 1e-12)).item())
            if rho > 0.3:          # safety gate from the spec
                beta = beta * 0.5

        if self.use_g:
            h = h - (g @ h) / (g @ g + 1e-12) * g

        self.log["rho"].append(rho)
        self.log["pi"].append(float((h.norm() / (hn0 + 1e-12)).item()))
        self.log["dL_pred"].append(float((beta * (g @ h)).item()))
        return theta + beta * h

    # ---- training ---------------------------------------------------
    def _train_epochs(self, task, loader, epochs, lr, force_beta=None, k_cg=None):
        k_save = self.k_cg
        if k_cg is not None:
            self.k_cg = k_cg
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        step = 0
        lbar0, n0 = 0.0, 0
        for _ in range(epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x, task), y)
                loss.backward()
                g = self._grads_flat()
                opt.step()

                lv = float(loss.item())
                if n0 < 50:
                    lbar0 = (lbar0 * n0 + lv) / (n0 + 1)
                    n0 += 1

                if force_beta is not None:
                    beta = force_beta
                else:
                    gate = max(0.0, min(1.0, 1.0 - lv / (lbar0 + 1e-12)))
                    beta = self.beta_max * gate
                if beta > 0 and step % self.every == 0:
                    b = beta * self.every
                    with torch.no_grad():
                        pre = float(F.cross_entropy(self.model(x, task), y).item())
                    new = self._home(x, task, g, b)
                    self._set_theta(new)
                    with torch.no_grad():
                        post = float(F.cross_entropy(self.model(x, task), y).item())
                    self.log["dL_true"].append(post - pre)
                step += 1
        self.k_cg = k_save

    def observe_task(self, task: int, loader) -> None:
        self._train_epochs(task, loader, self.epochs, self.lr)
        if self.polish:
            self._train_epochs(task, loader, 1, self.lr * 0.1,
                               force_beta=self.beta_max, k_cg=3)
        theta = self._get_theta()
        if self.anchor_mode == "mean":
            self.anchor = (self.k_tasks * self.anchor + theta) / (self.k_tasks + 1)
        elif self.anchor_mode == "prev":
            self.anchor = theta.clone()
        elif self.anchor_mode == "ema":
            self.anchor = 0.7 * self.anchor + 0.3 * theta
        self.k_tasks += 1
