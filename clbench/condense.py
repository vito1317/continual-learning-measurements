"""Condensed replay: store synthetic samples instead of real ones.

The measured case for trying this (CONSTRAINTS.md C8): at buffer 50 the gap to
an unlimited-buffer oracle at the same replay budget is +0.2146, and a balanced
-buffer ablation shows essentially ALL of it is diversity, not task balance. So
the bottleneck is that 50 real images cannot represent the old task. Every
selection rule -- herding, MIR, GSS -- is stuck behind that same wall, because
they all still store real images.

Synthetic samples are not. A learned image is not required to be a member of
the dataset, so 50 of them can in principle encode far more than 50 real ones.
This asks how much of the 21.5 points that buys.

MECHANISM. At each task boundary, learn a set S of n synthetic images with
fixed balanced labels so that the gradient they induce matches the gradient of
the full task:

    min_S  || grad_theta L(theta; S) - grad_theta L(theta; D_task) ||^2

matched layer-by-layer with a cosine distance, which is the standard gradient
-matching objective (Zhao, Mopuri & Bilen, ICLR 2021, "Dataset Condensation
with Gradient Matching"). Replay then uses S exactly as ER uses its reservoir,
so the comparison against ER at the same n is apples to apples: identical
replay budget, identical storage count, only the CONTENT differs.

This is not a damage forecast (C1): nothing predicts how much forgetting a step
will cause. It matches a gradient that is directly measured on real data.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .baselines import BaseLearner


def _flat_cos_dist(ga, gb):
    """Layer-wise cosine distance, the standard gradient-matching objective.

    Summed per layer rather than over one flat vector: a single global cosine
    is dominated by whichever layer has the largest gradient norm, and the
    small layers -- which is where task-specific structure lives here -- would
    contribute nothing.
    """
    total = 0.0
    for a, b in zip(ga, gb):
        a2, b2 = a.flatten(), b.flatten()
        total = total + (1 - F.cosine_similarity(a2, b2, dim=0, eps=1e-8))
    return total


class CondensedReplay(BaseLearner):
    """ER, but the buffer holds learned images rather than sampled ones."""

    def __init__(self, *args, buffer_size: int = 50, inner_steps: int = 400,
                 syn_lr: float = 0.1, match_batches: int = 8,
                 n_tasks: int = 5, init_from_data: bool = True,
                 robust: str = "none", match: str = "grad", n_ckpts: int = 5,
                 noise_frac: float = 0.5, **kw):
        super().__init__(*args, **kw)
        self.buffer_size = buffer_size
        self.inner_steps = inner_steps
        self.syn_lr = syn_lr
        self.match_batches = match_batches
        self.n_tasks = n_tasks
        self.init_from_data = init_from_data
        # C9 diagnosed single-state matching as the killer: images tuned to one
        # theta stop being data once the model drifts. Two state-robust modes:
        #   "traj"  match at random checkpoints saved along THIS task's own
        #           training trajectory -- states the model actually visits
        #   "noise" match at theta + delta with ||delta|| calibrated to the
        #           MEASURED per-task displacement -- the region the model is
        #           about to move through. Closest to what replay needs:
        #           L_syn(theta') ~ L_old(theta') over the travelled region,
        #           not just matching one gradient at one point.
        self.robust = robust
        self.match = match
        self.n_ckpts = n_ckpts
        self.noise_frac = noise_frac
        self.syn: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        self._ckpts: list[dict] = []
        self._task_disp: float = 0.0

    # ---------------- condensation ----------------
    def _condense(self, task: int, loader) -> None:
        """Learn `per_task` synthetic images summarising this task."""
        # Fixed quota from the start. Deriving it from len(self.syn) meant the
        # quota shrank as tasks arrived and older sets got truncated with
        # X[:k] -- but these images are optimised jointly, so keeping a prefix
        # is not a valid way to shrink the set. Total storage is still
        # buffer_size; it is just allocated up front.
        per_task = max(self.buffer_size // self.n_tasks, 1)

        batches = [b for _, b in zip(range(self.match_batches), loader)]
        ys = torch.arange(per_task, device=self.device) % 10
        if self.init_from_data:
            pool_x = torch.cat([b[0] for b in batches])
            pool_y = torch.cat([b[1] for b in batches])
            xs = []
            for c in ys.tolist():
                idx = (pool_y == c).nonzero().flatten()
                pick = idx[torch.randint(0, len(idx), (1,))].item() if len(idx) \
                    else torch.randint(0, len(pool_x), (1,)).item()
                xs.append(pool_x[pick])
            X = torch.stack(xs).to(self.device).clone()
        else:
            X = torch.randn(per_task, *batches[0][0].shape[1:], device=self.device)
        X = X.requires_grad_(True)
        opt = torch.optim.Adam([X], lr=self.syn_lr)

        import copy as _copy
        scratch = _copy.deepcopy(self.model)
        base_sd = {k: v.detach().clone()
                   for k, v in self.model.state_dict().items()}
        scratch.train()

        def _set_state():
            """Pick the model state to match at, per the robust mode."""
            if self.robust == "traj" and self._ckpts:
                j = torch.randint(0, len(self._ckpts), (1,)).item()
                scratch.load_state_dict(self._ckpts[j])
            elif self.robust == "noise":
                sd = {}
                # random direction, global norm = noise_frac * measured
                # per-task displacement
                vecs = {k: torch.randn_like(v) for k, v in base_sd.items()
                        if v.dtype.is_floating_point}
                gn = torch.sqrt(sum((v ** 2).sum() for v in vecs.values()))
                scale = self.noise_frac * self._task_disp / (gn + 1e-12)
                for k, v in base_sd.items():
                    sd[k] = v + scale * vecs[k] if k in vecs else v
                scratch.load_state_dict(sd)
            else:
                scratch.load_state_dict(base_sd)

        params = [p for p in scratch.parameters() if p.requires_grad]
        for _ in range(self.inner_steps):
            _set_state()
            xb, yb = batches[torch.randint(0, len(batches), (1,)).item()]
            if self.match == "dm":
                # Feature-prototype matching, across states. Gradient matching
                # at a TRAINED state chases a near-zero, noise-dominated vector
                # (the measured reason the dose-response is negative from step
                # one). Instead require each synthetic image to sit on its
                # class's real feature centroid, robustly across perturbed
                # states: first-order, cheap, and pushes X toward "looks like
                # data to this network" rather than "generates one gradient".
                with torch.no_grad():
                    fr = scratch.features(xb.to(self.device))
                fs = scratch.features(X)
                loss = 0.0
                nc = 0
                for c in ys.unique().tolist():
                    mr = (yb.to(self.device) == c)
                    if not mr.any():
                        continue
                    proto = fr[mr].mean(0)
                    loss = loss + ((fs[ys == c].mean(0) - proto) ** 2).sum()
                    nc += 1
                loss = loss / max(nc, 1)
            else:
                g_real = torch.autograd.grad(
                    F.cross_entropy(scratch(xb.to(self.device), self._h(task)),
                                    yb.to(self.device)), params)
                g_real = [g.detach() for g in g_real]
                g_syn = torch.autograd.grad(
                    F.cross_entropy(scratch(X, self._h(task)), ys),
                    params, create_graph=True)
                loss = _flat_cos_dist(g_syn, g_real)
            opt.zero_grad()
            loss.backward()
            opt.step()

        self.syn.append((X.detach().clone(), ys.clone(), task))

    # ---------------- training ----------------
    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        start = [p.detach().clone() for p in self.model.parameters()]
        self._ckpts = []
        n_batches = len(loader)
        every = max(n_batches * self.epochs // self.n_ckpts, 1)
        step = 0
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x, self._h(task)), y)
                # same replay budget as Replay: <=64 samples per step, weighted
                # by each task's share of that batch
                if self.syn:
                    per = max(64 // len(self.syn), 1)
                    for X, Y, t in self.syn:
                        k = min(per, len(X))
                        idx = torch.randint(0, len(X), (k,), device=X.device)
                        loss = loss + F.cross_entropy(
                            self.model(X[idx], self._h(t)), Y[idx]) * (
                                k / (per * len(self.syn)))
                loss.backward()
                opt.step()
                step += 1
                if self.robust == "traj" and step % every == 0 \
                        and len(self._ckpts) < self.n_ckpts:
                    self._ckpts.append({k: v.detach().clone() for k, v in
                                        self.model.state_dict().items()})
        import math as _math
        self._task_disp = _math.sqrt(sum(
            ((p.detach() - q) ** 2).sum().item()
            for p, q in zip(self.model.parameters(), start)))
        self._condense(task, loader)

    def stored_floats(self) -> int:
        return sum(X.numel() for X, _, _ in self.syn)
