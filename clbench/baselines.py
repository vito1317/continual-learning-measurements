"""Baseline continual learners: naive finetune, EWC, Experience Replay.

Every learner implements:
    observe_task(task_id, train_loader)   # train on one task in sequence
    predict(x, task_id) -> logits
so the harness can treat all methods identically.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseLearner:
    def __init__(self, model: nn.Module, device: torch.device,
                 lr: float = 1e-3, epochs: int = 2, shared_head: bool = False):
        self.model = model.to(device)
        self.device = device
        self.lr = lr
        self.epochs = epochs
        self.shared_head = shared_head

    def _h(self, task: int) -> int:
        """Head index for a task id. Domain-incremental protocols route
        every task through head 0."""
        return 0 if self.shared_head else task

    def _make_opt(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, task: int) -> torch.Tensor:
        self.model.eval()
        return self.model(x.to(self.device), self._h(task))

    def observe_task(self, task: int, loader) -> None:
        raise NotImplementedError


class Finetune(BaseLearner):
    """Lower bound: plain SGD/Adam on each task, no protection."""

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                F.cross_entropy(self.model(x, self._h(task)), y).backward()
                opt.step()


class EWC(BaseLearner):
    """Elastic Weight Consolidation (Kirkpatrick et al. 2017), online variant.

    Penalty: (lam/2) * sum_i F_i (theta_i - theta*_i)^2 with diagonal
    Fisher accumulated across tasks (online EWC, Schwarz et al. 2018).
    """

    def __init__(self, *args, lam: float = 500.0, gamma: float = 1.0, **kw):
        super().__init__(*args, **kw)
        self.lam = lam
        self.gamma = gamma  # decay of old Fisher (1.0 = pure accumulation)
        self.fisher: dict[str, torch.Tensor] = {}
        self.star: dict[str, torch.Tensor] = {}

    def _penalty(self) -> torch.Tensor:
        if not self.fisher:
            return torch.zeros((), device=self.device)
        loss = torch.zeros((), device=self.device)
        for n, p in self.model.named_parameters():
            if n in self.fisher:
                loss = loss + (self.fisher[n] * (p - self.star[n]) ** 2).sum()
        return 0.5 * self.lam * loss

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x, self._h(task)), y) + self._penalty()
                loss.backward()
                opt.step()
        self._update_fisher(task, loader)

    def _update_fisher(self, task: int, loader) -> None:
        new_f = {n: torch.zeros_like(p) for n, p in
                 self.model.named_parameters() if p.requires_grad}
        self.model.eval()
        n_batches = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            self.model.zero_grad()
            # empirical Fisher via true-label NLL gradients
            F.cross_entropy(self.model(x, self._h(task)), y).backward()
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    new_f[n] += p.grad.detach() ** 2
            n_batches += 1
        for n in new_f:
            new_f[n] /= max(n_batches, 1)
            if n in self.fisher:
                self.fisher[n] = self.gamma * self.fisher[n] + new_f[n]
            else:
                self.fisher[n] = new_f[n]
        self.star = {n: p.detach().clone()
                     for n, p in self.model.named_parameters()}
        self.model.zero_grad()


class Replay(BaseLearner):
    """Experience Replay with reservoir buffer (Chaudhry et al. 2019, ER).

    Stores (x, y, task) triples; each step interleaves one replay batch.
    """

    def __init__(self, *args, buffer_size: int = 500, **kw):
        super().__init__(*args, **kw)
        self.buffer_size = buffer_size
        self.buf_x: list[torch.Tensor] = []
        self.buf_y: list[int] = []
        self.buf_t: list[int] = []
        self._seen = 0

    def _reservoir_add(self, x: torch.Tensor, y: int, t: int) -> None:
        if len(self.buf_x) < self.buffer_size:
            self.buf_x.append(x)
            self.buf_y.append(y)
            self.buf_t.append(t)
        else:
            j = torch.randint(0, self._seen + 1, (1,)).item()
            if j < self.buffer_size:
                self.buf_x[j], self.buf_y[j], self.buf_t[j] = x, y, t
        self._seen += 1

    def _replay_batch(self, k: int = 64):
        if not self.buf_x:
            return None
        idx = torch.randint(0, len(self.buf_x), (min(k, len(self.buf_x)),))
        xs = torch.stack([self.buf_x[i] for i in idx]).to(self.device)
        ys = torch.tensor([self.buf_y[i] for i in idx], device=self.device)
        ts = [self.buf_t[i] for i in idx]
        return xs, ys, ts

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for epoch in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x, self._h(task)), y)
                rb = self._replay_batch()
                if rb is not None:
                    xs, ys, ts = rb
                    # group replay samples by task head
                    for t in set(ts):
                        m = torch.tensor([ti == t for ti in ts],
                                         device=self.device)
                        loss = loss + F.cross_entropy(
                            self.model(xs[m], self._h(t)), ys[m]) * m.float().mean()
                loss.backward()
                opt.step()
                if epoch == 0:  # only add each sample once
                    for i in range(len(x)):
                        self._reservoir_add(x[i].cpu(), int(y[i]), task)


class L2Anchor(BaseLearner):
    """Fisher-blind control for EWC: penalise ALL movement from theta* equally.

    EWC's damage model correlates ~0 with real forgetting (see damage_model.py),
    so the question is whether the Fisher weighting is doing any work at all, or
    whether EWC is simply a movement restraint that would work just as well with
    a uniform weight.
    """

    def __init__(self, *args, lam: float = 1.0, **kw):
        super().__init__(*args, **kw)
        self.lam = lam
        self.star: dict[str, torch.Tensor] = {}
        self.scale = 1.0   # raw lambda; the two methods are compared by
                           # sweeping lambda and reading off the frontier,
                           # not by trying to equalise penalty mass a priori

    def _penalty(self) -> torch.Tensor:
        if not self.star:
            return torch.zeros((), device=self.device)
        loss = torch.zeros((), device=self.device)
        for n, p in self.model.named_parameters():
            loss = loss + ((p - self.star[n]) ** 2).sum()
        return 0.5 * self.lam * self.scale * loss

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                (F.cross_entropy(self.model(x, self._h(task)), y)
                 + self._penalty()).backward()
                opt.step()
        self.star = {n: p.detach().clone()
                     for n, p in self.model.named_parameters()}


class EWCTransform(EWC):
    """EWC with a monotone transform applied to the Fisher weights.

    damage_model.py measured that EWC's quadratic form correlates -0.013 with
    real forgetting, while §7.3 showed Fisher-weighted stiffness beats uniform
    stiffness by 5.3 points. Those two facts together say the Fisher works as a
    RANKING of which coordinates to stiffen, not as a magnitude. If so, the
    magnitude is free to be replaced.

        mode="pow"   w = F^p       p=0 is uniform (L2), p=1 is standard EWC
        mode="rank"  w = rank(F)   ordering kept, magnitude fully discarded

    Every variant is rescaled to the same mean as F, so a shared lambda grid is
    roughly comparable -- lambda is still swept per variant, because the whole
    reason this experiment exists is that an untuned lambda produced a badly
    misleading baseline earlier.
    """

    def __init__(self, *args, mode: str = "pow", p: float = 1.0, **kw):
        super().__init__(*args, **kw)
        self.mode = mode
        self.p = p
        self.tw: dict[str, torch.Tensor] = {}

    def _rebuild_weights(self) -> None:
        names = list(self.fisher)
        flat = torch.cat([self.fisher[n].reshape(-1) for n in names])
        if self.mode == "rank":
            order = torch.argsort(torch.argsort(flat))
            w = order.float() / max(len(flat) - 1, 1)
        else:
            w = flat.clamp_min(0) ** self.p
        # match the mean of F so lambda means roughly the same thing everywhere
        w = w * (flat.mean() / w.mean().clamp_min(1e-30))
        out, i = {}, 0
        for n in names:
            k = self.fisher[n].numel()
            out[n] = w[i:i + k].view_as(self.fisher[n])
            i += k
        self.tw = out

    def _penalty(self) -> torch.Tensor:
        if not self.tw:
            return torch.zeros((), device=self.device)
        loss = torch.zeros((), device=self.device)
        for n, p in self.model.named_parameters():
            if n in self.tw:
                loss = loss + (self.tw[n] * (p - self.star[n]) ** 2).sum()
        return 0.5 * self.lam * loss

    def _update_fisher(self, task: int, loader) -> None:
        super()._update_fisher(task, loader)
        self._rebuild_weights()


class Beta2CL(BaseLearner):
    """Continual learning by preconditioner memory alone. No penalty, no data.

    Adam's second moment is v = EMA of g^2 -- that is the empirical diagonal
    Fisher, maintained for free by every Adam run. Carrying it across a task
    boundary therefore already shrinks steps on coordinates the previous task
    cared about. Measured (boundary_transient.py): RESETTING the optimiser state
    at the boundary makes forgetting strictly WORSE in 6/6 seeds (peak damage
    +0.338 vs +0.236), so the stale preconditioner is protective.

    So make its memory the knob. beta2 sets how far back v remembers:
    horizon ~ 1/(1-beta2) steps against a task length of 469 here. Raise it and
    v spans more previous tasks; lower it and it forgets them.

    This differs from EWC mechanically, not just cosmetically. EWC is a spring
    to a fixed anchor theta*, and REPORT.md 7.1 measured that the anchor is in
    the wrong place (grad of the old loss at theta* is nonzero in 40/40 cases).
    A preconditioner brake has no anchor to be wrong about -- it scales steps,
    it does not pull toward a point.

    reset_at_boundary=True reproduces the measured-worse control.
    """

    def __init__(self, *args, beta2: float = 0.999, beta1: float = 0.9,
                 reset_at_boundary: bool = False, **kw):
        super().__init__(*args, **kw)
        self.beta2 = beta2
        self.beta1 = beta1
        self.reset_at_boundary = reset_at_boundary
        self._opt = None

    def _make_opt(self):
        if self._opt is None or self.reset_at_boundary:
            self._opt = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                         betas=(self.beta1, self.beta2))
        return self._opt

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                F.cross_entropy(self.model(x, self._h(task)), y).backward()
                opt.step()


class ReplayOracle(Replay):
    """Ceiling arm: unlimited buffer, identical replay budget.

    Draws each replay batch from the FULL data of every previous task instead of
    from a size-limited reservoir. Everything else -- replay batch size, loss
    weighting, schedule -- matches Replay exactly.

    This bounds the entire buffer-selection direction. If a size-B reservoir
    already performs like this arm, then no selection rule (herding, MIR, GSS,
    condensation) can buy anything at that replay budget, because an unlimited
    perfectly-diverse buffer buys nothing either. The gap between ER-B and this
    arm IS the headroom available to selection, measured rather than assumed.
    """

    def __init__(self, *args, **kw):
        kw.pop("buffer_size", None)
        super().__init__(*args, buffer_size=10 ** 9, **kw)
        self._seen_tasks: list = []

    def _replay_batch(self, k: int = 64):
        if not self._seen_tasks:
            return None
        xs, ys, ts = [], [], []
        per = max(k // len(self._seen_tasks), 1)
        for t, loader in self._seen_tasks:
            ds = loader.dataset
            idx = torch.randint(0, len(ds), (per,))
            for i in idx.tolist():
                x, y = ds[i]
                xs.append(x)
                ys.append(int(y))
                ts.append(t)
        return (torch.stack(xs).to(self.device),
                torch.tensor(ys, device=self.device), ts)

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for _ in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x, self._h(task)), y)
                rb = self._replay_batch()
                if rb is not None:
                    xs, ys, ts = rb
                    for t in set(ts):
                        m = torch.tensor([ti == t for ti in ts],
                                         device=self.device)
                        loss = loss + F.cross_entropy(
                            self.model(xs[m], self._h(t)), ys[m]) * m.float().mean()
                loss.backward()
                opt.step()
        self._seen_tasks.append((task, loader))


class ReplayBalanced(Replay):
    """Same buffer size as Replay, but balanced per task on both ends.

    Separates the two things the ReplayOracle arm confounds. The oracle has
    unlimited samples AND draws equally from every seen task, so its +0.2146
    edge over ER-50 mixes two effects:
      diversity -- more distinct samples, which genuinely needs storage
      balance   -- equal weight per task, which is free
    This arm keeps ER's storage budget and takes only the balance. Whatever it
    recovers of the oracle gap is the free part; the remainder is the real
    target for any memory mechanism.
    """

    def _reservoir_add(self, x, y: int, t: int) -> None:
        # equal share per task, evicting from whichever task is over quota
        self.buf_x.append(x)
        self.buf_y.append(y)
        self.buf_t.append(t)
        self._seen += 1
        while len(self.buf_x) > self.buffer_size:
            counts: dict[int, int] = {}
            for ti in self.buf_t:
                counts[ti] = counts.get(ti, 0) + 1
            worst = max(counts, key=lambda k: counts[k])
            # evict a RANDOM member of the over-quota task. Evicting the first
            # one is deterministic and strips each task's early samples, which
            # would confound "balance" with "reduced within-task diversity".
            pool = [i for i, ti in enumerate(self.buf_t) if ti == worst]
            j = pool[torch.randint(0, len(pool), (1,)).item()]
            self.buf_x.pop(j)
            self.buf_y.pop(j)
            self.buf_t.pop(j)

    def _replay_batch(self, k: int = 64):
        if not self.buf_x:
            return None
        tasks = sorted(set(self.buf_t))
        per = max(k // len(tasks), 1)
        xs, ys, ts = [], [], []
        for t in tasks:
            pool = [i for i, ti in enumerate(self.buf_t) if ti == t]
            idx = torch.randint(0, len(pool), (per,))
            for i in idx.tolist():
                j = pool[i]
                xs.append(self.buf_x[j])
                ys.append(self.buf_y[j])
                ts.append(t)
        return (torch.stack(xs).to(self.device),
                torch.tensor(ys, device=self.device), ts)


class DERReplay(Replay):
    """DER++-style replay: each slot stores (x, y, logits-at-storage-time).

    Falsification arm for the C8 diversity claim. The balanced-buffer ablation
    said the oracle gap is entirely distribution COVERAGE. Storing logits adds
    per-slot INFORMATION without adding coverage, so:
      - if DER-n ~= ER-n, the coverage story stands;
      - if DER-n beats ER-n clearly, per-slot information matters too and the
        C8 conclusion is too strong.
    Reference: Buzzega et al., NeurIPS 2020 (Dark Experience Replay).
    """

    def __init__(self, *args, alpha: float = 0.5, beta: float = 0.5, **kw):
        super().__init__(*args, **kw)
        self.alpha = alpha    # weight on logit distillation
        self.beta = beta      # weight on the CE replay term
        self.buf_z: list[torch.Tensor] = []

    def _reservoir_add(self, x, y: int, t: int, z=None) -> None:
        if len(self.buf_x) < self.buffer_size:
            self.buf_x.append(x); self.buf_y.append(y)
            self.buf_t.append(t); self.buf_z.append(z)
        else:
            j = torch.randint(0, self._seen + 1, (1,)).item()
            if j < self.buffer_size:
                self.buf_x[j], self.buf_y[j] = x, y
                self.buf_t[j], self.buf_z[j] = t, z
        self._seen += 1

    def observe_task(self, task: int, loader) -> None:
        opt = self._make_opt()
        self.model.train()
        for epoch in range(self.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                out = self.model(x, self._h(task))
                loss = F.cross_entropy(out, y)
                if self.buf_x:
                    k = min(64, len(self.buf_x))
                    idx = torch.randint(0, len(self.buf_x), (k,))
                    xs = torch.stack([self.buf_x[i] for i in idx]).to(self.device)
                    ys = torch.tensor([self.buf_y[i] for i in idx],
                                      device=self.device)
                    zs = torch.stack([self.buf_z[i] for i in idx]).to(self.device)
                    ts = [self.buf_t[i] for i in idx]
                    for t in set(ts):
                        m = torch.tensor([ti == t for ti in ts],
                                         device=self.device)
                        o = self.model(xs[m], self._h(t))
                        w = m.float().mean()
                        loss = loss + self.beta * F.cross_entropy(o, ys[m]) * w
                        loss = loss + self.alpha * F.mse_loss(o, zs[m]) * w
                loss.backward()
                opt.step()
                if epoch == 0:
                    with torch.no_grad():
                        z = self.model(x, self._h(task)).detach().cpu()
                    for i in range(len(x)):
                        self._reservoir_add(x[i].cpu(), int(y[i]), task, z[i])
