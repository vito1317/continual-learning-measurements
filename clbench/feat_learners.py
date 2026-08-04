"""Feature-space continual learners over a frozen backbone.

All learners see the same interface: observe_task(t, X, y, seen_classes),
then evaluation is done by the harness on cumulative seen-class test data.
Because the backbone is frozen, features are stationary — the drift that
killed pixel condensation (CONSTRAINTS C9) does not exist here by
construction.

Byte accounting (the honest denominator, CONSTRAINTS C8):
  FeatER-n     n x (512 f16 + label)            ~ n x 1026 B
  GaussReplay  per class 2 x 512 f16            = 2,048 B -> 100 cls = 204,800 B
  raw-image ER would cost 3,072 B/sample (uint8 CIFAR) and, with a frozen
  backbone, deliver identical accuracy to FeatER at 3x the bytes — feature
  storage strictly dominates it in this regime, so it is not run.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pretrained import FEAT_DIM, FeatHead


class FeatLearner:
    def __init__(self, device, lr: float = 1e-3, epochs: int = 3,
                 batch: int = 128, head_hidden: int = 0, dim: int = FEAT_DIM):
        self.device = device
        self.dim = dim
        self.model = FeatHead(dim=dim, hidden=head_hidden).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.epochs = epochs
        self.batch = batch

    def _ce_seen(self, logits, y, seen):
        """CE restricted to the classes seen so far (class-incremental)."""
        mask = torch.full((logits.shape[1],), float("-inf"),
                          device=logits.device)
        mask[torch.as_tensor(seen, device=logits.device)] = 0.0
        return F.cross_entropy(logits + mask, y)

    def _replay_batch(self, k: int):
        return None  # (X, y) or None

    def _after_task(self, t, X, y, seen):
        pass

    def observe_task(self, t, X, y, seen):
        X, y = X.to(self.device), y.to(self.device)
        n = len(X)
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, self.batch):
                xb = X[perm[i:i + self.batch]]
                yb = y[perm[i:i + self.batch]]
                self.opt.zero_grad()
                loss = self._ce_seen(self.model(xb), yb, seen)
                rb = self._replay_batch(self.batch)
                if rb is not None:
                    xr, yr = rb
                    loss = loss + self._ce_seen(self.model(xr), yr, seen)
                loss.backward()
                self.opt.step()
        self._after_task(t, X, y, seen)

    @torch.no_grad()
    def evaluate(self, X, y, seen):
        self.model.eval()
        X, y = X.to(self.device), y.to(self.device)
        mask = torch.full((100,), float("-inf"), device=self.device)
        mask[torch.as_tensor(seen, device=self.device)] = 0.0
        correct = total = 0
        for i in range(0, len(X), 1024):
            o = self.model(X[i:i + 1024]) + mask
            correct += (o.argmax(1) == y[i:i + 1024]).sum().item()
            total += len(X[i:i + 1024])
        return correct / total

    def stored_bytes(self) -> int:
        return 0


class HeadFinetune(FeatLearner):
    """Lower bound: no memory of any kind."""


class FeatER(FeatLearner):
    """Reservoir buffer of raw features (f16) + labels."""

    def __init__(self, *args, buffer_size: int = 200, **kw):
        super().__init__(*args, **kw)
        self.buffer_size = buffer_size
        self.bx: list[torch.Tensor] = []
        self.by: list[int] = []
        self._seen_n = 0

    def _replay_batch(self, k):
        if not self.bx:
            return None
        idx = torch.randint(0, len(self.bx), (min(k, len(self.bx)),))
        X = torch.stack([self.bx[i] for i in idx]).float().to(self.device)
        y = torch.tensor([self.by[i] for i in idx], device=self.device)
        return X, y

    def _after_task(self, t, X, y, seen):
        for i in range(len(X)):
            if len(self.bx) < self.buffer_size:
                self.bx.append(X[i].cpu().half())
                self.by.append(int(y[i]))
            else:
                j = torch.randint(0, self._seen_n + 1, (1,)).item()
                if j < self.buffer_size:
                    self.bx[j] = X[i].cpu().half()
                    self.by[j] = int(y[i])
            self._seen_n += 1

    def stored_bytes(self):
        return len(self.bx) * (self.dim * 2 + 2)


class GaussReplay(FeatLearner):
    """O(d)-per-class memory: (mu, diag var) in f16, replay by sampling.

    The condensation question, finally well-posed: with a frozen feature
    space, can a per-class Gaussian summary — 2,048 bytes per class, fixed —
    replace a growing buffer of individual samples? Storage for ALL of
    CIFAR-100: 204,800 bytes, byte-matched by a 200-sample feature buffer.
    """

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.mu: dict[int, torch.Tensor] = {}
        self.var: dict[int, torch.Tensor] = {}

    def _replay_batch(self, k):
        if not self.mu:
            return None
        cls = list(self.mu)
        pick = torch.randint(0, len(cls), (k,))
        Xs, ys = [], []
        for c_idx in pick.tolist():
            c = cls[c_idx]
            mu = self.mu[c].float().to(self.device)
            sd = self.var[c].float().clamp_min(1e-8).sqrt().to(self.device)
            Xs.append(mu + sd * torch.randn_like(mu))
            ys.append(c)
        return torch.stack(Xs), torch.tensor(ys, device=self.device)

    def _after_task(self, t, X, y, seen):
        for c in y.unique().tolist():
            f = X[y == c]
            self.mu[c] = f.mean(0).cpu().half()
            self.var[c] = f.var(0).cpu().half()

    def stored_bytes(self):
        return len(self.mu) * (self.dim * 2 * 2)


class FeatOracle(FeatLearner):
    """Ceiling: replay from ALL previous features (50 MB-class storage)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.allX: list[torch.Tensor] = []
        self.ally: list[torch.Tensor] = []

    def _replay_batch(self, k):
        if not self.allX:
            return None
        X = torch.cat(self.allX)
        y = torch.cat(self.ally)
        idx = torch.randint(0, len(X), (k,))
        return X[idx].to(self.device), y[idx].to(self.device)

    def _after_task(self, t, X, y, seen):
        self.allX.append(X.cpu())
        self.ally.append(y.cpu())

    def stored_bytes(self):
        return sum(x.numel() * 4 for x in self.allX)


class GaussLowRank(GaussReplay):
    """Diagnostic: per-class Gaussian with rank-r covariance.

    Not an algorithm claim -- FeCAM/FeTrIL and Gaussian-sampling replay are
    published territory. This measures WHAT the 3.6-point gauss->oracle
    residual is made of: if sampling with rank-r covariance closes it as r
    grows, the residual is second-moment structure and its byte price is the
    curve; if even full covariance leaves most of it, the residual is
    higher-order / multimodal and no Gaussian summary will reach the oracle.

    Storage per class (f16): mu 512 + diag 512 + r x (u 512 + s 1)
    Sampling: x = mu + sum_i u_i sqrt(s_i) z_i + sqrt(diag_res) * z
    """

    def __init__(self, *args, rank: int = 4, **kw):
        super().__init__(*args, **kw)
        self.rank = rank
        self.U: dict[int, torch.Tensor] = {}
        self.S: dict[int, torch.Tensor] = {}

    def _after_task(self, t, X, y, seen):
        for c in y.unique().tolist():
            f = X[y == c].float()
            mu = f.mean(0)
            self.mu[c] = mu.cpu().half()
            if self.rank > 0:
                # top-r eigenpairs of the covariance via SVD of the centred
                # data matrix (n x d): identical math to eigh(cov) but costs
                # O(n^2 d) instead of O(d^3) -- at d = 2048 that is ~50x.
                fc = (f - mu).cpu().double()
                _, sv, Vh = torch.linalg.svd(fc, full_matrices=False)
                w = (sv ** 2 / max(len(fc) - 1, 1)).float()
                V = Vh.float()
                r = min(self.rank, len(w))
                self.U[c] = V[:r].contiguous().half()           # (r, d)
                self.S[c] = w[:r].clamp_min(0).half()
                lr_diag = (V[:r] ** 2 * w[:r, None]).sum(0)
                self.var[c] = (fc.float().var(0) - lr_diag).clamp_min(0).half()
            else:
                self.var[c] = f.var(0).cpu().half()
        self._rebuild_cache()

    def _rebuild_cache(self):
        """Stack all per-class parameters on-device for vectorised sampling.
        The per-sample Python loop was the bottleneck (10-min timeout on the
        1-seed smoke); one batched einsum replaces k independent matmuls."""
        cls = sorted(self.mu)
        self._cls = torch.tensor(cls, device=self.device)
        self._MU = torch.stack([self.mu[c].float() for c in cls]).to(self.device)
        self._SD = torch.stack([self.var[c].float().clamp_min(0).sqrt()
                                for c in cls]).to(self.device)
        if self.rank > 0 and self.U:
            self._UU = torch.stack([self.U[c].float() for c in cls]).to(self.device)
            self._SS = torch.stack([self.S[c].float().clamp_min(0).sqrt()
                                    for c in cls]).to(self.device)
        else:
            self._UU = None

    def _replay_batch(self, k):
        if not self.mu:
            return None
        idx = torch.randint(0, len(self._cls), (k,), device=self.device)
        mu = self._MU[idx]                                   # (k, d)
        x = mu + self._SD[idx] * torch.randn_like(mu)
        if self._UU is not None:
            z = torch.randn(k, self._SS.shape[1], device=self.device)
            x = x + torch.einsum("kr,krd->kd", z * self._SS[idx], self._UU[idx])
        return x, self._cls[idx]

    def stored_bytes(self):
        b = len(self.mu) * self.dim * 2 * 2                    # mu + diag
        b += sum(u.numel() * 2 + len(s) * 2
                 for u, s in zip(self.U.values(), self.S.values()))
        return b
