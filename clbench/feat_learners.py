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
                # Some candidate memory mechanisms use the current minibatch
                # as a read query. Existing learners ignore this detached
                # transient state, so their replay distribution is unchanged.
                self._replay_query = xb.detach()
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


class StudentTResidualLowRank(GaussLowRank):
    """Rank-r Gaussian replay with a covariance-preserving Student-t residual.

    Candidate-only intervention for Campaign F.  Campaign D found an
    oracle residual on R50/ViT that more covariance rank cannot close; Campaign
    E ruled out byte-matched diagonal mixtures; and the residual-shape probe
    located excess kurtosis in discarded directions.  This class changes only
    the residual draw of ``GaussLowRank``.  The stored mean, rank-r covariance,
    diagonal residual covariance, learner, and replay count remain identical.

    For a class-specific degrees of freedom nu, let q ~ ChiSquare(nu).  The
    draw z * sqrt((nu - 2) / q) has unit covariance, so multiplying it by the
    existing diagonal residual standard deviation preserves the covariance
    stored by the Gaussian baseline.  One float16 nu is stored per class.
    """

    def __init__(self, *args, nu_min: float = 5.0,
                 nu_max: float = 200.0, **kw):
        self.nu_min = nu_min
        self.nu_max = nu_max
        self.nu: dict[int, torch.Tensor] = {}
        self._NU = None
        super().__init__(*args, **kw)

    @staticmethod
    def _fit_nu(residual: torch.Tensor, nu_min: float,
                nu_max: float) -> torch.Tensor:
        """Moment-match one elliptical-tail parameter from a class residual."""
        sd = residual.std(0).clamp_min(1e-6)
        z = residual / sd
        excess = (z.pow(4).mean(0) - 3.0).mean().clamp_min(0)
        # A Student-t variable has excess kurtosis 6 / (nu - 4).  Near a
        # Gaussian residual, use the finite upper clamp instead of infinity.
        nu = 4.0 + 6.0 / excess.clamp_min(6.0 / (nu_max - 4.0))
        return nu.clamp(nu_min, nu_max)

    def _after_task(self, t, X, y, seen):
        super()._after_task(t, X, y, seen)
        for c in y.unique().tolist():
            f = X[y == c].float().cpu()
            centered = f - self.mu[c].float()
            if self.rank > 0:
                u = self.U[c].float()
                centered = centered - (centered @ u.T) @ u
            self.nu[c] = self._fit_nu(centered, self.nu_min,
                                      self.nu_max).half()
        self._rebuild_cache()

    def _rebuild_cache(self):
        super()._rebuild_cache()
        if len(self.nu) == len(self.mu):
            self._NU = torch.stack(
                [self.nu[c].float() for c in sorted(self.mu)]
            ).to(self.device)
        else:
            self._NU = None

    def _replay_batch(self, k):
        if not self.mu:
            return None
        idx = torch.randint(0, len(self._cls), (k,), device=self.device)
        mu = self._MU[idx]
        nu = self._NU[idx].clamp(self.nu_min, self.nu_max)
        # torch._standard_gamma(a) is Gamma(a, 1); 2*Gamma(nu/2, 1)
        # is ChiSquare(nu).  The scale below preserves residual covariance.
        q = 2.0 * torch._standard_gamma(nu / 2.0)
        tail_scale = ((nu - 2.0) / q.clamp_min(1e-8)).sqrt().unsqueeze(1)
        x = mu + self._SD[idx] * torch.randn_like(mu) * tail_scale
        if self._UU is not None:
            z = torch.randn(k, self._SS.shape[1], device=self.device)
            x = x + torch.einsum("kr,krd->kd", z * self._SS[idx],
                                 self._UU[idx])
        return x, self._cls[idx]

    def stored_bytes(self):
        return super().stored_bytes() + len(self.nu) * 2


class TailSpectralQuantileReplay(GaussLowRank):
    """Rank-16 replay with four direction-local empirical tail sketches.

    Candidate-only intervention for Campaign G.  The rank-16 Gaussian summary
    preserves the 12 leading eigen-directions.  It replaces its final four
    slots with the most heavy-tailed directions from the fixed discarded
    rank-16--63 band and samples those coordinates from eight-point
    piecewise-linear quantile sketches.  All remaining directions retain the
    baseline diagonal-Gaussian residual.

    The leading/tail allocation, search band, tail slots, and quantile count
    are fixed by the campaign; they are not exposed as tuning parameters.
    Quantile sketches are normalized so the continuous piecewise-linear
    inverse-CDF has mean zero and variance one.  Scaling them by the retained
    eigenvalue therefore preserves the stored second-moment accounting.
    """

    _LEAD_RANK = 12
    _TAIL_START = 16
    _TAIL_STOP = 64
    _TAIL_RANK = 4
    _N_QUANTILES = 8

    def __init__(self, *args, rank: int = 16, **kw):
        if rank != self._LEAD_RANK + self._TAIL_RANK:
            raise ValueError("TSQR is pre-registered only for rank=16")
        self.quantiles: dict[int, torch.Tensor] = {}
        self._Q = None
        super().__init__(*args, rank=rank, **kw)

    @staticmethod
    def _unit_piecewise_quantiles(q: torch.Tensor) -> torch.Tensor:
        """Normalize q so linear inverse-CDF interpolation has E=0 and Var=1.

        ``q`` has shape (tail_rank, n_quantiles) with equally spaced
        probability levels, including both endpoints.  The integral of a
        linear segment and of its square have closed forms, avoiding a
        Monte-Carlo normalization that could change the replay distribution.
        """
        lo, hi = q[:, :-1], q[:, 1:]
        mean = ((lo + hi) / 2.0).mean(1, keepdim=True)
        second = ((lo.square() + lo * hi + hi.square()) / 3.0).mean(
            1, keepdim=True)
        return (q - mean) / (second - mean.square()).clamp_min(1e-12).sqrt()

    def _after_task(self, t, X, y, seen):
        q_levels = torch.linspace(
            0.0, 1.0, self._N_QUANTILES, dtype=torch.float64)
        for c in y.unique().tolist():
            f = X[y == c].float()
            mu = f.mean(0)
            self.mu[c] = mu.cpu().half()
            # Match GaussLowRank's SVD path and unbiased covariance estimate.
            fc = (f - mu).cpu().double()
            _, sv, Vh = torch.linalg.svd(fc, full_matrices=False)
            w = (sv.square() / max(len(fc) - 1, 1)).float()
            V = Vh.float()
            if len(w) < self._TAIL_STOP:
                raise ValueError(
                    f"TSQR requires at least {self._TAIL_STOP} class samples")

            tail_V = V[self._TAIL_START:self._TAIL_STOP]
            tail_coord = fc.float() @ tail_V.T
            tail_sd = tail_coord.std(0).clamp_min(1e-8)
            excess = (tail_coord / tail_sd).pow(4).mean(0) - 3.0
            tail_offset = torch.topk(
                excess.clamp_min(0), self._TAIL_RANK).indices
            tail_idx = tail_offset + self._TAIL_START
            lead_idx = torch.arange(self._LEAD_RANK)
            selected = torch.cat((lead_idx, tail_idx))

            self.U[c] = V[selected].contiguous().half()
            self.S[c] = w[selected].clamp_min(0).half()
            lr_diag = (V[selected].square() * w[selected, None]).sum(0)
            self.var[c] = (fc.float().var(0) - lr_diag).clamp_min(0).half()

            raw_q = torch.quantile(
                fc @ V[tail_idx].double().T, q_levels, dim=0).T
            self.quantiles[c] = self._unit_piecewise_quantiles(raw_q).half()
        self._rebuild_cache()

    def _rebuild_cache(self):
        super()._rebuild_cache()
        if len(self.quantiles) == len(self.mu):
            self._Q = torch.stack(
                [self.quantiles[c].float() for c in sorted(self.mu)]
            ).to(self.device)
        else:
            self._Q = None

    def _replay_batch(self, k):
        if not self.mu:
            return None
        idx = torch.randint(0, len(self._cls), (k,), device=self.device)
        mu = self._MU[idx]
        x = mu + self._SD[idx] * torch.randn_like(mu)

        z = torch.randn(k, self._LEAD_RANK, device=self.device)
        x = x + torch.einsum(
            "kr,krd->kd", z * self._SS[idx, :self._LEAD_RANK],
            self._UU[idx, :self._LEAD_RANK])

        q = self._Q[idx]  # (k, tail_rank, n_quantiles)
        pos = torch.rand(k, self._TAIL_RANK, device=self.device)
        pos = pos * (self._N_QUANTILES - 1)
        lo = pos.floor().long()
        hi = (lo + 1).clamp_max(self._N_QUANTILES - 1)
        frac = pos - lo
        q_lo = torch.gather(q, 2, lo.unsqueeze(2)).squeeze(2)
        q_hi = torch.gather(q, 2, hi.unsqueeze(2)).squeeze(2)
        tail_z = torch.lerp(q_lo, q_hi, frac)
        x = x + torch.einsum(
            "kr,krd->kd", tail_z * self._SS[idx, self._LEAD_RANK:],
            self._UU[idx, self._LEAD_RANK:])
        return x, self._cls[idx]

    def stored_bytes(self):
        return super().stored_bytes() + sum(
            q.numel() * q.element_size() for q in self.quantiles.values())


class QueryEvokedComplementaryMemory(GaussLowRank):
    """Dual-trace feature memory with query-conditioned episodic recall.

    Candidate-only intervention for Campaign H.  A class retains a rank-12
    Gaussian semantic trace plus four real feature episodes selected to cover
    the semantic trace's residual subspace.  During training, half of replay
    remains uniformly sampled from the Gaussian trace.  The other half is
    recalled from the old class whose current logit is largest for each
    incoming feature, using the closest stored episode from that class.

    The fixed rank/anchor split matches the rank-16 Gaussian's leading-order
    f16 storage: ``mu + diag + 12 directions + 4 episodes``.  The query is a
    detached, training-only read key; no task identifier or episodic lookup is
    used at inference.
    """

    _SEMANTIC_RANK = 12
    _N_EPISODES = 4

    def __init__(self, *args, rank: int = _SEMANTIC_RANK, **kw):
        if rank != self._SEMANTIC_RANK:
            raise ValueError("QECM is pre-registered only for rank=12")
        self.episodes: dict[int, torch.Tensor] = {}
        self._EPISODES = None
        super().__init__(*args, rank=rank, **kw)

    @staticmethod
    def _residual_farthest_first(
            features: torch.Tensor, mu: torch.Tensor,
            directions: torch.Tensor, n_select: int) -> torch.Tensor:
        """Return representative row indices in the low-rank residual space."""
        residual = features - mu
        residual = residual - (residual @ directions.T) @ directions
        first = residual.square().sum(1).argmin()
        chosen = [first]
        min_dist = (residual - residual[first]).square().sum(1)
        for _ in range(1, n_select):
            nxt = min_dist.argmax()
            chosen.append(nxt)
            min_dist = torch.minimum(
                min_dist, (residual - residual[nxt]).square().sum(1))
        return torch.as_tensor(chosen, dtype=torch.long)

    def _after_task(self, t, X, y, seen):
        super()._after_task(t, X, y, seen)
        for c in y.unique().tolist():
            f = X[y == c].float().cpu()
            idx = self._residual_farthest_first(
                f, self.mu[c].float(), self.U[c].float(), self._N_EPISODES)
            self.episodes[c] = f[idx].half()
        self._rebuild_cache()

    def _rebuild_cache(self):
        super()._rebuild_cache()
        if len(self.episodes) == len(self.mu):
            self._EPISODES = torch.stack(
                [self.episodes[c].float() for c in sorted(self.mu)]
            ).to(self.device)
        else:
            self._EPISODES = None

    def _gaussian_replay(self, k):
        idx = torch.randint(0, len(self._cls), (k,), device=self.device)
        x = self._MU[idx] + self._SD[idx] * torch.randn(
            k, self.dim, device=self.device)
        if self._UU is not None:
            z = torch.randn(k, self._SS.shape[1], device=self.device)
            x = x + torch.einsum("kr,krd->kd", z * self._SS[idx],
                                 self._UU[idx])
        return x, self._cls[idx]

    @torch.no_grad()
    def _replay_batch(self, k):
        if not self.mu:
            return None
        n_episode = k // 2
        n_gaussian = k - n_episode
        query = getattr(self, "_replay_query", None)
        if query is None or len(query) == 0:
            return self._gaussian_replay(k)

        # Each incoming feature evokes its most active old class.  That class
        # supplies the episode most similar to the query; no target labels
        # from the incoming task enter the lookup.
        query = query[:n_episode]
        if len(query) < n_episode:
            repeats = (n_episode + len(query) - 1) // len(query)
            query = query.repeat(repeats, 1)[:n_episode]
        old_logits = self.model(query).index_select(1, self._cls)
        old_idx = old_logits.argmax(1)
        episodes = self._EPISODES[old_idx]                 # (k/2, 4, d)
        similarity = F.cosine_similarity(
            episodes, query.unsqueeze(1), dim=2, eps=1e-8)
        episode_idx = similarity.argmax(1)
        x_episode = episodes[
            torch.arange(n_episode, device=self.device), episode_idx]
        y_episode = self._cls[old_idx]

        x_gaussian, y_gaussian = self._gaussian_replay(n_gaussian)
        x = torch.cat((x_episode, x_gaussian))
        y = torch.cat((y_episode, y_gaussian))
        perm = torch.randperm(k, device=self.device)
        return x[perm], y[perm]

    def stored_bytes(self):
        return super().stored_bytes() + sum(
            a.numel() * a.element_size() for a in self.episodes.values())


class GaussMixture(GaussReplay):
    """Per-class diagonal GMM, byte-matched against the rank-r Gaussian.

    Measurement, not a mechanism claim: per-class GMMs on frozen backbones are
    published (Continual GMM Distribution Modeling; Class-Incremental Mixture
    of Gaussians, arXiv:2307.04094; multi-prototype latent replay). The open
    question is from our own data -- campaign D found a ~0.5-pt residual on
    R50/ViT that MORE RANK CANNOT CLOSE, i.e. a Gaussian-family limit. Is that
    residual multimodality?

    Byte matching (f16, per class): rank-16 costs mu + diag + 16*(d+1) ~ 18d;
    K=8 diagonal components cost K*(2d+1) ~ 16d. Comparable within ~11%, and
    reported exactly.

    Fitted by k-means++ init then a few EM steps on the class's features --
    cheap, and the frozen space makes it a one-shot fit that never expires.
    """

    def __init__(self, *args, k_comp: int = 8, em_iters: int = 10, **kw):
        super().__init__(*args, **kw)
        self.k_comp = k_comp
        self.em_iters = em_iters
        self.MU: dict[int, torch.Tensor] = {}
        self.VAR: dict[int, torch.Tensor] = {}
        self.PI: dict[int, torch.Tensor] = {}

    def _fit_gmm(self, f: torch.Tensor):
        n, d = f.shape
        K = min(self.k_comp, max(n // 8, 1))
        # k-means++ seeding
        idx = [torch.randint(0, n, (1,)).item()]
        for _ in range(K - 1):
            dist = torch.cdist(f, f[idx]).min(1).values ** 2
            idx.append(int(torch.multinomial(dist.clamp_min(1e-12), 1)))
        mu = f[idx].clone()
        var = f.var(0, keepdim=True).expand(K, d).clone().clamp_min(1e-6)
        pi = torch.full((K,), 1.0 / K)
        for _ in range(self.em_iters):
            # E: log N(x | mu_k, diag var_k)
            lp = -0.5 * (((f[:, None] - mu[None]) ** 2 / var[None]).sum(-1)
                         + var.log().sum(-1)[None]) + pi.log()[None]
            r = torch.softmax(lp, dim=1)                       # (n, K)
            nk = r.sum(0).clamp_min(1e-6)
            pi = nk / n
            mu = (r.T @ f) / nk[:, None]
            var = ((r.T @ (f ** 2)) / nk[:, None] - mu ** 2).clamp_min(1e-6)
        return mu, var, pi

    def _after_task(self, t, X, y, seen):
        for c in y.unique().tolist():
            mu, var, pi = self._fit_gmm(X[y == c].float().cpu())
            self.MU[c] = mu.half(); self.VAR[c] = var.half(); self.PI[c] = pi.half()
            self.mu[c] = mu.mean(0).half()   # keep base-class bookkeeping valid
        self._cls = torch.tensor(sorted(self.MU), device=self.device)

    def _replay_batch(self, k):
        if not self.MU:
            return None
        cls = sorted(self.MU)
        pick = torch.randint(0, len(cls), (k,))
        Xs, ys = [], []
        for ci in pick.tolist():
            c = cls[ci]
            pi = self.PI[c].float()
            j = int(torch.multinomial(pi / pi.sum(), 1))
            m = self.MU[c][j].float().to(self.device)
            s = self.VAR[c][j].float().clamp_min(0).sqrt().to(self.device)
            Xs.append(m + s * torch.randn_like(m))
            ys.append(c)
        return torch.stack(Xs), torch.tensor(ys, device=self.device)

    def stored_bytes(self):
        return sum(self.MU[c].numel() * 2 + self.VAR[c].numel() * 2
                   + self.PI[c].numel() * 2 for c in self.MU)
