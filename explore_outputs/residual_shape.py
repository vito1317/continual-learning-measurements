"""What SHAPE is the residual that rank-16 Gaussians cannot capture?

Campaign D found a ~0.5-pt gap on R50/ViT that more covariance rank does not
close; campaign E ruled out multimodality (byte-matched GMMs lose by 1.5-3.5
pts). Remaining candidates: heavy tails / skew (non-Gaussian but unimodal),
and inter-class structure. This measures the shape before anything is built --
the ordering this project repeatedly established as the productive one.

Read-only on cached features. Three probes:

  A. MARGINAL non-Gaussianity, in the coordinates the memory actually keeps.
     Skew and excess kurtosis are computed in the class's own top-16
     eigenbasis (what rank-16 stores) and in the discarded complement, per
     class, per backbone. Measuring them in the raw axes would answer a
     different question -- the memory does not store raw axes.

  B. Whether a rank-16 Gaussian is DISTINGUISHABLE from the real class data,
     measured SEPARATELY in the kept and discarded subspaces. A logistic probe
     separates real features from samples of the fitted rank-16 Gaussian.

     Run in the raw d-dimensional space this probe is ill-posed: only ~500
     real samples per class against d = 512-2048, so it overfits a direction
     that does not generalise and returns AUC systematically BELOW 0.5. (The
     real-vs-real null control passes at 0.476 because it has no such
     asymmetry, so it does not catch the problem.) Projecting into a 16-d
     subspace first makes it well-posed: ~350 training points in 16 dims.

  C. WHERE the discrepancy sits, by comparing the kept-16 subspace against the
     discarded directions.
"""
from __future__ import annotations

import json
import statistics as st

import torch


def moments_in_basis(fc: torch.Tensor, V: torch.Tensor):
    """Skew and excess kurtosis of the projections onto the rows of V."""
    z = fc @ V.T                                   # (n, r)
    z = (z - z.mean(0)) / z.std(0).clamp_min(1e-8)
    skew = (z ** 3).mean(0).abs().mean().item()
    kurt = ((z ** 4).mean(0) - 3.0).mean().item()
    return skew, kurt


def probe_auc(real: torch.Tensor, fake: torch.Tensor, iters: int = 300):
    """AUC of a logistic probe separating real from Gaussian-sampled features."""
    n = min(len(real), len(fake))
    X = torch.cat([real[:n], fake[:n]]).float()
    y = torch.cat([torch.ones(n), torch.zeros(n)])
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-6)
    X = (X - mu) / sd
    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    cut = int(0.7 * len(X))
    Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=1e-3)
    for _ in range(iters):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            Xtr @ w + b, ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = (Xte @ w + b).numpy()
    yt = yte.numpy()
    pos, neg = s[yt == 1], s[yt == 0]
    # rank-based AUC
    import numpy as np
    allv = np.concatenate([pos, neg])
    order = allv.argsort().argsort() + 1
    rpos = order[:len(pos)].sum()
    return float((rpos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


out = {}
for bb in ["r18", "r50", "vitb16"]:
    X, y = torch.load(f"data/cifar100_{bb}.pt", map_location="cpu")["train"]
    kept_s, kept_k, disc_s, disc_k, aucs, aucs_disc = [], [], [], [], [], []
    for c in range(100):
        f = X[y == c].float()
        mu = f.mean(0)
        fc = f - mu
        _, sv, Vh = torch.linalg.svd(fc.double(), full_matrices=False)
        w = (sv ** 2 / (len(f) - 1)).float()
        V = Vh.float()
        r = 16
        s1, k1 = moments_in_basis(fc, V[:r])            # kept subspace
        s2, k2 = moments_in_basis(fc, V[r:r + 64])      # discarded, matched size
        kept_s.append(s1); kept_k.append(k1)
        disc_s.append(s2); disc_k.append(k2)

        # sample the rank-16 Gaussian the memory would store
        lr_diag = (V[:r] ** 2 * w[:r, None]).sum(0)
        res = (fc.var(0) - lr_diag).clamp_min(0)
        z = torch.randn(len(f), r) * w[:r].clamp_min(0).sqrt()
        fake = mu + z @ V[:r] + torch.randn(len(f), f.shape[1]) * res.sqrt()
        # probe inside 16-d subspaces, where the sample count supports it
        aucs.append(probe_auc(fc @ V[:r].T, (fake - mu) @ V[:r].T))
        aucs_disc.append(probe_auc(fc @ V[r:r + 16].T,
                                   (fake - mu) @ V[r:r + 16].T))

    out[bb] = {
        "skew_kept": st.mean(kept_s), "kurt_kept": st.mean(kept_k),
        "skew_discarded": st.mean(disc_s), "kurt_discarded": st.mean(disc_k),
        "auc_kept_mean": st.mean(aucs), "auc_kept_max": max(aucs),
        "auc_disc_mean": st.mean(aucs_disc), "auc_disc_max": max(aucs_disc),
    }
    o = out[bb]
    print(f"{bb:8s} kept-16: |skew| {o['skew_kept']:.3f}  exkurt {o['kurt_kept']:+.3f}"
          f"   discarded: |skew| {o['skew_discarded']:.3f}  exkurt {o['kurt_discarded']:+.3f}")
    print(f"{'':8s} real-vs-Gaussian AUC  kept-16 {o['auc_kept_mean']:.3f}"
          f" (max {o['auc_kept_max']:.3f})   discarded-16 "
          f"{o['auc_disc_mean']:.3f} (max {o['auc_disc_max']:.3f})", flush=True)

json.dump(out, open("explore_outputs/results_residual_shape.json", "w"), indent=1)
print("\nAUC ~0.5 => indistinguishable in that subspace; >0.5 => a linear\nprobe sees non-Gaussianity the memory does not reproduce.")
print("wrote explore_outputs/results_residual_shape.json")
