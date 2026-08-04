"""Standard continual-learning metrics.

R is the (T x T) accuracy matrix: R[i][j] = accuracy on task j after
finishing training on task i.

  ACC  (average accuracy)  = mean_j R[T-1][j]
  BWT  (backward transfer) = mean_{j<T-1} R[T-1][j] - R[j][j]
  FGT  (forgetting)        = mean_{j<T-1} max_{i<=T-1} R[i][j] - R[T-1][j]

(Lopez-Paz & Ranzato 2017; Chaudhry et al. 2018.)
"""
from __future__ import annotations

import numpy as np


def summarize(R: np.ndarray) -> dict:
    T = R.shape[0]
    acc = float(R[T - 1].mean())
    bwt = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)])) if T > 1 else 0.0
    fgt = float(np.mean([R[:, j].max() - R[T - 1, j] for j in range(T - 1)])) if T > 1 else 0.0
    return {"ACC": acc, "BWT": bwt, "FGT": fgt, "final_row": R[T - 1].tolist()}
