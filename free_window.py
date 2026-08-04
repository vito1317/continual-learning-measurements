"""Does C3's "free window" exist on the ACTUAL optimisation path?

CONSTRAINTS.md C3 reports that the old-task loss FALLS for the first ~25% of the
displacement toward the next task, and reads that as an opportunity: the early
part of a task is free, so stability mechanisms are wasted there.

That reading has a hole, and a survey agent caught it. C3 was measured along the
STRAIGHT LINE theta* + s*(theta_next - theta*). Adam does not travel in a
straight line. The published stability-gap result (De Lange, van de Ven,
Tuytelaars, ICLR 2023, arXiv:2205.13452) measures the REAL path and finds the
opposite: old-task accuracy collapses immediately after a task switch and only
partially recovers.

Both can be true -- they are different paths between the same endpoints -- and
which one is true decides whether "onset scheduling" is a real opportunity or a
straight-line artifact. So measure both, on the same runs:

  LINE   L_old at theta* + s*(theta_end - theta*)     s in [0,1]
  PATH   L_old at the actual Adam iterates, indexed by the same normalised
         displacement s = ||theta_t - theta*|| / ||theta_end - theta*||

Plotting both against the same x-axis is the fair comparison: it asks whether
the dip is a property of the endpoints or of the route.
"""
from __future__ import annotations

import json
import math
import statistics as st

import torch
import torch.nn.functional as F

from clbench.data import rotated_mnist
from clbench.harness import set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
GRID = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]


def get_params(m):
    return [p.detach().clone() for p in m.parameters()]


@torch.no_grad()
def set_params(m, ps):
    for p, q in zip(m.parameters(), ps):
        p.copy_(q)


@torch.no_grad()
def evaluate(m, batches, task=0):
    tot = n = c = 0.0
    was = m.training
    m.eval()
    for x, y in batches:
        x, y = x.to(DEV), y.to(DEV)
        o = m(x, task)
        tot += F.cross_entropy(o, y, reduction="sum").item()
        c += (o.argmax(1) == y).sum().item()
        n += len(y)
    m.train(was)
    return tot / n, c / n


def dist(a, b):
    return math.sqrt(sum(((x - y) ** 2).sum().item() for x, y in zip(a, b)))


rows = []
for seed in range(8):
    set_seed(seed)
    tasks = rotated_mnist(root="./data", seed=seed)
    probe = [b for _, b in zip(range(16), tasks[0]["train_loader"])]
    m = MLP(heads=1, head_dim=10, depth=4).to(DEV)

    # task 0
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    m.train()
    for x, y in tasks[0]["train_loader"]:
        opt.zero_grad()
        F.cross_entropy(m(x.to(DEV), 0), y.to(DEV)).backward()
        opt.step()

    th0 = get_params(m)
    L0, a0 = evaluate(m, probe)

    # ---- task 1, recording the REAL path
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    m.train()
    path = []
    for x, y in tasks[1]["train_loader"]:
        opt.zero_grad()
        F.cross_entropy(m(x.to(DEV), 0), y.to(DEV)).backward()
        opt.step()
        L, a = evaluate(m, probe)
        path.append({"d": dist(get_params(m), th0), "dL": L - L0, "dacc": a0 - a})
    th1 = get_params(m)
    total = dist(th1, th0)

    # PATH curve resampled onto the displacement grid
    path_curve = []
    for s in GRID:
        target = s * total
        best = min(path, key=lambda p: abs(p["d"] - target)) if s > 0 else {"dL": 0.0, "dacc": 0.0}
        path_curve.append(best["dL"])

    # LINE curve, same endpoints
    d = [b - a for a, b in zip(th0, th1)]
    line_curve = []
    for s in GRID:
        set_params(m, [a + s * di for a, di in zip(th0, d)])
        L, _ = evaluate(m, probe)
        line_curve.append(L - L0)
    set_params(m, th1)

    peak = max(p["dL"] for p in path)
    rows.append({"seed": seed, "line": line_curve, "path": path_curve,
                 "final_dL": path[-1]["dL"], "peak_dL": peak,
                 # total variation of ||theta_t - theta0||, divided by the final
                 # distance. 1.0 means the displacement grew monotonically. This is
                 # NOT arc length -- the path can curve freely while its distance
                 # from the start increases monotonically.
                 "dist_monotonicity": (
                     sum(abs(path[i]["d"] - path[i - 1]["d"]) for i in range(1, len(path)))
                     + path[0]["d"]) / max(total, 1e-9)})
    r = rows[-1]
    print(f"seed {seed}: line@0.25 {line_curve[2]:+.4f}  path@0.25 {path_curve[2]:+.4f}  "
          f"| final {r['final_dL']:+.4f}  peak-along-path {peak:+.4f}")

print(f"\n=== {len(rows)} seeds ===")
print(f"{'s':>7s} {'LINE (interp)':>15s} {'PATH (real Adam)':>18s}")
for i, s in enumerate(GRID):
    ln = st.mean(r["line"][i] / (r["line"][-1] + 1e-12) for r in rows)
    pt = st.mean(r["path"][i] / (r["path"][-1] + 1e-12) for r in rows)
    print(f"{s:7.3f} {ln:15.3f} {pt:18.3f}")

print("\nnormalised to the endpoint, so 1.000 at s=1 by construction.")
neg_line = sum(1 for r in rows if min(r["line"][1:5]) < 0)
neg_path = sum(1 for r in rows if min(r["path"][1:5]) < 0)
print(f"seeds whose FIRST HALF dips below zero:  LINE {neg_line}/{len(rows)}   "
      f"PATH {neg_path}/{len(rows)}")
print(f"mean peak ΔL along the real path : "
      f"{st.mean(r['peak_dL'] for r in rows):+.4f}")
print(f"mean final ΔL                    : "
      f"{st.mean(r['final_dL'] for r in rows):+.4f}")
print(f"displacement monotonicity        : "
      f"{st.mean(r['dist_monotonicity'] for r in rows):.2f}x "
      f"(1.0 = ||theta_t - theta_0|| never decreases; not arc length)")

json.dump(rows, open("results_free_window.json", "w"), indent=1)
print("\nwrote results_free_window.json")
