"""Is the forgetting spike at a task boundary an Adam transient?

free_window.py measured the real path: old-task loss overshoots to +0.397 early
in the new task, then partially recovers to +0.287. That 28% spontaneous
recovery -- with no intervention, while training only on the new task -- needs
an explanation, and the two candidates have opposite implications.

  (a) PRECONDITIONER TRANSIENT. At the boundary Adam's second moment v is still
      calibrated to the OLD task's gradient scale. The new task's gradients
      arrive with a different scale, so the effective step lr*m/sqrt(v) is
      briefly mis-sized. beta2=0.999 has a horizon of ~1/(1-beta2) = 1000 steps,
      while one task here is only 469 steps -- so v never finishes recalibrating
      within a task, and the whole benchmark lives inside the transient.
      => the spike is partly an optimiser artifact, and is avoidable.

  (b) GENUINE RELEARNING. The network really is destroying old-task structure
      and then re-finding shared structure as it converges.
      => the spike is real forgetting, and the recovery is not exploitable.

Discriminator: if (a), the spike should track a measurable MISMATCH between
sqrt(v) and the current gradient RMS, both should decay on the beta2 timescale,
and the effective step size should be inflated exactly while the loss is
overshooting. If (b), the loss spike should be unrelated to any v mismatch.

Nothing here is a damage forecast (C1) -- these are optimiser statistics.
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


@torch.no_grad()
def opt_stats(model, opt):
    """sqrt(v) vs the current gradient RMS, and the realised step size."""
    sv2 = g2 = step2 = k = 0.0
    for p in model.parameters():
        st_ = opt.state.get(p)
        if not st_ or "exp_avg_sq" not in st_ or p.grad is None:
            continue
        t = st_["step"]
        t = t.item() if torch.is_tensor(t) else t
        b1, b2 = opt.param_groups[0]["betas"]
        mhat = st_["exp_avg"] / (1 - b1 ** t)
        vhat = st_["exp_avg_sq"] / (1 - b2 ** t)
        sv2 += vhat.sum().item()
        g2 += (p.grad ** 2).sum().item()
        step2 += ((mhat / (vhat.sqrt() + 1e-8)) ** 2).sum().item()
        k += p.numel()
    if k == 0:      # fresh optimiser, no state yet (first step after a reset)
        return (float("nan"), float("nan"), float("nan"))
    return (math.sqrt(sv2 / k), math.sqrt(g2 / k), math.sqrt(step2 / k))


def run(seed, reset_v: bool):
    set_seed(seed)
    tasks = rotated_mnist(root="./data", seed=seed)
    probe = [b for _, b in zip(range(16), tasks[0]["train_loader"])]
    m = MLP(heads=1, head_dim=10, depth=4).to(DEV)

    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    m.train()
    for x, y in tasks[0]["train_loader"]:
        opt.zero_grad()
        F.cross_entropy(m(x.to(DEV), 0), y.to(DEV)).backward()
        opt.step()
    L0, a0 = evaluate(m, probe)

    if reset_v:
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)   # fresh moments

    trace = []
    for i, (x, y) in enumerate(tasks[1]["train_loader"]):
        opt.zero_grad()
        F.cross_entropy(m(x.to(DEV), 0), y.to(DEV)).backward()
        sv, gr, sz = opt_stats(m, opt)
        opt.step()
        if i % 8 == 0 or i < 16:
            L, a = evaluate(m, probe)
            trace.append({"i": i, "dL": L - L0, "dacc": a0 - a,
                          "sqrt_v": sv, "grad_rms": gr, "step_rms": sz,
                          "mismatch": gr / (sv + 1e-12)})
    return trace


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb + 1e-30)


keep = [run(s, False) for s in range(6)]
print("=== KEEP Adam state across the boundary (the default everywhere) ===")
print(f"{'step':>6s} {'dL_old':>9s} {'grad_rms/sqrt(v)':>18s} {'step_rms':>10s}")
for j in [0, 1, 2, 4, 8, 15, 18, 25, 40, 55]:
    if j >= len(keep[0]):
        break
    print(f"{keep[0][j]['i']:6d} {st.mean(t[j]['dL'] for t in keep):9.4f} "
          f"{st.mean(t[j]['mismatch'] for t in keep):18.3f} "
          f"{st.mean(t[j]['step_rms'] for t in keep):10.4f}")

peak_i = max(range(len(keep[0])), key=lambda j: st.mean(t[j]["dL"] for t in keep))
print(f"\npeak dL at step {keep[0][peak_i]['i']}, "
      f"value {st.mean(t[peak_i]['dL'] for t in keep):+.4f}; "
      f"final {st.mean(t[-1]['dL'] for t in keep):+.4f}")

# dL_old is CUMULATIVE damage while the mismatch is instantaneous, so the
# meaningful test is against the damage RATE, not the level.
rate, mm, sz = [], [], []
for t in keep:
    for j in range(1, len(t)):
        dt = max(t[j]["i"] - t[j - 1]["i"], 1)
        rate.append((t[j]["dL"] - t[j - 1]["dL"]) / dt)
        mm.append(t[j - 1]["mismatch"])
        sz.append(t[j - 1]["step_rms"])
print(f"\ncorr(grad_rms/sqrt(v), damage RATE) : {corr(mm, rate):+.3f}")
print(f"corr(step_rms,          damage RATE) : {corr(sz, rate):+.3f}")
print(f"corr(grad_rms/sqrt(v), dL level)     : "
      f"{corr([p['mismatch'] for t in keep for p in t], [p['dL'] for t in keep for p in t]):+.3f}"
      f"   (level test, weaker: damage is an integral)")

reset = [run(s, True) for s in range(6)]
print("\n=== RESET Adam state at the boundary ===")
kp = st.mean(max(p["dL"] for p in t) for t in keep)
rp = st.mean(max(p["dL"] for p in t) for t in reset)
kf = st.mean(t[-1]["dL"] for t in keep)
rf = st.mean(t[-1]["dL"] for t in reset)
ka = st.mean(t[-1]["dacc"] for t in keep)
ra = st.mean(t[-1]["dacc"] for t in reset)
print(f"{'':10s} {'peak dL':>10s} {'final dL':>10s} {'final acc drop':>16s}")
print(f"{'keep':10s} {kp:10.4f} {kf:10.4f} {ka:16.4f}")
print(f"{'reset':10s} {rp:10.4f} {rf:10.4f} {ra:16.4f}")
d = [max(p["dL"] for p in a) - max(p["dL"] for p in b) for a, b in zip(keep, reset)]
print(f"\npaired peak-spike difference keep - reset: {st.mean(d):+.4f} "
      f"+/- {st.stdev(d):.4f}   {sum(v>0 for v in d)}/{len(d)} seeds")

json.dump({"keep": keep, "reset": reset}, open("results_boundary_transient.json", "w"))
print("\nwrote results_boundary_transient.json")
