"""Diagnostics: is the FBG damage model describing reality?

D1. How much damage reduction is even AVAILABLE on the orbit (AM-GM gap)?
    i.e. how far does trained network drift from the Fisher-balanced gauge?
D2. Is Adam's per-coordinate displacement really ~uniform (the alpha=0
    assumption)? Measure the actual |dtheta| distribution over a task.
D3. Paired single-boundary test: train task0, snapshot, then train task1
    with and without regauging FROM THE SAME STATE. Measure the true drop
    in task-0 accuracy and the true sum F*dtheta^2. This removes all the
    compounding noise of a 5-task run.
"""
from __future__ import annotations

import copy
import statistics as st

import torch
import torch.nn.functional as F

from clbench.data import rotated_mnist
from clbench.fbg import apply_gauge, diagonal_fisher, solve_gauge
from clbench.harness import evaluate, set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train_one(model, loader, task, epochs=1, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad()
            F.cross_entropy(model(x, task), y).backward()
            opt.step()
    return model


def flat(model):
    return torch.cat([p.detach().flatten().cpu() for p in model.parameters()])


def damage(model_a, model_b, fisher):
    d = 0.0
    pa = dict(model_a.named_parameters())
    for n, p in model_b.named_parameters():
        d += (fisher[n].cpu() * (p.detach().cpu() - pa[n].detach().cpu()) ** 2).sum().item()
    return d


rows = []
for seed in range(5):
    set_seed(seed)
    tasks = rotated_mnist(root="./data", seed=seed)
    model = MLP(heads=1, head_dim=10).to(DEV)
    train_one(model, tasks[0]["train_loader"], 0)

    fisher = diagonal_fisher(model, tasks[0]["train_loader"], 0, DEV)
    acc0 = evaluate_stub = None

    # ---- D1: available AM-GM gap
    _, _, info = solve_gauge(model, fisher, alpha=0.0, sweeps=40)

    base = copy.deepcopy(model)

    # ---- arm A: no regauge
    mA = copy.deepcopy(base)
    a0_before = sum(
        (mA(x.to(DEV), 0).argmax(1).cpu() == y).sum().item()
        for x, y in tasks[0]["test_loader"]) / 10000
    train_one(mA, tasks[1]["train_loader"], 0)
    a0_A = sum((mA(x.to(DEV), 0).argmax(1).cpu() == y).sum().item()
               for x, y in tasks[0]["test_loader"]) / 10000
    dmgA = damage(base, mA, fisher)

    # ---- D2: displacement distribution under Adam (arm A)
    disp = (flat(mA) - flat(base)).abs()
    d2 = {"median": disp.median().item(), "p90": disp.quantile(0.9).item(),
          "p99": disp.quantile(0.99).item(), "max": disp.max().item()}

    # ---- arm B: regauge from the SAME state, then train the same task
    mB = copy.deepcopy(base)
    c1, c2, _ = solve_gauge(mB, fisher, alpha=0.0, sweeps=40)
    apply_gauge(mB, c1, c2)
    a0_B_pre = sum((mB(x.to(DEV), 0).argmax(1).cpu() == y).sum().item()
                   for x, y in tasks[0]["test_loader"]) / 10000
    # fisher in the new gauge, for an apples-to-apples damage number
    fisherB = {n: v.clone() for n, v in fisher.items()}
    lay_c1 = c1.to(DEV)
    lay_c2 = c2.to(DEV)
    fisherB["body.0.weight"] /= (lay_c1 ** 2)[:, None]
    fisherB["body.0.bias"] /= lay_c1 ** 2
    fisherB["body.2.weight"] *= (lay_c1 ** 2)[None, :] / (lay_c2 ** 2)[:, None]
    fisherB["body.2.bias"] /= lay_c2 ** 2
    fisherB["heads.0.weight"] *= (lay_c2 ** 2)[None, :]
    baseB = copy.deepcopy(mB)
    train_one(mB, tasks[1]["train_loader"], 0)
    a0_B = sum((mB(x.to(DEV), 0).argmax(1).cpu() == y).sum().item()
               for x, y in tasks[0]["test_loader"]) / 10000
    dmgB = damage(baseB, mB, fisherB)

    rows.append({
        "seed": seed, "acc0_before": a0_before,
        "gauge_pred_ratio": info["damage_ratio"],
        "acc0_after_noregauge": a0_A, "acc0_after_regauge": a0_B,
        "regauge_preserved_acc": a0_B_pre,
        "true_damage_noregauge": dmgA, "true_damage_regauge": dmgB,
        "disp": d2,
    })
    r = rows[-1]
    print(f"seed {seed}: task0 acc {a0_before:.4f} -> "
          f"noregauge {a0_A:.4f} | regauge {a0_B:.4f}  "
          f"(regauge itself preserved {a0_B_pre:.4f})")
    print(f"         predicted damage ratio {info['damage_ratio']:.3f} | "
          f"true damage {dmgA:.4e} -> {dmgB:.4e} "
          f"(ratio {dmgB/dmgA:.3f})")
    print(f"         Adam |dtheta| med {d2['median']:.2e} p90 {d2['p90']:.2e} "
          f"p99 {d2['p99']:.2e} max {d2['max']:.2e}")

print("\n=== SUMMARY over 5 seeds ===")
print(f"predicted damage ratio (AM-GM gap available): "
      f"{st.mean(r['gauge_pred_ratio'] for r in rows):.3f}")
print(f"true damage ratio achieved                  : "
      f"{st.mean(r['true_damage_regauge']/r['true_damage_noregauge'] for r in rows):.3f}")
dA = [r["acc0_before"] - r["acc0_after_noregauge"] for r in rows]
dB = [r["acc0_before"] - r["acc0_after_regauge"] for r in rows]
print(f"task-0 accuracy drop, no regauge            : {st.mean(dA):.4f} +/- {st.stdev(dA):.4f}")
print(f"task-0 accuracy drop, with regauge          : {st.mean(dB):.4f} +/- {st.stdev(dB):.4f}")
paired = [a - b for a, b in zip(dA, dB)]
print(f"paired improvement (positive = FBG helps)   : {st.mean(paired):+.4f} +/- {st.stdev(paired):.4f}")
print(f"regauge is function-preserving in practice  : max acc change "
      f"{max(abs(r['regauge_preserved_acc']-r['acc0_before']) for r in rows):.2e}")
print(f"\nAdam displacement uniformity (p99/median)   : "
      f"{st.mean(r['disp']['p99']/r['disp']['median'] for r in rows):.1f}x "
      f"(alpha=0 assumes ~1x)")
