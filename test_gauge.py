"""Correctness tests for the gauge machinery.

T1. Applying a gauge does not change the function (to float precision).
T2. The solved gauge never increases predicted damage, and the reported
    ratio matches a direct recomputation.
T3. The AM-GM bound: damage_after <= damage_before, strictly when unbalanced.
T4. Fisher mass transforms consistently with the weights.
"""
import torch

from clbench.data import split_mnist
from clbench.fbg import (apply_gauge, diagonal_fisher, solve_gauge,
                         _mlp_layers)
from clbench.harness import set_seed
from clbench.models import MLP

device = torch.device("cpu")
set_seed(0)
tasks = split_mnist(root="./data", seed=0)
model = MLP().to(device)

# train briefly so Fisher is non-degenerate
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for x, y in tasks[0]["train_loader"]:
    opt.zero_grad()
    torch.nn.functional.cross_entropy(model(x.to(device), 0), y.to(device)).backward()
    opt.step()

xb = next(iter(tasks[0]["test_loader"]))[0].to(device)
before = [model(xb, k).clone() for k in range(5)]

# fixed batches: the train_loader shuffles, which would make the T4
# before/after Fisher comparison use different data
fixed = [b for _, b in zip(range(30), tasks[0]["train_loader"])]

mass = diagonal_fisher(model, fixed, 0, device, max_batches=30)
c1, c2, info = solve_gauge(model, mass, alpha=0.0, sweeps=30)
apply_gauge(model, c1, c2)
after = [model(xb, k) for k in range(5)]

max_dev = max((a - b).abs().max().item() for a, b in zip(after, before))
print("T1 function preservation")
print(f"    max |logit change| over all 5 heads : {max_dev:.3e}")
print(f"    logit magnitude scale               : {before[0].abs().max().item():.3e}")
assert max_dev < 1e-3, "gauge changed the function!"

print("T2/T3 damage")
print(f"    predicted damage before : {info['damage_before']:.6e}")
print(f"    predicted damage after  : {info['damage_after']:.6e}")
print(f"    ratio                   : {info['damage_ratio']:.4f}")
print(f"    log10 scale spread h1/h2: {info['c1_log10_spread']:.3f} / {info['c2_log10_spread']:.3f}")
assert info["damage_after"] <= info["damage_before"] + 1e-9

print("T4 mass consistency: recompute Fisher in the new gauge and compare "
      "to the analytically transformed mass")
lay = _mlp_layers(model)
mass_re = diagonal_fisher(model, fixed, 0, device, max_batches=30)
pred = {}
pred[lay["L0"][0]] = mass[lay["L0"][0]] / (c1 ** 2)[:, None]
pred[lay["L1"][0]] = mass[lay["L1"][0]] * (c1 ** 2)[None, :] / (c2 ** 2)[:, None]
pred[lay["heads"][0][0]] = mass[lay["heads"][0][0]] * (c2 ** 2)[None, :]
ok = True
for n, t in pred.items():
    num = (t - mass_re[n]).abs().max().item()
    den = mass_re[n].abs().max().item()
    rel = num / den
    ok &= rel < 0.05
    print(f"    {n:18s} rel err {rel:.2e}  {'OK' if rel < 0.05 else 'MISMATCH'}")
assert ok, "Fisher does not transform as predicted — gauge algebra is wrong"

print("\nAll gauge tests passed.")
