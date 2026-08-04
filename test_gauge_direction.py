"""Does applying the solved gauge ACTUALLY reduce the damage functional?

The earlier tests could not catch a direction error: the objective is
symmetric under c -> 1/c together with a flip of the exponent sign, so
"predicted damage before/after" is identical for the solution and its
reciprocal. This test closes that hole by measuring the damage functional
on the network AFTER the gauge has been applied, from a freshly measured
Fisher on the SAME fixed data.

If the solver and the applier agree, post-application headroom -> 1.0.
"""
import torch

from clbench.data import rotated_mnist
from clbench.fbg import apply_gauge, diagonal_fisher, solve_gauge
from clbench.harness import set_seed
from clbench.models import MLP

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
set_seed(0)
tasks = rotated_mnist(root="./data", seed=0)
probe = [b for _, b in zip(range(20), tasks[0]["train_loader"])]

model = MLP(heads=1, head_dim=10).to(DEV)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for x, y in tasks[0]["train_loader"]:
    opt.zero_grad()
    torch.nn.functional.cross_entropy(model(x.to(DEV), 0), y.to(DEV)).backward()
    opt.step()

print("iterating solve+apply; headroom should go to 1.000 after the first pass")
for it in range(4):
    f = diagonal_fisher(model, probe, 0, DEV)
    c1, c2, info = solve_gauge(model, f, sweeps=80)
    print(f"  pass {it}: measured headroom {info['damage_ratio']:.4f} "
          f"(predicted damage {info['damage_before']:.4e} -> "
          f"{info['damage_after']:.4e})")
    apply_gauge(model, c1, c2)

f = diagonal_fisher(model, probe, 0, DEV)
_, _, info = solve_gauge(model, f, sweeps=80)
print(f"  final : measured headroom {info['damage_ratio']:.4f}")

if info["damage_ratio"] > 0.99:
    print("\nPASS — applying the solved gauge lands on the balanced point.")
else:
    print("\nFAIL — the applied gauge does not reach the solver's optimum. "
          "Solver and applier disagree (direction or transform bug).")
    # which way does it actually go? try the reciprocal
    set_seed(0)
    m2 = MLP(heads=1, head_dim=10).to(DEV)
    opt = torch.optim.Adam(m2.parameters(), lr=1e-3)
    for x, y in tasks[0]["train_loader"]:
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m2(x.to(DEV), 0), y.to(DEV)).backward()
        opt.step()
    f2 = diagonal_fisher(m2, probe, 0, DEV)
    c1b, c2b, _ = solve_gauge(m2, f2, sweeps=80)
    apply_gauge(m2, 1.0 / c1b, 1.0 / c2b)
    f2 = diagonal_fisher(m2, probe, 0, DEV)
    _, _, info2 = solve_gauge(m2, f2, sweeps=80)
    print(f"  reciprocal gauge instead -> headroom {info2['damage_ratio']:.4f}")
