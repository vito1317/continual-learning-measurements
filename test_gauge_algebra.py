"""Deterministic check of the gauge algebra, on FIXED data.

Applies a known random gauge and verifies, exactly:
  1. the function is unchanged
  2. grad w.r.t. a coordinate multiplied by s is divided by s
  3. therefore Fisher divides by s^2, and F*g^2 divides by s^4
"""
import torch
import torch.nn.functional as F

from clbench.fbg import _mlp_layers, apply_gauge
from clbench.harness import set_seed
from clbench.models import MLP

torch.set_default_dtype(torch.float64)   # exact algebra, no float32 noise
set_seed(0)
device = torch.device("cpu")

model = MLP(in_dim=20, hidden=16, heads=3, head_dim=2).to(device)
x = torch.randn(64, 20)
y = torch.randint(0, 2, (64,))
lay = _mlp_layers(model)


def grads(m):
    m.zero_grad()
    loss = sum(F.cross_entropy(m(x, k), y) for k in range(3))
    loss.backward()
    return {n: p.grad.detach().clone() for n, p in m.named_parameters()}, loss.item()


g0, loss0 = grads(model)
out0 = [model(x, k).detach().clone() for k in range(3)]

c1 = torch.rand(16).mul(2.0).add(0.3)   # arbitrary positive gauge
c2 = torch.rand(16).mul(2.0).add(0.3)
apply_gauge(model, c1, c2)

g1, loss1 = grads(model)
out1 = [model(x, k).detach() for k in range(3)]

print("1. function preservation (float64)")
dev = max((a - b).abs().max().item() for a, b in zip(out0, out1))
print(f"   max logit deviation : {dev:.3e}")
print(f"   loss before/after   : {loss0:.15f} / {loss1:.15f}")
assert dev < 1e-10, "function changed"

print("\n2. gradient transformation  grad' = grad / s")
# s for each parameter block
S = {
    lay["L0"][0]: c1[:, None].expand_as(g0[lay["L0"][0]]),
    lay["L0"][1]: c1,
    lay["L1"][0]: c2[:, None] / c1[None, :],
    lay["L1"][1]: c2,
}
for w, b in lay["heads"]:
    S[w] = (1.0 / c2)[None, :].expand_as(g0[w])
    S[b] = torch.ones_like(g0[b])

worst = 0.0
for n, s in S.items():
    pred = g0[n] / s
    err = (pred - g1[n]).abs().max().item()
    scale = g1[n].abs().max().item() + 1e-30
    worst = max(worst, err / scale)
    print(f"   {n:16s} rel err {err/scale:.2e}")
assert worst < 1e-9, "gradient does not transform as 1/s"

print("\n3. therefore Fisher (grad^2) divides by s^2 and F*g^2 by s^4 — implied.")
print("   max relative error across all blocks: %.2e" % worst)
print("\nGauge algebra verified exactly.")
