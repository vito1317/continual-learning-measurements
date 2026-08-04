"""Quick smoke test: 1 epoch, finetune only, verify the harness runs."""
import torch

from clbench.baselines import Finetune
from clbench.data import split_mnist
from clbench.harness import run_sequence, set_seed
from clbench.models import MLP

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)
set_seed(0)
tasks = split_mnist(root="./data", seed=0)
learner = Finetune(MLP(), device, epochs=1)
res = run_sequence(learner, tasks)
print({k: round(v, 4) if isinstance(v, float) else v
       for k, v in res.items() if k != "R"})
