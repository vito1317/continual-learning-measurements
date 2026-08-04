"""Task-sequence builders for continual-learning benchmarks.

Protocol: split-MNIST — MNIST digits partitioned into 5 binary tasks
(0/1, 2/3, 4/5, 6/7, 8/9), trained sequentially. Class-incremental
labels are remapped to {0,1} per task head-slot so a single 10-way
head can be used with task-agnostic evaluation, or per-task 2-way
evaluation with task identity (task-incremental). We report the
standard task-incremental protocol (multi-head) plus a shared-head
domain-incremental variant.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

SPLIT_MNIST_TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def _mnist_tensors(root: str, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    ds = datasets.MNIST(root=root, train=train, download=True,
                        transform=transforms.ToTensor())
    x = ds.data.float().div_(255.0).view(-1, 784)
    # standard MNIST normalization
    x = (x - 0.1307) / 0.3081
    y = ds.targets.clone()
    return x, y


def split_mnist(root: str = "./data", batch_size: int = 128,
                seed: int = 0) -> list[dict]:
    """Return a list of 5 tasks, each {train_loader, test_loader, classes}.

    Labels inside each task are remapped to 0/1 (multi-head protocol);
    original class ids kept in `classes` for reference.
    """
    xtr, ytr = _mnist_tensors(root, train=True)
    xte, yte = _mnist_tensors(root, train=False)
    g = torch.Generator().manual_seed(seed)

    tasks = []
    for classes in SPLIT_MNIST_TASKS:
        tr_mask = (ytr == classes[0]) | (ytr == classes[1])
        te_mask = (yte == classes[0]) | (yte == classes[1])
        xtr_t, ytr_t = xtr[tr_mask], (ytr[tr_mask] == classes[1]).long()
        xte_t, yte_t = xte[te_mask], (yte[te_mask] == classes[1]).long()
        perm = torch.randperm(len(xtr_t), generator=g)
        xtr_t, ytr_t = xtr_t[perm], ytr_t[perm]
        tasks.append({
            "classes": classes,
            "train_loader": DataLoader(TensorDataset(xtr_t, ytr_t),
                                       batch_size=batch_size, shuffle=True),
            "test_loader": DataLoader(TensorDataset(xte_t, yte_t),
                                      batch_size=512, shuffle=False),
            "n_train": len(xtr_t),
        })
    return tasks


def rotated_mnist(root: str = "./data", batch_size: int = 128, seed: int = 0,
                  angles: tuple = (0, 22.5, 45, 67.5, 90),
                  n_train_per_task: int = 10000) -> list[dict]:
    """Domain-incremental: same 10-way problem under increasing rotation.

    Harder than split-MNIST for interference; shared single head.
    """
    import torchvision.transforms.functional as TF

    ds = datasets.MNIST(root=root, train=True, download=True)
    x_all = ds.data.float().div_(255.0)  # (N,28,28)
    y_all = ds.targets.clone()
    ds_te = datasets.MNIST(root=root, train=False, download=True)
    xte_all = ds_te.data.float().div_(255.0)
    yte_all = ds_te.targets.clone()

    rng = np.random.default_rng(seed)
    tasks = []
    for angle in angles:
        idx = rng.choice(len(x_all), size=n_train_per_task, replace=False)
        xtr = x_all[idx]
        ytr = y_all[idx]
        xtr = TF.rotate(xtr.unsqueeze(1), angle).squeeze(1)
        xte = TF.rotate(xte_all.unsqueeze(1), angle).squeeze(1)
        xtr = ((xtr - 0.1307) / 0.3081).view(-1, 784)
        xte = ((xte - 0.1307) / 0.3081).view(-1, 784)
        tasks.append({
            "classes": tuple(range(10)),
            "angle": angle,
            "train_loader": DataLoader(TensorDataset(xtr, ytr),
                                       batch_size=batch_size, shuffle=True),
            "test_loader": DataLoader(TensorDataset(xte, yte_all.clone()),
                                      batch_size=512, shuffle=False),
            "n_train": len(xtr),
        })
    return tasks
