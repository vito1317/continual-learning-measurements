"""Experiment runner: sequential training + full accuracy matrix."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from .metrics import summarize


@torch.no_grad()
def evaluate(learner, task_id: int, loader) -> float:
    correct = total = 0
    for x, y in loader:
        logits = learner.predict(x, task_id)
        correct += (logits.argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / total


def run_sequence(learner, tasks: list[dict], verbose: bool = True) -> dict:
    T = len(tasks)
    R = np.zeros((T, T))
    t_start = time.time()
    for i, task in enumerate(tasks):
        t0 = time.time()
        learner.observe_task(i, task["train_loader"])
        for j in range(T):
            R[i, j] = evaluate(learner, j, tasks[j]["test_loader"])
        if verbose:
            row = " ".join(f"{R[i, j]:.3f}" for j in range(i + 1))
            print(f"  task {i} done in {time.time()-t0:5.1f}s | seen-task acc: {row}")
    out = summarize(R)
    out["R"] = R.tolist()
    out["wall_time_s"] = time.time() - t_start
    return out


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def save_results(path: str, results: dict) -> None:
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
