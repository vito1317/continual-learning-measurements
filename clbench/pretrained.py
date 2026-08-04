"""Split CIFAR-100 on a frozen pretrained backbone — the scale pivot.

WHY THIS REGIME. The MNIST harness's verdict on condensation (CONSTRAINTS C9)
was that pixel-space condensation dies of MODEL DRIFT: synthetic samples tuned
to one theta stop meaning anything when theta moves. A frozen pretrained
backbone removes the drift for the feature space entirely — features computed
once are valid forever — so distribution-level memory (the thing pixel
condensation could not deliver) becomes well-posed for the first time. This is
also the practically dominant CL regime since pretrained models became cheap.

DESIGN. ImageNet ResNet-18, frozen. CIFAR-100 resized to 224, features (512-d,
penultimate) extracted ONCE and cached to disk; every learner then operates on
cached features, so runs are as cheap as the MNIST harness and the same
paired-seed discipline applies. Tasks: 10 x 10 classes, class-incremental
(single head over all seen classes — the hard setting). Seeds vary the class
order and head init; features are seed-independent by construction.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn


FEAT_DIM = 512          # R18 default; use dims from the loaded cache instead

BACKBONES = {"r18": 512, "r50": 2048, "vitb16": 768}


def _build_backbone(name: str):
    import torchvision
    if name == "r18":
        net = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
    elif name == "r50":
        net = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = nn.Identity()
    elif name == "vitb16":
        net = torchvision.models.vit_b_16(
            weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1)
        net.heads = nn.Identity()
    else:
        raise ValueError(name)
    return net


def extract_cifar100_features(root: str = "./data", device=None,
                              batch: int = 256,
                              backbone: str = "r18") -> dict:
    """One-time per backbone: cache (features, labels) for both splits."""
    cache = os.path.join(root, f"cifar100_{backbone}.pt")
    if os.path.exists(cache):
        return torch.load(cache, map_location="cpu")

    import torchvision
    from torchvision import transforms

    device = device or torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    tf = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    net = _build_backbone(backbone).to(device).eval()

    out = {}
    for split, train in [("train", True), ("test", False)]:
        import torchvision as _tv
        ds = _tv.datasets.CIFAR100(root=root, train=train,
                                   download=True, transform=tf)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False,
                                         num_workers=2)
        feats, labels = [], []
        with torch.no_grad():
            for i, (x, y) in enumerate(dl):
                feats.append(net(x.to(device)).cpu())
                labels.append(y)
                if i % 20 == 0:
                    print(f"  {split}: batch {i}/{len(dl)}", flush=True)
        out[split] = (torch.cat(feats), torch.cat(labels))
    torch.save(out, cache)
    return out


def split_cifar100_feat(root: str = "./data", seed: int = 0,
                        n_tasks: int = 10, backbone: str = "r18"):
    """Class-incremental task stream over cached features.

    Returns a list of task dicts with train (X, y) tensors and, for eval,
    the cumulative test set of all classes seen so far.
    """
    data = extract_cifar100_features(root, backbone=backbone)
    Xtr, ytr = data["train"]
    Xte, yte = data["test"]

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(100, generator=g)
    per = 100 // n_tasks
    tasks = []
    for t in range(n_tasks):
        cls = order[t * per:(t + 1) * per]
        mtr = torch.isin(ytr, cls)
        seen = order[:(t + 1) * per]
        mte = torch.isin(yte, seen)
        tasks.append({
            "classes": cls.tolist(),
            "seen": seen.tolist(),
            "Xtr": Xtr[mtr], "ytr": ytr[mtr],
            "Xte_seen": Xte[mte], "yte_seen": yte[mte],
        })
    return tasks


class FeatHead(nn.Module):
    """The trainable part over frozen features.

    hidden=0 -> linear probe (the §8.7/8.8 setting, unchanged default);
    hidden>0 -> 2-layer MLP, the single variable of explore Card A: can a
    nonlinear head exploit distributional structure beyond a rank-r Gaussian?
    """

    def __init__(self, n_classes: int = 100, dim: int = FEAT_DIM,
                 hidden: int = 0):
        super().__init__()
        if hidden > 0:
            self.fc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                    nn.Linear(hidden, n_classes))
        else:
            self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.fc(x)
