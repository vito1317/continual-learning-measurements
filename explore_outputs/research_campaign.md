# Research campaign — frozen 2026-08-05

All fields frozen for the campaign. Candidate-only lane; nothing here is a
trusted-reproduction or novelty claim.

| field | value |
|---|---|
| current_research | commit `7226658` on `main` (anchor); work on `explore/head-capacity` |
| task_family | memory-based class-incremental learning over frozen pretrained features |
| dataset | split CIFAR-100, 10 tasks × 10 classes, class-IL, frozen ImageNet ResNet-18 penultimate features (cached `data/cifar100_r18.pt`; splits seed-deterministic) |
| benchmark | final ACC over all 100 classes after task 10; paired by seed, n = 10 |
| evaluation_source | `experiments_feat.py` (frozen) |
| sota_reference (on-harness, frozen) | feat-oracle 0.6143 (ceiling); gauss-r16 0.6141 @ 1.85 MB; gauss(diag) 0.5781 @ 205 KB; featER-200 0.3080 (byte-matched to diag) |
| sota_reference (literature contrast, not numerically comparable) | PASS (CVPR'21), Deep SLDA (2020), FeCAM (NeurIPS'23), FeTrIL (WACV'23), AdaGauss (NeurIPS'24) — all identified via web lookup, `external_provider` evidence class |
| compute_budget | local MPS; ≤ ~30 min background per 10-seed arm; ≤ 3 arms this campaign |

Prior measured constraints inherited from the anchor: CONSTRAINTS.md C1–C9;
REPORT.md §8.7–8.8 (the diag→rank-16→oracle saturation result this campaign
probes the boundary of).
