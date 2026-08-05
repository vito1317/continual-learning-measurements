# Campaign F — smoke report

Status: **passed; candidate-only**.

| Check | Command or condition | Result |
|---|---|---|
| Syntax | `.venv/bin/python -m py_compile clbench/feat_learners.py experiments_feat.py` | passed |
| Constructor and sampling | Synthetic two-class, rank-2 CPU fixture | passed; replay is finite and has expected shape |
| Byte accounting | Candidate versus `GaussLowRank` fixture | passed; exactly +2 bytes per stored class |
| MPS feature-harness smoke | R50, one seed, `gauss-r16,student-t-r16` | passed |

The MPS smoke uses the frozen campaign command with three epochs and the same
linear head and replay budget as the baseline:

| Method | Final ACC | Stored bytes |
|---|---:|---:|
| `gauss-r16` | 0.6778 | 7,376,000 |
| `student-t-r16` | 0.6868 | 7,376,200 |

The one-seed difference is only a feasibility observation. It is not evidence
for the candidate, does not satisfy the campaign's statistical bar, and does
not authorise a hyperparameter sweep. It authorises the pre-registered
10-seed R50 confirmation only.
