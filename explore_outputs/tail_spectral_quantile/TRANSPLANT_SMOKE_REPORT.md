# Campaign G — TSQR smoke report

## Static sampler checks

Using a synthetic two-class, 128-dimensional feature problem with injected
Laplace coordinates, TSQR:

- compiled with the repository virtual environment;
- summarized and replayed 4,096 finite features with valid class labels;
- used 9,408 bytes versus 9,280 for the rank-16 base summary, exactly the
  planned 128 bytes for two classes (64 bytes/class);
- matched the stored diagonal covariance in a 131,072-sample numerical check
  to a median relative error of 0.28%, consistent with sampling error.

## End-to-end R50 seed-0 smoke

| Method | Final ACC | Stored bytes |
|---|---:|---:|
| `gauss-r16` | 0.6778 | 7,376,000 |
| `tsqr-r16` | 0.6793 | 7,382,400 |

The one-seed difference is +0.0015. It is not a statistical result and does
not satisfy the campaign pass rule by itself. It confirms the full
cached-feature training path, byte accounting, and evaluation interface. The
next authorised action is the unchanged paired ten-seed R50 comparison.

