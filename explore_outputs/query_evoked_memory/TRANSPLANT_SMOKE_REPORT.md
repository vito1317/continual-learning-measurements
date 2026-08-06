# Campaign H — QECM static smoke report

## Synthetic read/write check

Using two synthetic 128-dimensional classes (96 samples/class), QECM:

- compiled with the repository virtual environment;
- wrote four feature episodes for each class;
- replayed 128 finite feature vectors with labels restricted to stored old
  classes;
- consumed 9,264 bytes, versus 9,280 for the rank-16 Gaussian base, exactly
  eight fewer bytes/class.

The test manually supplies a current-feature query and verifies that QECM can
select a currently activated old class, retrieve one of its episodes, and
combine it with rank-12 Gaussian replay. It does not measure learning
efficacy.

## End-to-end R50 seed-0 smoke

| Method | Final ACC | Stored bytes |
|---|---:|---:|
| `gauss-r16` | 0.6778 | 7,376,000 |
| `qecm-r12a4` | 0.6445 | 7,375,200 |

The candidate is **-0.0333** on the same seed. This is a decisive
directional failure for a smoke gate and terminates Campaign H before the
pre-registered ten-seed arms. It is reported as a smoke rejection, not a
ten-seed statistical conclusion.

