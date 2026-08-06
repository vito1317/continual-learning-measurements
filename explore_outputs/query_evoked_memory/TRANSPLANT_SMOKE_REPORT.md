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
efficacy. The one-seed R50 run is the required end-to-end smoke.

