# Campaign I — CBGR static smoke report

Using two synthetic 128-dimensional classes (96 samples/class), CBGR:

- compiled with the repository virtual environment;
- returned 128 finite replay features with labels restricted to stored old
  classes;
- stored exactly 9,280 bytes, equal to rank-16 Gaussian replay;
- forced all current queries to activate class 0 and then verified that all
  73 replay items labeled class 1 matched the first baseline Gaussian draw
  exactly under an identical random seed.

This verifies the key causal distinction from Campaign H: cue conditioning
cannot alter replay-label frequencies or unactivated classes. It is not a
learning result. The paired R50 seed-0 run is the required end-to-end smoke.

