# Campaign I — comparability report

## Fixed

CBGR and `gauss-r16` share the exact stored memory, cached features, task
stream, class order, linear head, optimizer, learning-rate schedule, epochs,
batch size, replay count, and paired seeds. They also share the uniform replay
label distribution. Inference is unchanged and task-ID free.

## Changed

Only the replay sample **within an already selected old label** changes. A
current-minibatch cue selects among four Gaussian draws for labels activated
by that batch; all other labels return the baseline first draw.

## Compute

CBGR performs one detached current-batch head pass and extra Gaussian sampling
for cued labels. It claims byte equality, not compute equality. Runtime is
reported with results. Observed end-to-end seed durations average about 3.2x
the baseline on R50 and 4.7x on ViT-B/16.

## Statistical decision

Candidate minus baseline is computed seed by seed. A two-sided paired t-test
over ten fixed seeds and a +0.003 final-accuracy threshold jointly determine
the pass/fail decision.
