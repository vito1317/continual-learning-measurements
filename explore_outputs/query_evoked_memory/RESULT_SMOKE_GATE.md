# Campaign H — smoke-gate result

Status: **rejected at smoke; candidate-only.**

QECM's first full R50 seed paired `gauss-r16` at 0.6778 with `qecm-r12a4` at
0.6445, a -0.0333 final-accuracy difference. The candidate has essentially
the same storage budget (7,375,200 versus 7,376,000 bytes), so memory size
does not explain the outcome.

The pre-specified execution plan permits an early stop when the smoke is
directionally decisive. QECM routes half the replay batch to old labels
activated by the current input batch, which sacrifices broad old-class
coverage. The candidate is therefore rejected before the ten-seed R50 and
ViT-B/16 runs. No mixture-ratio, anchor-count, or retrieval-rule adjustment
is authorised inside Campaign H.

