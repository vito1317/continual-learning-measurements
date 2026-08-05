# Campaign F — execution plan

## Hypothesis

The small residual to the feature oracle on R50 and ViT-B/16 is a
non-Gaussian, heavy-tail error in the discarded spectral band. A
covariance-preserving Student-t residual can recover some of it without
allocating another covariance direction.

## Intervention

For class \(c\), retain the rank-16 Gaussian draw

\[
 x = \mu_c + U_c \operatorname{diag}(\sqrt{s_c})z +
     \operatorname{diag}(\sqrt{v_c})\epsilon .
\]

Replace only \(\epsilon\sim\mathcal N(0,I)\) by a multivariate Student-t
residual scaled to have unit covariance:

\[
 \epsilon = z_r\sqrt{(\nu_c-2)/q}, \quad
 z_r\sim\mathcal N(0,I), \quad q\sim\chi^2_{\nu_c}.
\]

Each class stores \(\nu_c\) as one `float16`. It is fitted from the discarded
band's mean excess kurtosis \(k_c\) using
\(\nu_c=4+6/\max(k_c,\varepsilon)\), clipped to a conservative finite range.
The fit happens while the current task's class features are available; no raw
features are retained after the summary is stored.

## Fixed controls

- Existing `gauss-r16` implementation and its stored covariance are unchanged.
- Frozen cached R50 or ViT-B/16 features; same seed-deterministic class orders.
- Linear head, Adam, learning rate, epochs, batch size, replay batch size,
  class masking, and test function are unchanged.
- The candidate reports its exact stored bytes, including the 2-byte
  degrees-of-freedom value per stored class.

## Staged execution

1. Add one subclass and one registry entry; run syntax/import/constructor and
   covariance smoke checks.
2. Run one seed per backbone to catch numerical or MPS sampling failures.
3. If both smokes pass, run paired 10-seed candidate-versus-baseline commands.
4. Compare final ACC by seed; apply the decision criterion in `IDEA_GATE.md`.

No hyperparameter sweep is authorised. A failure is informative because the
intervention directly tests the heavy-tail explanation left after the
rank- and GMM-based falsifications.

