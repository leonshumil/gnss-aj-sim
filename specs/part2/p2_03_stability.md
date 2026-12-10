# p2_03: stability vs JNR and precision (criterion: STABILITY)

Read `p2_00_context.md` first. You may edit `analysis/methods.py`; it belongs to Part 2.

## Question
Is each method backward stable in the course sense? If one is only conditionally stable, what condition on kappa(X)
does it need, and at what JNR does it stop protecting GPS, in complex128 and in complex64?

## Definitions (put them in the module docstring)
- **Backward error eta(U).** Orthonormalize U in float64 first. U spans the exact top-r left singular subspace
  of X + dX if the cross block (I − UU^H) X X^H U is zero. The smallest such dX is
  dX = −(I − UU^H) X W W^H, with W = orth(X^H U). So:
  `eta = ||X W − U (U^H X W)||_2 / ||X||_2`.
  Always evaluate it in float64, using the original complex128 X.
- **Forward error:** the largest principal angle between U and U_ref = svd(X) in complex128.
- **Orthogonality loss:** ||U^H U − I||_2, computed from U as returned.
- **kappa_r = s_1 / s_r** (strongest over weakest kept). Also record s_1, s_r, s_{r+1}.

## Script: `analysis/part2_stability.py`
- **JNR sweep:** shift every jammer's JNR by the same dB offset, so the strongest jammer goes 40, 50, ..., 140 dB.
  Name the config field in the report. Values above ~80 dB are non-physical; shade or label them in the figures.
- Use the default scenario, seeds 0..19, K = 4000, r = estimate_rank(X) on the complex128 X. Log r and r_true.
- **Methods:** svd, evd, rsvd (p=10, q=4), krylov (p=10, q=2), plus krylov with `half_qr=True` (see below).
- **Precision:** run each method on X (complex128) and on `X.astype(complex64)`.
  For complex64 also run svd in complex128 on the rounded X. That separates data rounding from algorithm error.
- **Projection and detection:** project in the method's dtype, then report residual_jnr_db and detect.
  For complex64, run one projection pass and a second pass (p2_01 found that one pass leaves about ε·||X||).
- **Summary:** `analysis/results/p2_03_summary.json`. For each JNR, dtype and method: median and max of eta,
  angle and orthogonality loss; detection rate; median residual. Also give the fitted slopes of log10 eta and
  log10 angle vs log10 kappa_r, over the JNR range where they are above the noise floor.

## New option in `methods.py`: `krylov(..., half_qr=False)`
With `half_qr=True`, QR-orthonormalize X^H Q before multiplying by X, inside every XX^H application.
The span doesn't change in exact arithmetic. Default stays False, so p2_02 results are unchanged.

## Figures
- **fig_p2_03a:** eta vs JNR, one panel each for complex128 and complex64. Add guide lines for ε and ε·kappa_r.
- **fig_p2_03b:** angle to U_ref vs JNR, same layout. Add guide lines for ε·kappa_r and ε·kappa_r². Draw the BBP floor
  as a horizontal line: the median angle between svd and U_true, about 7°. Algorithm error matters only above it.
- **fig_p2_03c:** detection rate vs JNR, a line for each method and dtype.

## Predictions (ε = 1.1e-16 / 6e-8; kappa_r ~1e4 at 60 dB, ×10 per 20 dB)
| Method | eta | angle | breaks (angle near the BBP floor, detection lost) |
|---|---|---|---|
| svd | ~ε, flat in JNR (slope 0) | ~ε·kappa_r (slope 1) | never in the sweep, either dtype |
| evd | ~ε·kappa_r (slope 1): squaring kappa makes it NOT backward stable in X | ~ε·kappa_r² (slope 2), p2_01: 5e-9 at 60 dB | c128: ~130-140 dB; **c64: ~50 dB, already broken at the default 60 dB** |
| rsvd q=4 | ~ε (QR after every half-step) | like svd, plus the p2_02 gap error | not in the sweep |
| krylov (default) | ~ε·kappa_r: X(X^H Y) without normalization rounds at ε·s_1², like evd | slope 2 | c64: like evd, ~50-60 dB |
| krylov half_qr | ~ε | slope 1 | not in the sweep |
| svd on rounded X (c64) | — | — | data rounding raises the floor by about ε32²·JNR, which reaches about −4 dB re noise at 140 dB. Mild loss only |

Also predicted: one complex64 projection pass leaves a residual near ε32·||X||, about 1e-4 of ||X|| at 60 dB, which grows with JNR.
At high JNR this may set the residual floor until a second pass removes it.

## Conditional stability statement (end of the report, one sentence per method)
Use the form: "method X is backward stable (eta = O(ε)); its subspace angle is ~ε·kappa_r^a, so it protects GPS while
ε·kappa_r^a is below the BBP floor angle, that is, for JNR below ___ dB in complex___."

## Tests (`tests/analysis/test_part2_stability.py`)
1. eta(svd U) < 1e-14 on the default scenario, seed 0, complex128.
2. Sanity: if U is rotated by an angle t into the noise space, eta increases with t, and eta(t=0) < 1e-14.
3. In complex128, krylov half_qr and the default krylov agree to an angle < 1e-8.
4. Every method run on complex64 input returns a complex64 U.

STOP after the report.
