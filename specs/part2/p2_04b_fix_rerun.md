# p2_04b: fix the complex64 upcast, remove wasted work, rerun 02-04

Read `p2_00_context.md` first. This step fixes `analysis/methods.py` and reruns. It adds no new methods.

## Why
p2_04 found two problems:
1. `numpy.linalg` qr, svd and eigh compute complex64 in double precision, so p2_03's complex64 svd, rsvd and
   krylov results were mixed precision.
2. The methods do work they then throw away (an unused Q factor, a full svd of B, copies from X.conj()).
   That makes the cost comparison unfair against svd and krylov.

## A. Real single precision
- Use `scipy.linalg` (qr, svd, eigh, with `check_finite=False`) everywhere in `methods.py`.
- New test (`test_part2_methods.py`): build X = U diag(s) V^H with s from 1 down to 1e-4 (κ = 1e4).
  Run "svd" in complex64. The angle error of the weakest singular vector must be > 1e-5 rad.
  True single precision gives ~ε32·κ ≈ 6e-4; a hidden upcast would give ~1e-7.
  Check this test FAILS on the old code before you fix it, and say so in the report.

## B. Remove wasted work (same math, so the results must not change)
- `_svd`: `qr(X^H, mode='r')`, since Q is never used.
- krylov and rsvd: replace `svd(B)` with `qr(B^H, mode='r')`, then the svd of the small R. Only Ub is needed.
- Don't write `X.conj().T @ Q`; compute `(Q^H @ X)^H`, which avoids a full copy of X.
- Before the edits, save U for every method and opts on default seed 0 (complex128).
  After the edits, the angle to the saved U must be < 1e-10. Make this a test.

## C. Rank and U from one factorization
`find_U_ranked(X, method, **opts) -> (r, U, info)`, for svd and evd only:
- svd: one TSQR. Its singular values go to `estimate_rank(X, s=...)`.
- evd: one eigh. s = sqrt(K·λ), sorted descending.
- Test: r equals `estimate_rank(X)` on default seeds 0-4.

rsvd and krylov still need `estimate_rank` separately (a cheap rank for them is a Part 3 topic).

## D. Reruns (in this order, each from a clean tree)
1. p2_02: complex128 numbers must match the old summary (dRes within 1e-6 dB). Report any difference.
2. p2_03: full sweep. Report old vs new complex64 numbers side by side.
3. p2_04: full sweep, plus a "pipeline" row: rank + U total time for find_U_ranked(svd), find_U_ranked(evd),
   estimate_rank + rsvd, and estimate_rank + krylov half_qr.
   **Before the p2_04 rerun, stop and ask Leon to prepare the machine:** reboot, AC power, no Chrome or Zoom.
   Wait for his "go".

## Predictions
| Item | Prediction |
|---|---|
| Old code vs the new upcast test | fails (angle ~1e-7) |
| complex64 svd, rsvd, krylov after the fix | worse than p2_03; break JNR drops by about 10 dB (svd ~120, rsvd ~110, krylov half_qr ~90 dB) |
| complex64 evd | unchanged: loses GPS at ~80 dB (its error comes from forming XX^H, not the factorization) |
| svd time | ~0.5× old (no Q) |
| krylov time | ~0.6× old (final svd 35 ms → ~14 ms) |
| evd / svd speed | ~2.5×, not 5× |
| krylov/svd crossover N | stays around 100-130 |
| Extra memory | evd ~N², rsvd ~K·b, krylov ~N·b(q+1) + K·b (no more ~N·K copies) |
| complex64 time | 0.3-0.5× of complex128 for QR-based methods; memory 0.5× for every method |
| Pipeline at default N=128 | one svd (rank + U) beats estimate_rank + krylov, because the krylov route pays for two factorizations' worth of work |

## Report
The usual format, plus one table: old vs new for every number that changed (p2_03 complex64, p2_04 times and memory).
STOP after the report.
