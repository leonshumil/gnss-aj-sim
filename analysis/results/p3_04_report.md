# p3_04 ACA / CUR compression inside the pipeline: step report

Status: DONE. 20 seeds per statistic, 3 scenarios (default J1+J2, wideband J2, narrowband J1), M = 8, L = 16, K = 4000.
Final numbers come from the clean commit 2a82aac (raw run); the summary and figures were regenerated with `--replot` at clean c7ce8d4.
Timing: threads = 1, warm-up + 5 interleaved repeats, median. Load gate: one wait at the start (1.33 -> 0.52); nothing flagged.

## 1. Built

- `analysis/part3_aca.py`:
  - `aca(A, tol, kmax)`: partially pivoted ACA. A term is kept while ||u|| ||v|| > tol.
  - `tile_slices`.
  - `TileACAOp(X, M, L, K_b, tau_db)`: per-antenna x per-K_b tiles, each compressed by ACA with tol = 10^(tau/20) x the tile's MP noise level. Provides matmat, rmatmat, exact fro2, storage_ratio, and dense.
  - `sample_columns(X, K_s, rule)`: uniform, or squared-norm with 1/sqrt(K p) reweighting.
- `analysis/p3_04_aca_cur.py`:
  - A: column sampling, then krylov_ranked or evd on X[:, S], then the full X projected; graded against BBP.
  - B1: krylov_ranked on X_tilde (rank and U both from X_tilde).
  - B2: exact rank from krylov_ranked on HankelOp; U from Krylov Ritz vectors of X_tilde.
  - C: ACA vs truncated SVD on the XJ tiles at the same rank.
  - Timing: one interleaved group per scenario.
  - `best_variant`: P6 for p3_05.
  - Figures: `p3_04_colsample_bbp`, `p3_04_aca_tradeoff`. Summary JSON: `p3_04_summary.json`.
- `tests/analysis/test_part3_aca.py`: 4 tests covering ACA exactness on a low-rank matrix, tile operator vs dense, fro2, and sampling weights.

## 2. Predictions vs measured

Baselines, svd pipeline on the full X: detection 0.95 / 1.00 / 1.00 (default / wideband / narrowband); residual -25.6 / -25.7 / -36.8 dB; r = 11 / 10 / 1.

| # | Prediction | Measured | Verdict |
|---|---|---|---|
| P1 | A: angle follows BBP (beta = N/K_s) within ~1 deg; detection holds down to the BBP crossing; uniform = norm | Uniform sampling: angle vs BBP 27.9/27.7, 20.1/20.1, 14.1/14.4, 10.1/10.2, 7.1/7.2 deg at K_s = 250…4000, all within 0.3 deg. Narrowband: 0.0035 deg (BBP 0.0036). Detection held at every K_s (worst: wideband at 0.95 vs svd at 1.00, one seed). Norm sampling is worse: +1.8 deg (default) and +5.8 deg (wideband) at K_s = 250 | angle OK; detection OK; uniform = norm NO |
| P2 | A: time ~ K_s/K of the full pipeline | A_kr_250 / kr_dense = 0.13 (K_s/K = 0.0625); A_kr_1000 / kr_dense = 0.30 (0.25); A_evd_250 / pipe_evd = 0.41; A_evd_1000 / pipe_evd = 0.60. Fixed costs (rank rule, Ritz step, column copy, N^3 eig) dominate below K_s ~ 1000 | NO (2-6x above K_s/K) |
| P3 | B1: rank is nonsense at tau >= 0 dB | At tau = 0 and +3 dB, ACA keeps every tile at full rank, so X_tilde ~ X and B1 is correct in 20/20 seeds (narrowband +3 dB, K_b = 4000: 18/20). At +10 dB: sigma2 <= 0 in 11-20 seeds and r = 26-44 on the rest, i.e. nonsense | OK only at +10 dB (ACA threshold shifted, see 3) |
| P4 | B2: tau <= -3 dB little compression, detection unchanged; +3 dB compression ~ p3_02, loss for wideband, ~none for narrowband | -3 / 0 / +3 dB: storage ratio 1.00-1.01 (no compression), detection and residual identical to svd. Exception: narrowband at +3 dB, ratio 0.91-0.95, residual +13-14 dB, detection held. +10 dB: ratio 0.63-0.66 (default/wideband) and 0.20-0.21 (narrowband); detection 0.95/0.95 (default/wideband) and 0.85-0.90 (narrowband); residual +21 to +33 dB worse than svd | NO: no compression at +3 dB, and narrowband loses most, not least |
| P5 | B: including the ACA build, no net speed-up over HankelOp at L = 16 | B2 total 164-200 ms vs kr_hankel 119-121 ms (1.4-1.7x slower) in every scenario. B1 at narrowband +10 dB: 45 ms, but rank broken | OK |
| P6 | C: ACA error within 10x of truncated SVD at the same rank | Median error ratio 2.3-4.3 (default and wideband; worst seed 5.2). Narrowband: XJ tiles have exact rank 1, both errors at round-off, ratio undefined | OK |
| A1' | Residual ~ 10 log10(r/K_s) | Narrowband: within 0.2-0.7 dB at every K_s. Default/wideband: within 0.1-0.4 dB at K_s >= 2000. At K_s <= 1000 it is 1.3-4.6 dB worse, because r drops by 1 and the dropped weak component leaves its whole power (step between 1000 and 2000 in the figure) | partly |
| A2' | Detection >= 0.9 and within 0.05 of svd down to K_s = 250; rank drops 1-3 below K_s = 1000 | Detection 0.95-1.00, within 0.05 everywhere. Rank drops by exactly 1 (11 -> 10, 10 -> 9) for K_s <= 1000 | OK (drop starts at 1000, not below it) |
| A3' | BBP angle within 1-2 deg; uniform = norm | uniform within 0.3 deg; norm 0.1-5.8 deg above BBP | angle OK, norm NO |
| A4' | A_kr_250 3-4 ms; A_evd_250 1-2 ms; sampling + evd is the fastest rank + U in Part 3 | A_kr_250 5.7-5.9 ms; A_evd_250 3.2-3.3 ms (0.41x evd); A_evd is the fastest rank + U measured | ordering OK, absolute times ~1.6x low |
| B1' | -3 dB: X_tilde = X, rank correct; >= 0 dB: sigma2 collapses | -3, 0, +3 dB: rank correct (X_tilde = X). +10 dB: sigma2 <= 0 or saturated | shifted by ~10 dB |
| B2' | Detection unchanged for all tau and scenarios; residual within ~1 dB at <= +3 dB, a few dB worse at +10 dB | <= 0 dB: identical. Narrowband +3 dB: residual +13 dB, detection held. +10 dB: residual +21-33 dB, detection -0.05 (wideband) and -0.10 to -0.15 (narrowband) | NO at +10 dB |
| B3' | ACA tile ranks = p3_02 SVD ranks +-1; ratio at 0 dB ~0.63 (default/wideband), ~0.07 (narrowband); -3 dB ~1.0 | 0 dB: ratio 1.00 everywhere, tile rank 16 = full. Ratio ~0.63 (default/wideband) and 0.20 (narrowband) is only reached at +10 dB | NO (~10 dB shift) |
| B4' | ACA build 5-20 ms; X_tilde matvec 0.6-1x dense (wideband), ~0.2x (narrowband); B2 total > kr_hankel | build 2.1-19.3 ms; matvec 1.3x dense at +3 dB, 1.0x at +10 dB (default/wideband), 0.55x (narrowband +10 dB); B2 > kr_hankel | build OK, matvec slower than predicted, P5 OK |
| C1' | ACA vs truncated SVD error ratio 1-3x | 2.3-4.3x | slightly above |

Timing at the default scenario (ms, rank + U only, no projection):

| item | ms |
|---|---|
| svd pipeline | 29.4 |
| evd pipeline | 7.9 |
| krylov_ranked dense | 43.9 |
| krylov_ranked HankelOp | 119.9 |
| A: 250 cols + kr | 5.7 |
| A: 250 cols + evd | 3.2 |
| A: 1000 cols + kr | 13.2 |
| A: 1000 cols + evd | 4.7 |
| ACA build (K_b = 4000, +3 dB) | 11.9 |
| X_tilde matmat (+3 dB) | 3.3 |
| dense matmat | 2.5 |
| B1 total, +3 dB | 73.8 |
| B2 total, +3 dB | 193.2 |

P6 (`best_variant`, strict rule: detection >= svd - 0.01 in all three scenarios, among the timed candidates):
- Chosen: B2_4000_3, at 193 ms.
- All four timed column-sampling candidates (K_s = 250 and 1000) fail by one wideband seed (0.95 vs 1.00).

## 3. Mismatches

- **ACA stopping threshold.** The spec rule (stop when ||u|| ||v|| < 10^(tau/20) x the tile MP level) never fires on noise below about +3 dB. Partial pivoting picks the largest residual entry, and the rank-one terms it builds on pure noise have ||u|| ||v|| of about 1.2-3x the MP level. ||u|| ||v|| is not a singular value. So "tau" is effectively offset by about +10 dB relative to the predictions, which assumed SVD-like truncation. All B predictions that used p3_02's SVD tile ranks are off by that shift.
- **Narrowband loses the most once ACA compresses.** At +10 dB its tiles keep 3 terms (ratio 0.20), and the noise the projector sees is badly mis-modelled. Krylov on X_tilde then returns a U with a 30 dB worse residual, and detection falls to 0.85-0.90. The spec expected wideband to suffer first.
- **Time does not scale as K_s/K.** Fixed costs dominate at N = 128.
- **Norm sampling is not equal to uniform.** Reweighting by 1/sqrt(K p) adds variance. The column norms are nearly equal, so it buys nothing and costs up to 6 deg of angle (wideband, K_s = 250).
- **The residual step between K_s = 1000 and 2000** in default/wideband comes from the rank rule dropping the weakest component (MP edge plus margin rises with beta = N/K_s). It is not from the angle.

## 4. Decisions taken without asking

1. **ACA tolerance.** I kept the spec definition (keep a term while ||u|| ||v|| > 10^(tau/20) x tile MP level) and documented the offset, rather than redefining tau. Accuracy runs at all four taus; timing at tau = +3 and +10 dB only (TIMED_TAUS), because -3 and 0 dB give X_tilde = X.
2. **B2 grading.** B2 takes the rank from krylov_ranked on HankelOp (exact X) and U from the leading r Ritz vectors of X_tilde (b = 32, q = 2). Residual and detection are graded on the full exact X.
3. **Third scenario: narrowband (J1 only).** Spec P4 makes a claim about narrowband, which needs its own scenario.
4. **Norm sampling.** Squared-norm sampling is reweighted by 1/sqrt(K p_j), which makes it unbiased for X X^H.
5. **"Within 0.01" at 20 seeds means "no seed lost".** One seed is 0.05, so I applied the rule literally. That disqualified column sampling on a single wideband seed. best_variant only considered timed candidates (K_s = 250 and 1000). p3_05 revisits this; see its report.
6. **C, narrowband.** XJ tiles are exactly rank 1, so both errors are at round-off. The ratio is reported as undefined, not as a number.
7. **Trade-off figure.** I replaced per-point labels with a legend, because the labels overlapped. The plot-only change is committed in c7ce8d4, and the figures were regenerated with `--replot`.

## 5. Limitations / bugs in frozen code

- No new bug found in frozen code. The krylov_ranked sigma2 <= 0 guard (p3_01) fired as designed on B1 at +10 dB (X_tilde removes noise, so the Frobenius fixed point goes negative). Loss of orthogonality up to 6e-4 was seen (blocks become nearly invariant when tiles have few terms). This is the same weakness of the frozen `methods._krylov` already reported in p3_01.
- Timing excludes the projection: rank + U only, as in p3_01 and p3_03. p3_05 times the whole pipeline.

## 6. Tests before / after

134 -> 138 passed (4 new in tests/analysis/test_part3_aca.py). Full suite: 138 passed in 68 s.

## 7. Slide takeaway

Only column sampling pays off. 250 of 4000 columns + evd gives rank + U in 3.2 ms (0.41x evd), and the residual cost follows BBP (-12 vs -26 dB) with detection within one seed. ACA tiles do not compress noisy data until tau ~ +10 dB, and at that point they cost 20-33 dB of residual and are slower than HankelOp.

## Appendix: predictions as committed before the run (efe3728)

Spec predictions:

| # | Prediction |
|---|---|
| P1 | A: angle follows BBP with beta = N/K_s within ~1 deg; detection holds down to the K_s where the weakest kept component crosses the BBP threshold (wideband fails first); uniform = norm sampling within noise |
| P2 | A: time ~ K_s/K of the full pipeline |
| P3 | B1: at tau >= 0 dB the noise edge disappears from X_tilde, so the rank rule gives nonsense |
| P4 | B2: tau <= -3 dB little compression, detection unchanged; tau = +3 dB compression ~ p3_02 table, detection loss for wideband, ~unchanged for narrowband |
| P5 | B: including the ACA build, no net speed-up over HankelOp at L = 16; a gain only for narrowband or L >= 64 |
| P6 | C: ACA on XJ tiles matches truncated-SVD error within 10x at the same rank |

My refinements (before the run):

| # | Refined prediction | Reason |
|---|---|---|
| A1' | Residual after projecting the full X with U from K_s columns ~ 10 log10(r / K_s): -13.6 / -16.6 / -19.6 / -22.6 / -25.6 dB at K_s = 250 / 500 / 1000 / 2000 / 4000 (default r = 11; wideband 0.4 dB lower) | each kept component leaves ~beta = N / K_s of its direction's power (sin^2 of the BBP angle x ell ~ beta), r components spread over N rows; this reproduces the measured full-K residual (-25.6 dB, p3_01) |
| A2' | Detection holds (>= 0.9, within 0.05 of the svd pipeline) down to K_s = 250 for both scenarios; rank drops by 1-3 below K_s = 1000 (weak components fall under the 3.42 dB margin as the edge rises), but the dropped components are weak (ell ~ 1): their leftover is ~ -21 dB per component | Part 2: detection degrades from residual ~ -10 dB |
| A3' | BBP angle of the weakest kept component: measured within ~1-2 deg of bbp_angle(cfg with K = K_s) when it is >= 5 deg; uniform = norm sampling (stationary data: column norms within a few %) | |
| A4' | Time: krylov_ranked on X[:, S] ~ K_s / K x krylov_ranked (3-4 ms at K_s = 250 vs ~50 ms); evd pipeline on X[:, S] even cheaper (~1-2 ms at 250 vs 8 ms): sampling + evd is the fastest rank + U in Part 3, priced by a predictable residual | |
| B1' | B1 (rank from X_tilde): tau = -3 dB tiles full rank, X_tilde = X: rank correct. tau >= 0 dB: sigma2 collapses (noise removed), rank saturates (b doubled to 42 = N // 3, unresolved) | |
| B2' | B2 (exact rank from HankelOp, U from X_tilde): detection unchanged (within 0.05) for ALL tau and all three scenarios, residual within ~1 dB of the svd pipeline at tau <= +3 dB, a few dB worse at +10 dB for wideband/default. I expect LESS loss than P4 says | p3_02: per-antenna tiles at +3 dB keep the full XJ rank (9 = 9) |
| B3' | ACA tile ranks = p3_02 SVD tile ranks +-1; storage ratio at 0 dB: ~0.63 (default/wideband, K_b = 1024 and full K), ~0.07 (narrowband); at -3 dB ~1.0 (no compression) | |
| B4' | Timing (seed 0, L = 16): ACA build (Python loop over 8 x 4 tiles x <= 16 steps) ~5-20 ms; X_tilde matvec ~0.6-1x dense (wideband), ~0.2x (narrowband, overhead bound); B2 total = kr_hankel + ACA + Krylov on X_tilde > kr_hankel alone: no net speed-up (P5 OK); B1 broken anyway | |
| C1' | ACA vs truncated SVD at the same rank on XJ tiles: Frobenius error ratio 1-3x (well within 10x) | |

