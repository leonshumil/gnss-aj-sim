# p3_04 ACA / CUR compression inside the pipeline: step report

Status: PREDICTIONS ONLY (written before any p3_04 experiment ran). Measured columns follow.

## Predictions (before the run)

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

## Measured

(pending)
