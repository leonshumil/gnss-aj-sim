# p3_04: ACA / CUR compression inside the pipeline (read p3_00 first; uses p3_02_summary.json)

## Why
Brick's main ask. The risk to test: compression at the noise floor throws noise away, which can (1) break the rank
rule (it needs the noise edge) and (2) leave U less accurate (Part 2: RRQR, which picks raw noisy columns, got
detection 0-0.2). Every variant is graded by rank agreement and detection rate, not by speed alone.

## A. Column sampling (the C of CUR, along K)
U from X[:, S] with |S| = K_s in {250, 500, 1000, 2000, 4000}: rank via `krylov_ranked`, then project the FULL X
and grade. Sampling: uniform vs squared-column-norm (leverage proxy). Default + wideband, 20 seeds.
Theory: this is the same problem with K -> K_s, so the Part 1 BBP formula with beta = N/K_s predicts the angle.

## B. ACA on per-antenna tiles (blocks B1/B2 from p3_02)
`analysis/part3_aca.py`: partially pivoted ACA with a stopping tolerance tau (relative to the tile noise level, as
in p3_02) and a max rank; builds a low-rank operator X_tilde (sum of tile factors) with matvec/rmatvec and fro2.
tau in {-3, 0, +3, +10} dB, tiles from p3_02 (K_b = 1024 and the full K). Run `krylov_ranked` on X_tilde:
- B1: rank from X_tilde itself (expected to break).
- B2: rank from the exact cheap rank of p3_01/p3_03 (HankelOp), U from X_tilde.
Grade: r_hat, detection rate, residual, gps_loss, compression ratio, ACA build time, matvec time, total pipeline time.
Narrowband-only scenario as well (the best case from p3_02 P6).

## C. Error check of ACA itself
On XJ tiles (jammer only, truly low rank): ACA rank and error vs truncated SVD of the same tile (sanity: ACA
works where the matrix really is low rank).

## Predictions
| # | Prediction |
|---|---|
| P1 | A: angle follows BBP with beta = N/K_s within ~1 deg; detection holds down to the K_s where the weakest kept component crosses the BBP threshold (wideband fails first); uniform = norm sampling within noise (stationary data) |
| P2 | A: time ~ K_s/K of the full pipeline: the cleanest "acceleration with a known price" |
| P3 | B1: at tau >= 0 dB the noise edge disappears from X_tilde, so the rank rule gives nonsense (sigma2 badly under-estimated, rank too large or too small) |
| P4 | B2: tau <= -3 dB: little compression (tile rank ~ L), detection unchanged; tau = +3 dB: compression ~ p3_02 table, detection loss for wideband (weak Slepian dropped), ~unchanged for narrowband |
| P5 | B: including the ACA build, no net speed-up over HankelOp (p3_03) at L=16; a gain only for narrowband or L >= 64 |
| P6 | C: ACA on XJ tiles matches truncated SVD error within 10x at the same rank |

## Outputs
`analysis/part3_aca.py`, `analysis/p3_04_aca_cur.py` (--replot), tests (ACA on an exact low-rank matrix recovers it;
operator matvec = dense product of the factors), `analysis/figs/p3_04_colsample_bbp.{png,pdf}`,
`p3_04_aca_tradeoff` (detection rate vs time, one marker per tau), `analysis/results/p3_04_summary.json`.
Report per p3_00, commit, push, continue with p3_05.
