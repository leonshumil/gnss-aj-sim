# p3_03: exact fast matvec and Gram from the Hankel structure (read p3_00 first)

## Why
Each antenna block X_m is Hankel (layout checked in p3_02). That gives EXACT speed-ups with no approximation, so
there is no detection risk. It is the fair baseline any ACA/CUR gain (p3_04) must beat.

## (a) FFT matvec: `analysis/part3_fast.py`, class `HankelOp(x_seqs, M, L, K)`
- X @ V (V: K x b): FFT of each column of V once; per antenna, pointwise product with the precomputed FFT of x_m,
  inverse FFT, keep L outputs. Cost ~ (M+1)*b FFTs of length n = next_fast_len(K+L).
- X^H @ U (U: N x b): per antenna, FFT of the zero-padded u_m (L entries) times conj FFT of x_m, SUM over antennas
  in the frequency domain, then b inverse FFTs. Same cost.
- fro2 = ||X||_F^2 in O(M*K) from prefix sums of |x_m|^2.
- Precompute FFT(x_m) once per X. scipy.fft, workers=1.
- Plug into `krylov_ranked` (p3_01) as the operator. Must give the same r_hat, and U within 1e-10 subspace angle
  of the dense run.

## (b) Structured Gram for the evd pipeline: `hankel_gram(x_seqs, M, L, K)`
G[(m,l),(m',l')] = sum_k x_m[k+l] conj(x_m'[k+l']) (adapt to the real layout). For each lag d = l - l' and each
antenna pair, form p[n] = x_m[n] conj(x_m'[n-d]) once (vectorised over m, m'), take prefix sums, and read each
entry as a difference of two prefix values. Cost O(M^2 L K) instead of O(M^2 L^2 K) (herk). Then run the evd
pipeline on G (rank from eigenvalues, U). Must equal herk to <= 1e-12 relative.
Optional, only if time remains: the FFT cross-correlation version, O(M^2 K log K + N^2 L).

## Experiments
- E1 exactness: (a) and (b) vs dense on default + wideband, seed 0. Krylov-ranked with HankelOp vs dense,
  20 seeds: r_hat identical, max angle, detection rate identical.
- E2 matvec time, b = 32: dense X@V and X^H@U vs HankelOp; L in {8, 16, 32, 64, 128} at M=8, K=4000; K in
  {2e3, 4e3, 1e4, 4e4, 1e5} at L=16.
- E3 Gram time: herk (Part 2) vs hankel_gram, same L and K grids.
- E4 pipelines at the same grids: krylov_ranked dense vs krylov_ranked HankelOp; evd (herk) vs evd (hankel_gram).
  Ratios against the svd and evd pipelines measured in the same run.

## Predictions
| # | Prediction |
|---|---|
| P1 | Exact: matvec error <= 1e-12 relative; identical r_hat on 20/20 seeds; detection identical |
| P2 | Matvec flop ratio dense/FFT ~ L/8; wall-time break-even later, at L ~ 16-32, because GEMM runs at many more flops/s than FFT; ~2-3x at L=64, ~5x at L=128; nearly independent of K (log K) |
| P3 | hankel_gram slower than herk at L=16 (elementwise numpy vs BLAS3); break-even L ~ 32-64 |
| P4 | Pipeline: krylov_ranked with HankelOp beats the evd pipeline only at large L (>= 64); at default the evd pipeline stays fastest |
| P5 | Slopes in L at fixed M, K: dense matvec 1, FFT ~0; herk 2, hankel_gram 1 |

## Outputs
`analysis/part3_fast.py`, `analysis/p3_03_fft_matvec.py` (--replot), tests (exactness of matvec, rmatvec, fro2,
Gram on a random Hankel-stacked matrix of the real layout), `analysis/figs/p3_03_matvec_vs_L.{png,pdf}`,
`p3_03_gram_vs_L`, `p3_03_pipeline_vs_L`, `analysis/results/p3_03_summary.json`.
Report per p3_00, commit, push, continue with p3_04.
