# p3_03 exact fast matvec and Gram: step report

Status: PREDICTIONS ONLY (written before any p3_03 experiment ran; only a seed-0 correctness check of the new
operator had been done: matvec / rmatvec / fro2 / Gram agree with dense to <= 4e-15). Measured columns follow.

## Predictions (before the run)

Spec predictions:

| # | Prediction |
|---|---|
| P1 | Exact: matvec error <= 1e-12 relative; identical r_hat on 20/20 seeds; detection identical |
| P2 | Matvec flop ratio dense/FFT ~ L/8; wall-time break-even at L ~ 16-32; ~2-3x at L = 64, ~5x at L = 128; nearly independent of K |
| P3 | hankel_gram slower than herk at L = 16; break-even L ~ 32-64 |
| P4 | krylov_ranked with HankelOp beats the evd pipeline only at large L (>= 64); at default the evd pipeline stays fastest |
| P5 | Slopes in L at fixed M, K: dense matvec 1, FFT ~0; herk 2, hankel_gram 1 |

My refinements (from p2_04 / p3_01 timings: one dense X V with b = 21 ~2.1 ms at the default size, so ~3.3 ms at
b = 32; scipy FFT of length ~4000 ~25-35 us single thread):

| # | Refined prediction | Reason |
|---|---|---|
| P1' | matvec / rmatvec relative error ~1e-15; Gram ~1e-15 at K = 4000, growing ~linearly with K (sequential prefix sums: ~1e-13 at K = 1e5); r_hat identical 20/20; max angle dense vs HankelOp U 1e-13 .. 1e-11 (< 1e-10) | eps x (gap ratio s_1 / (s_r - s_r+1)) |
| P2' | FFT matvec at L = 16 ~3x SLOWER than dense (FFT ~9-10 ms vs GEMM ~3.3 ms for b = 32); break-even L ~ 48-64; ~2.5x faster at L = 128. rmatmat about the same as matmat. Ratio ~constant in K (slightly better for FFT at small K? no: both ~linear) | (M + 1) b = 288 FFTs of length 4096 vs N K b = 16 M complex MACs at GEMM speed |
| P3' | hankel_gram ~8-10x slower than herk at L = 16 (~60 ms vs ~7 ms: 31 lags x M^2 (K + L) elementwise numpy ops); NO break-even up to L = 128 (~1-1.5x slower there) | herk ~L^2 at BLAS speed, hankel_gram ~L at numpy elementwise speed (~2-3 ns per complex element and pass) |
| P4' | krylov_ranked HankelOp ~2x slower than krylov_ranked dense at L = 16 (256 matvec columns x 9 FFTs); faster than dense from L ~ 64; vs evd pipeline: slower at L <= 32, faster at L = 64 (~0.6x, unless saturation at r ~ 25 doubles b: then ~1x) and clearly at L = 128 (~0.3x) | p3_01: dense krylov_ranked 50 ms at N = 128, evd 8 / 34 / 183 ms at N = 128 / 256 / 512 |
| P5' | Slopes in L: dense matvec ~1, FFT ~0.1 (L outputs kept, M b inverse FFTs fixed); herk ~2 (1.5-2 at small L), hankel_gram ~1 | |

## Measured

(pending)
