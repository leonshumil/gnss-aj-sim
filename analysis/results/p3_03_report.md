# p3_03 exact fast matvec and Gram: step report

Run from the committed tree 5dc3035 (stamp git_dirty = false). Load gate: all 10 timing blocks ran at 1-min load
<= 0.98 (1 wait, none flagged). Predictions committed in 4c2fdc1 before the run (appendix).

## 1. Built
- `analysis/part3_fast.py`
  - `HankelOp(S, L)`: X as an operator from its antenna streams, for krylov_ranked (shape, dtype, matmat, rmatmat,
    fro2, dense).
    - X V: FFT of conj(V) once, then per antenna an inverse FFT of S_m conj(W), keeping L lags.
    - X^H U: per-antenna FFT of the padded conj(u_m), summed over antennas in frequency, then b inverse FFTs.
    - fro2 by prefix sums, O(M K).
    - Layout from p3_02: X_m[l, k] = s_m[k + L - 1 - l] (Toeplitz as stored). scipy.fft, workers = 1.
  - `hankel_gram(S, L)` = X X^H / K from lag-wise prefix sums, O(M^2 (2L-1) K).
  - `evd_ranked_gram(C, K)`: the evd pipeline on a given Gram (eigh + estimate_rank(s=...)).
- `analysis/p3_03_fft_matvec.py`
  - E1 exactness: seed 0 products; 20 seeds krylov_ranked dense vs HankelOp and evd herk vs hankel_gram.
  - E2-E4: 11 callables per size, interleaved, load-gated.
  - `--replot`; figs p3_03_matvec_vs_L, p3_03_gram_vs_L, p3_03_pipeline_vs_L; results/p3_03_summary.json.
- `tests/analysis/test_part3_fast.py`: 5 tests.
  - matvec / rmatvec / fro2 / Gram exact on 2 random stacks of the real layout.
  - krylov_ranked HankelOp = dense, and evd(hankel_gram) = evd(herk) on seed 0.

## 2. Predictions vs measured (b = 32; times: median of 5 interleaved repeats, 1 thread)
| # | Prediction (before run) | Measured | |
|---|---|---|---|
| P1 | matvec error <= 1e-12; r_hat 20/20; detection identical | seed-0 relative errors: matvec 7.9e-16, rmatvec 7.3e-16, fro2 2.7e-15, Gram 1.7e-15; r_hat 20/20 + 20/20 (default, wideband); max angle 1.1e-12 rad; detection identical seed by seed (0.95 / 1.0); evd(hankel_gram): rank 40/40, angle <= 1.1e-8 | OK |
| P1' | (mine) ~1e-15 errors; angle 1e-13..1e-11 | as predicted (angle 7.8e-13 .. 1.1e-12) | OK |
| P2 | dense/FFT break-even L 16-32; ~2-3x at 64, ~5x at 128; ~K-independent | dense / FFT: 0.10 / 0.23 / 0.47 / 0.78 / 1.47 at L = 8 / 16 / 32 / 64 / 128; break-even L = 84 (X V), 78 (X^H U). vs K (L = 16): 0.26 / 0.22 / 0.15 / 0.10 / 0.08, so the FFT gets WORSE with K | MISS |
| P2' | (mine) FFT ~3x slower at L = 16 (9-10 ms vs 3.3 ms); break-even 48-64; ~2.5x at 128 | FFT 11.2 ms vs GEMM 2.6 ms (4.3x slower); break-even ~80; 1.5x at 128 | MISS (closer than the spec) |
| P3 | hankel_gram slower at L = 16; break-even L 32-64 | herk / hankel_gram: 0.07 / 0.17 / 0.30 / 0.50 / 0.89; no break-even up to 128 | MISS |
| P3' | (mine) 8-10x slower at L = 16; no break-even up to 128 (~1-1.5x slower there) | 5.8x slower at L = 16, 1.1x slower at 128 | OK |
| P4 | krylov_ranked HankelOp beats evd only at L >= 64; evd fastest at default | kr_hankel / evd: 27.7 / 16.5 / 3.7 / 2.8 / 0.31; crossover L ~ 89 (N ~ 710); evd fastest at default (8.1 ms vs 133 ms) | OK (at 128, not 64) |
| P4' | (mine) kr_hankel ~2x kr_dense at L = 16, faster from L ~ 64; vs evd faster at 64 (~0.6x, ~1x if saturated) and at 128 (~0.3x) | kr_hankel / kr_dense: 2.84 at 16, 1.42 at 64, 0.89 at 128 (crossover ~108); vs evd: 2.8x at 64 (saturated), 0.31x at 128 | partly (64 MISS) |
| P5 | slopes in L: dense 1, FFT ~0, herk 2, hankel_gram 1 | dense matvec 0.98 / 0.89, FFT 0.01 / 0.04, herk 1.87, hankel_gram 1.00; pipelines: svd 1.90, evd 2.29, kr_dense 1.25, kr_hankel 0.74 | OK |

Times (ms) at the default size (M = 8, L = 16, K = 4000): dense X V 2.6, FFT X V 11.2, herk 5.4, hankel_gram 31.2,
svd pipeline 29.0, evd pipeline 8.1, evd(hankel_gram) 34.4, krylov_ranked dense 46.8, krylov_ranked HankelOp 132.9.
At L = 128 (N = 1024): evd 1692, svd 1809, krylov_ranked dense 595, krylov_ranked HankelOp 530 (both saturated
once, r = 42).

## 3. Mismatches and likely cause
- FFT vs GEMM (P2): the spec's flop ratio L/8 ignores the speed gap.
  - ZGEMM runs near peak (~20+ GFlop/s, 1 core). The FFT path is 288 transforms of length ~4000 plus elementwise
    products and temporaries (n x b per antenna), i.e. memory bound.
  - Break-even lands at L ~ 80, not 16-32.
  - In K the FFT path grows with slope 1.32 (temporaries of n x 32 leave the cache: 20 MB at K = 40000), so the
    FFT/GEMM gap widens with K.
  - A blocked (overlap-save, FFT length ~2L) correlation would need ~K/L short FFTs instead of length-K ones: not
    tried (outside the spec).
- hankel_gram (P3): numpy elementwise passes (product, cumsum, differences) over M^2 (2L-1) (K+L) entries, against
  BLAS3 herk. The O(L) vs O(L^2) advantage only closes the gap at L ~ 128+.
- P4 at L = 64: r = 25 >= b - p = 22, so krylov_ranked saturates and runs twice. That costs it the L = 64 point
  (2.8x evd). At L = 128, evd is dominated by eigh (N^3 = 1e9) and krylov_ranked wins 3.2x.
- The evd pipeline is sublinear in K (0.84): its N^3 eigh is a fixed cost, and herk is BLAS3. That makes evd 63x
  faster than krylov_ranked HankelOp at K = 1e5.

## 4. Decisions taken without asking
- One interleaved timing group per size, holding all 11 callables (E2 + E3 + E4), so every ratio comes from the
  same run under the same load.
- kr_hankel's timing includes building HankelOp (the FFT of S): X is given as streams in this pipeline.
- krylov_ranked b = min(32, N // 3): at L = 8 (N = 64) three blocks of 32 do not fit, so b = 21 (r = 8 < 11: no
  saturation).
- The dense X^H U reference is methods' (U^H X)^H via DenseOp, i.e. Part 2's product.
- E1 compares the evd pipeline on hankel_gram with herk: angle tolerance 1e-6 in the test. evd's own sensitivity
  is ~eps kappa^2 (Part 2), and the measured value is 1.1e-8.
- No FFT cross-correlation Gram version (optional in the spec): hankel_gram already shows that the structured Gram
  does not pay at L <= 128.

## 5. Limitations, suspicious points, bugs in frozen code
- The HankelOp products are exact but SLOWER than dense GEMM below L ~ 80, and relatively slower as K grows: the
  structure does not help at the project's default size.
- The Krylov route still pays the K x m QRs (half_qr, Ritz), which the FFT does not touch. At L = 16 these alone
  are ~2/3 of krylov_ranked dense.
- Saturation at b = 32 hurts at L >= 64. A b chosen from the expected rank range would move the evd crossover from
  L ~ 89 toward ~64.
- No bug found in frozen code.

## 6. Tests
129 before, 134 after (+5 in tests/analysis/test_part3_fast.py), all pass.

## 7. Slide takeaway
Exact structure gives exact answers (errors ~1e-15, identical rank and detection), but FFT matvecs beat BLAS only
from L ~ 80. The structured Krylov route beats the evd pipeline only at N ~ 700+ (3x at N = 1024); at the default
size evd (8 ms) is 16x faster.

## Appendix: predictions as committed in 4c2fdc1 (before the run)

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

