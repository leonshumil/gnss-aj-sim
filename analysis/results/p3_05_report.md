# p3_05 Whole-pipeline scaling: step report

Status: PREDICTIONS ONLY. These were written before any p3_05 experiment ran; the measured columns are added below.

## Predictions (before the run)

Spec predictions:

| # | Prediction |
|---|---|
| P1 | Slopes in L: P0 ~2; P1 ~2 (herk), rising to 3 at large N; P3 ~1; P4 ~0-0.3; P5 ~1 |
| P2 | Slopes in M: P0 and P1 ~2; P3 and P4 ~1 (HankelOp cost grows with M and there is no structure across antennas) |
| P3 | Slopes in K: all ~1; P0 above 1 once X no longer fits in L3 cache (Part 2 measured 1.28) |
| P4 | Crossovers: P4 beats P1 at L >= 64 (M = 8); P3 and P4 beat P0 from N ~ 256; nothing beats P1 at the default size |
| P5 | Detection: P0 = P1 = P4 within 0.01 at every gated size; P6 behaves as found in p3_04 |

My refinements (before the run). They are anchored on what p3_01 and p3_03 measured at the default size: svd ~27 ms, evd ~8 ms, krylov_ranked dense ~50 ms, krylov_ranked HankelOp ~16.5x evd. Breakeven points: krylov_ranked vs svd at N ~ 209; kr_hankel vs evd at L ~ 89.

| # | Refined prediction | Reason |
|---|---|---|
| S1' | L sweep (N = 128 to 1024): P0 slope 1.8-2.0; P1 1.8-2.2; P2 ~ P0 (estimate_rank does a full SVD); P3 1.0-1.5; P4 0.3-0.7; P5 1.0-1.5 | The wideband jammer's space-time rank grows with L (Slepian count), so the Krylov block saturates and doubles. The projection term N K r also grows with L and is common to every pipeline. Both push the Krylov slopes above the bare matvec exponents. |
| S2' | M sweep (N = 64 to 512): P0 and P1 1.6-2.0 (below 2 because overheads dominate at N = 64); P3 and P4 0.8-1.2; P5 1.5-2 (M^2 L K Gram term) | |
| S3' | K sweep (N = 128): P1, P3, P4, P5 at 0.9-1.1; P0 1.0-1.3 | Above K ~ 1e4, X (> 32 MB) no longer fits in L3 |
| X1' | The P4 vs P1 crossover sits at N ~ 700-1000, i.e. L ~ 90-128, later than the spec's L >= 64. P4 beats P1 only at L = 128. In the M and K sweeps P4 never beats P1. | p3_03 measured rank + U only and found breakeven at L ~ 89; the projection adds the same cost to both pipelines, which narrows the gap |
| X2' | P3 beats P0 from N ~ 200-260 in both the L and M sweeps; P4 beats P0 from N ~ 512 | p3_01 crossover was 209 |
| X3' | At the default size P1 is fastest. P6, if it is a column-sampling + evd variant, may tie or beat P1: sampling cuts the Gram cost by K_s / K, but the projection over the full K stays. Ordering at default: P1 <= P6 < P5 < P0 ~ P2 < P3 < P4. | |
| D1' | Detection: P0 = P1 = P4 within 0.01 at all gated sizes (same rank rule, and the U subspaces agree to ~1e-12 per p3_03). Wideband at the largest L (N = 1024, beta = 0.26) and the largest K both detect at >= 0.95. | |
| D2' | P6 detection stays within 0.01 of P0 at the default size. At the largest K, column sampling with an absolute K_s gives the same residual ~10 log10(r / K_s) (unchanged), so detection holds. At the largest L, N / K_s grows (beta = 1024 / K_s), the edge rises, and weak components drop, so detection may fall by more than 0.01. (P6 is chosen in p3_05 as column sampling + evd at the smallest K_s that was safe in all p3_04 scenarios: K_s = 2000; see Decisions.) | |
| M1' | No size is skipped: the largest X is 512 MB (K = 2.5e5) against a cap of ~2.6 GB (1/4 of ~10.6 GB available) | |

## Measured

(pending)
