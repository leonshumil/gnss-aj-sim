# p3_05 Whole-pipeline scaling: step report

Status: DONE.
- Raw run: clean commit e2f6ad9, 59 min (19:36-20:35 UTC).
- Figures and summary regenerated with `--replot` at clean a5e10e1 (that commit changed plot labels only).
- No size skipped. The largest X is 512 MB, against a cap of 2.6 GB.
- Load gate: 1-3 waits at some sizes; nothing flagged; load1 max 1.00.

Timed quantity: rank + U + projection of the full X (Y = X - U U^H X), so the Part 2 numbers (rank + U only) are not directly comparable. All claims are ratios to P1 (Part 2 evd) measured in the same run.

## 1. Built

- `analysis/p3_05_scaling.py`:
  - 7 pipelines P0-P6, each returning the projected Y.
  - Sweeps:
    - L in {16, 32, 64, 128} at M = 8.
    - M in {4, 8, 16, 32} at L = 16 (K = 4000).
    - K in {2e3, 4e3, 1e4, 4e4, 1e5, 2.5e5} at M = 8, L = 16.
  - Memory cap from /proc/meminfo.
  - Timing: 3 seeds x (warm-up + 5 interleaved repeats, p3_01 `time_interleaved`), load gate before each seed.
  - Log-log slope fits; crossovers (Part 2 `crossover`).
  - 20-seed detection gate.
  - `--replot`; figures `p3_05_time_vs_L` / `_vs_M` / `_vs_K`; `results/p3_05_summary.json`.
- Pipelines:
  - P0: `find_U_ranked` svd.
  - P1: `find_U_ranked` evd.
  - P2: `estimate_rank` + `find_U` krylov (p = 10, q = 2, half_qr).
  - P3: `krylov_ranked(X)`.
  - P4: `krylov_ranked(HankelOp(S, L))`, including building the operator from the streams.
  - P5: `evd_ranked_gram(hankel_gram(S, L))`.
  - P6: 2000 uniformly sampled columns + evd pipeline (U), then the full X projected.
  - Krylov block size b = min(32, N // 3).
- No new library code, so no new tests.

## 2. Predictions vs measured

Times in ms (median of 3 seeds, each the median of 5 interleaved repeats). Ratio to P1 in brackets.

| size | N | P0 svd | P1 evd | P2 er+kr | P3 kr dense | P4 kr Hankel | P5 evd Gram | P6 cols+evd |
|---|---|---|---|---|---|---|---|---|
| L = 16 | 128 | 31.0 (2.41) | 12.9 | 78.6 (6.1) | 50.7 (3.94) | 130.1 (10.1) | 42.9 (3.33) | 14.3 (1.11) |
| L = 32 | 256 | 92.9 (2.05) | 45.4 | 279.7 (6.2) | 78.3 (1.72) | 141.3 (3.11) | 93.5 (2.06) | 41.2 (0.91) |
| L = 64 | 512 | 360.4 (1.78) | 203.0 | 804.3 (4.0) | 377.4 (1.86) | 525.1 (2.59) | 269.2 (1.33) | 176.0 (0.87) |
| L = 128 | 1024 | 1759 (1.20) | 1467 | 2368 (1.6) | **649 (0.44)** | **581 (0.40)** | 1508 (1.03) | 1351 (0.92) |
| M = 4 | 64 | 9.3 (2.12) | 4.4 | 43.6 (9.9) | 25.5 (5.81) | 55.5 (12.6) | 13.7 (3.12) | 5.0 (1.14) |
| M = 16 | 256 | 94.9 (2.13) | 44.5 | 265.8 (6.0) | 78.3 (1.76) | 216.9 (4.87) | 202.8 (4.55) | 40.7 (0.91) |
| M = 32 | 512 | 344.6 (1.83) | 188.1 | 732.2 (3.9) | **133.0 (0.71)** | 407.6 (2.17) | 798.3 (4.24) | 165.5 (0.88) |
| K = 2e3 | 128 | 16.8 (2.40) | 7.0 | 36.0 (5.1) | 24.8 (3.53) | 57.2 (8.16) | 20.8 (2.97) | 8.4 (1.20) |
| K = 1e4 | 128 | 130.6 (4.45) | 29.4 | 364.0 (12.4) | 153.3 (5.22) | 425.3 (14.5) | 119.6 (4.07) | **21.7 (0.74)** |
| K = 4e4 | 128 | 861.7 (7.91) | 108.9 | 1907 (17.5) | 860.7 (7.90) | 2967 (27.2) | 518.8 (4.76) | **61.2 (0.56)** |
| K = 1e5 | 128 | 2362 (8.96) | 263.6 | 5127 (19.4) | 2480 (9.41) | 8719 (33.1) | 1286 (4.88) | **136.0 (0.52)** |
| K = 2.5e5 | 128 | 6130 (9.29) | 660.1 | 13097 (19.8) | 6590 (9.98) | 31388 (47.6) | 3338 (5.06) | **330.2 (0.50)** |

The default size (N = 128, K = 4000) was measured three times, once per sweep. P1 = 12.9 / 12.9 / 12.7 ms, and P6 / P1 = 1.11 / 0.97 / 0.96.

Fitted log-log slopes:

| sweep | P0 | P1 | P2 | P3 | P4 | P5 | P6 |
|---|---|---|---|---|---|---|---|
| L (N = 128-1024) | 1.94 | 2.27 | 1.63 | 1.33 | 0.84 | 1.69 | 2.18 |
| M (N = 64-512) | 1.72 | 1.81 | 1.39 | 0.77 | 0.93 | 1.99 | 1.68 |
| K (2e3-2.5e5) | 1.26 | 0.94 | 1.24 | 1.18 | 1.32 | 1.06 | 0.76 |

Crossovers (log-log interpolation; "from the first size" means faster at every size):

| sweep | P4 = P1 | P3 = P1 | P6 = P1 | P3 = P0 | P4 = P0 |
|---|---|---|---|---|---|
| L | N ~ 727 (L ~ 91) | N ~ 691 | N ~ 183 | N ~ 214 | N ~ 610 |
| M | none | N ~ 393 (M ~ 25) | N ~ 114 | N ~ 209 | none |
| K | none | none | K ~ 3500 | K ~ 39600 | none |

Detection gate (20 seeds; P0, P1 and P4 agree seed by seed at every size):

| size | scenario | P0 | P1 | P4 | P6 |
|---|---|---|---|---|---|
| M = 8, L = 16, K = 4000 | default | 0.95 | 0.95 | 0.95 | 0.95 |
| M = 8, L = 16, K = 4000 | wideband | 1.00 | 1.00 | 1.00 | 0.95 (seed 14) |
| M = 8, L = 128, K = 4000 | wideband | 1.00 | 1.00 | 1.00 | 0.95 (seed 12) |
| M = 32, L = 16, K = 4000 | wideband | 1.00 | 1.00 | 1.00 | 1.00 |
| M = 8, L = 16, K = 250000 | wideband | 0.90 | 0.90 | 0.90 | 0.90 (same seeds 11, 14 for all four) |

| # | Prediction (before the run) | Measured | Verdict |
|---|---|---|---|
| P1 | L slopes: P0 ~2; P1 ~2, then 3 at large N; P3 ~1; P4 ~0-0.3; P5 ~1 | P0 1.94; P1 2.27 (local 64 -> 128: 2.85); P3 1.33; P4 0.84 (local 0.12 / 1.89 / 0.15, the middle step is the saturation rerun); P5 1.69 | P0, P1, P3 OK; P4 and P5 MISS |
| P2 | M slopes: P0, P1 ~2; P3, P4 ~1 | 1.72, 1.81; 0.77, 0.93 | OK |
| P3 | K slopes all ~1; P0 above 1 | P0 1.26, P1 0.94, P3 1.18, P4 1.32, P5 1.06, P6 0.76 | P0 OK; P4 above 1 (MISS) |
| P4 | P4 beats P1 at L >= 64; P3 and P4 beat P0 from N ~ 256; nothing beats P1 at default | P4 beats P1 only at L = 128 (crossover N ~ 727); P3 beats P0 from N ~ 210, P4 from N ~ 610 (L sweep only); at default P6 ties P1 (0.96-1.11), everything else is 2.4-10x slower | partly |
| P5 | P0 = P1 = P4 within 0.01 at every gated size; P6 as in p3_04 | P0 = P1 = P4 seed by seed at all 5 gated sizes; P6 loses one borderline seed at 2 of 5 sizes | OK |
| S1' | L: P0 1.8-2.0, P1 1.8-2.2, P2 ~ P0, P3 1.0-1.5, P4 0.3-0.7, P5 1.0-1.5 | 1.94 / 2.27 / 1.63 / 1.33 / 0.84 / 1.69 | P0 and P3 OK; P1 slightly high; P2, P4 and P5 MISS |
| S2' | M: P0, P1 1.6-2.0; P3, P4 0.8-1.2; P5 1.5-2 | 1.72, 1.81; 0.77, 0.93; 1.99 | OK |
| S3' | K: P1, P3, P4, P5 at 0.9-1.1; P0 1.0-1.3 | 0.94, 1.18, 1.32, 1.06; 1.26 | P3 and P4 MISS (above 1.1) |
| X1' | P4 = P1 at N ~ 700-1000 (L ~ 90-128); P4 never beats P1 in the M and K sweeps | N ~ 727; never in M or K | OK |
| X2' | P3 beats P0 from N ~ 200-260; P4 from N ~ 512 | 214 (L), 209 (M); P4 610 (L), never (M) | OK, except P4 in M |
| X3' | default: P1 fastest, P6 may tie; order P1 <= P6 < P5 < P0 ~ P2 < P3 < P4 | P1 12.9 <= P6 12.2-14.3 < P0 31 < P5 43 < P3 51 < P2 79 < P4 130 | P1 and P6 OK; middle order differs (P0 < P5, P3 < P2) |
| D1' | P0 = P1 = P4 at all gated sizes; wideband >= 0.95 at the largest L and K | agree everywhere; largest L 1.00; largest K 0.90 (the same 2 seeds for all) | OK, except 0.90 at K = 2.5e5 |
| D2' | P6 within 0.01 at default; holds at the largest K; may drop at the largest L | default: 0.95 = P0; default-size wideband: 0.95 vs 1.00 (one seed); largest K: = P0; largest L: one seed (beta = 0.51) | as predicted, plus one borderline seed at the default size |
| M1' | no size skipped | none skipped | OK |

## 3. Mismatches

- **P4 slope in L is 0.84, not ~0.** At L = 64 (r = 25 >= b - p = 22) krylov_ranked saturates and runs twice. That is the 1.89 local slope between L = 32 and 64. Without it, P4 is flat in L (0.12 and 0.15). A b chosen from the expected rank (p3_01/p3_03 limitation) would likely move the P4 = P1 crossover to about N ~ 500 (estimate from the unsaturated local slopes, not measured).
- **P4 slope in K is 1.32, the worst of all**: 47x evd at K = 2.5e5. Length-K FFTs and n x b temporaries leave the cache, and the K x m QRs (half_qr, Ritz) are untouched by the FFT. p3_03 saw the same (FFT path slope 1.32). The FFT route only pays in L, never in K.
- **P5 slope in L is 1.69** (predicted ~1): the N^3 eigh and the (2L-1)-lag Gram both grow. In M it is 1.99, the M^2 Gram, as predicted.
- **P2 L slope is 1.63, below P0** (predicted ~ P0): Part 2's krylov has a fixed ~7 ms small step and estimate_rank's svdvals dominate at small N. At large N its slope approaches P0's.
- **P3 overtakes evd in the M sweep (N ~ 393, 0.71x at M = 32) but not at N = 512 in the L sweep (1.86x).** In M the jammer rank stays ~10, so there is no saturation. In L the wideband rank grows with L (Slepian count), forcing the rerun at L = 64. Rank growth, not N, decides when Krylov wins.
- **The default-size ordering differs**: hankel_gram (P5) is slower than svd at N = 128 (p3_03: numpy passes vs BLAS3).
- **Detection 0.90 at K = 2.5e5** for all four pipelines, on the same seeds (11, 14). It is a property of those streams at that K, not of a method: every K draws its own streams from the seed.

## 4. Decisions taken without asking

1. **P6 = column sampling + evd at K_s = 2000 (A_evd_2000), not p3_04's `best_variant` B2_4000_3.**
   - p3_04's selector ranked only the timed candidates. Column sampling at K_s = 250 and 1000 failed "within 0.01" by one wideband seed, which left B2 (193 ms, i.e. HankelOp + ACA + Krylov: strictly slower than P4).
   - Column sampling + evd at any K_s <= K costs at most the evd pipeline, and p3_04 graded detection at every K_s. The smallest K_s safe in all three scenarios is 2000 (det_evd 0.95 / 1.00 / 1.00 vs svd 0.95 / 1.00 / 1.00).
   - So A_evd_2000 is the fastest variant that kept detection: the spec's "best p3_04 variant". The selection is recorded in the JSON (`p6_selection`).
2. **P6 keeps an absolute K_s = 2000 at every size.**
   - beta = N / K_s grows to 0.51 at N = 1024.
   - At K = 2000, K_s = K, so P6 is evd on all columns plus a column copy (1.20x P1).
   - The sample is drawn with a fixed rng(K_s) for every seed (as in p3_04's timing). p3_04's accuracy run drew one per seed, which is why seed 14 (peak ratio 19.9 vs threshold 20; 20.4 with p3_04's draw) flips.
3. **Krylov block size b = min(32, N // 3)** (as p3_03).
   - P4's time includes building HankelOp from the streams.
   - P2 is Part 2's fast route exactly: estimate_rank, then find_U krylov with p = 10, q = 2, half_qr.
4. **Detection gate.** The spec's wideband gate at the default size and at the largest size of each axis, plus the default scenario at the default size. The rate is the mean over 20 seeds of `metrics.detect` on row 0 of Y.
5. **Crossovers.** I used Part 2's `crossover`. It returns the first size when the fast pipeline is already faster there, so P6 = P0 at 128 / 64 / 2000 means "faster at every size"; I label it that way.
6. **Runtime.** The full grid ran in 59 min, within the ~1 h budget. The K = 2.5e5 timing plus its 20-seed gate took about half of that. Nothing was shrunk.
7. **Figures.** One plot-only change after the raw run (P6's legend names the variant; the P3 = P1 crossover is marked too), committed in a5e10e1 and regenerated with `--replot`.

## 5. Limitations / bugs in frozen code

- No bug found in frozen code. Part 2's `crossover` is not a bug, but its "first size" return value reads like a crossover; see decision 5.
- **Timing statistics.** 3 seeds x 5 repeats per size. The default point measured three times varies by up to 12% for P6 / P1 (0.96-1.11), so the default-size tie is a tie, not a win.
- **P6 detection.** The "within 0.01" rule at 20 seeds is one seed, and both P6 misses are borderline seeds (peak ratio within ~1% of the threshold). 20 seeds cannot separate P6 from P0 at the default size; more seeds would.
- **P6 projection.** Column sampling cuts only the rank + U part. The projection over all K columns (N K r) is still paid, and at K = 2.5e5 it is most of P6's 330 ms.
- **Wideband rank growth makes the fixed-b Krylov rerun.** This is the main reason P4 does not cross evd at L = 64.

## 6. Tests

138 before, 138 after (no new library code). Full suite: 138 passed in 70 s.

## 7. Slide takeaway

Part 3 wins by scaling, not at the default size, and both wins keep detection.
- At large K, column sampling halves the whole pipeline: 0.50x evd at K = 250k, slope 0.76.
- At large N, the structured Krylov route is 0.40x evd at N = 1024. Its detection is identical to svd seed by seed; column sampling's is within one borderline seed.
- At N = 128, K = 4000, Part 2's evd is still the fastest.

## Appendix: predictions as committed before the run (2d07932)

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

