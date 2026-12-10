# p3_02 structure: step report

Run from the committed tree 477df85 (stamp git_dirty = false). 20 seeds x every block of each type, K = 4000.
Predictions committed in c760e84 before the run (verbatim in the appendix). No timing in this step.

## Layout (p3_03 depends on it)
- `X[m*L + l, k] = S[m, k + L - 1 - l]`, S = simulate()["S"] (M x (K + L - 1)). Rows m*L .. m*L + L - 1 are
  antenna m; tap l = 0 is the NEWEST sample.
- Each antenna block X_m is therefore TOEPLITZ as stored (X_m[l, k] depends on k - l). Reversing its rows gives the
  Hankel block H_m[j, k] = s_m[k + j].
- Checked numerically on seed 0, 3 scenarios, X and XJ: the rebuild from S[m] is exact, and Toeplitz deviation = 0.0
  (bit exact, <= 1e-14 required).

## 1. Built
- `analysis/part3_structure.py`
  - Layout: `antenna_block`, `tap_block`, `toeplitz_block`, `layout_error`, `is_toeplitz_error`.
  - `blocks(X, M, L, kind, Kb)` for B1-B5; `block_shape`, `chunks`.
  - `mp_level` (block noise level sigma (sqrt(rows) + sqrt(cols))), `machine_rank`, `ranks_vs_tol`, `storage_ratio`.
- `analysis/p3_02_structure.py`
  - 3 scenarios (default, wideband, narrowband) x 20 seeds x every block (B1: 8, B2: 120 / 24, B3: 16, B4: 15 / 3,
    B5: 28 pairs), X and XJ.
  - B5 noise level from jammer-off runs.
  - Wideband L sweep (8 / 16 / 32).
  - `--replot`; fig p3_02_rank_vs_tol, results/p3_02_summary.json (table: block -> rank at 0 / +3 dB -> storage
    ratio -> matvec gain).
- `tests/analysis/test_part3_structure.py`: 4 tests.
  - Layout vs build_X.
  - Simulated blocks are Toeplitz.
  - Block shapes and B5 = the block of X X^H / K.
  - Rank vs tolerance on a known spectrum.

## Results: rank (median over seeds x blocks) at the noise tolerance; full = min(rows, cols)
| block | size | default X 0 / +3 dB | wideband X 0 / +3 | narrowband X 0 / +3 | XJ 0 dB (def / wide / narrow) | matvec gain at 0 dB (def / wide / narrow) |
|---|---|---|---|---|---|---|
| B1 | 16 x 4000 | 10 / 9 | 10 / 9 | 1 / 1 | 9 / 9 / 1 | 1.6 / 1.6 / 15.9 |
| B2 | 16 x 256 | 9 / 9 | 9 / 9 | 1 / 1 | 9 / 9 / 1 | 1.7 / 1.7 / 15.1 |
| B2 | 16 x 1024 | 10 / 9 | 10 / 9 | 1 / 1 | 9 / 9 / 1 | 1.6 / 1.6 / 15.8 |
| B3 | 8 x 4000 | 3 / 3 | 3 / 2 | 2 / 1 | 3 / 2 / 1 | 2.7 / 2.7 / 4.0 |
| B4 | 128 x 256 | 11 / 10 | 10 / 9 | 1 / 1 | 10 / 9 / 1 | 7.8 / 8.5 / 85 |
| B4 | 128 x 1024 | 11 / 10 | 10 / 10 | 2 / 1 | 11 / 10 / 1 | 10.3 / 11.4 / 57 |
| B5 | 16 x 16 | 10 / 10 | 10 / 10 | 1 / 1 | 10 / 10 / 1 | 0.8 / 0.8 / 8.0 |

Below the noise level, from X: B1, B2 (1024) and B3 are full rank at -3 dB. B2 (256) is 15 [11-16] at -3 dB.
- B4 (256): 39 at -3 dB, 108 at -10 dB.
- B4 (1024): 74 at -3 dB, full at -10 dB.
- B5 (level = jammer-off top singular value 0.117 sigma^2, theory 2 sqrt(L/K) = 0.126): 11 [10-13] at -3 dB,
  14 at -10 dB, 16 at -20 dB.

## 2. Predictions vs measured
| # | Prediction (before run) | Measured | |
|---|---|---|---|
| P1 | B1-B4 from X full rank at machine tol and tau <= -3 dB | full at machine and -20 dB everywhere; at -3 dB full for B1, B2-1024, B3, but B2-256 15 / 16, B4-256 39 / 128, B4-1024 74 / 128 | MISS (B2-256, B4) |
| P1' | (mine) as measured: B2-256 L-2..L, B4-1024 70-90 %, B4-256 40-60 % at -3 dB; B4-256 not full at -10 dB | B2-256 15 OK; B4-1024 58 %, B4-256 30 % (lower than predicted); B4-256 108 / 128 at -10 dB OK | partly |
| P2 | B1 XJ ~ Slepian 6 / 9 / 14 (L = 8 / 16 / 32) + 1 per narrowband | 6 / 9 / 14 exactly; narrowband alone 1; default 9, NOT 9 + 1 | OK, except the "+1" |
| P2' | (mine) wideband 9-10, default 10-11, L = 8: 6-7, L = 32: 13-15 | 9, 9, 6, 14 | default MISS |
| P3 | B1/B2 X at +3 dB <= XJ rank; weak Slepian drop first, more for small K_b | X at +3 = XJ rank (9) for B1 and both tiles; tiles drop 1 more only at +10 dB (B2-256: 8) | OK (weak effect) |
| P3' | (mine) 1-2 below the XJ rank at +3 dB, tiles more | 0 below | MISS |
| P4 | B3 ~ number of jammers; B4 ~ r at 1024, below r at 256 | B3: default 3, wideband 2, narrowband 1-2 (not 2 / 1 / 1); B4: r (10-11) at BOTH 1024 and 256 at 0 dB | MISS (B3, B4-256) |
| P4' | (mine) B3 2 / 1 / 1; B4-1024 r-2..r, B4-256 r-4..r-2 | as above | MISS |
| P5 | B5 at 0 dB ~ XJ block rank; the only block genuinely low rank well below the noise floor | B5 X rank 10 = B5 XJ rank 10 (= B1 XJ + 1). B5's level is 19 dB below the per-sample noise power, and it stays at 11 / 16 at -3 dB where B1 is full: low rank below the floor, as predicted. But 10 / 16 > L/2, so storage gain 0.8 < 1 | OK (rank), no gain |
| P5' | (mine) B5 ~ B1 XJ + 1-3 (12-15 of 16); no gain; narrowband 1 | 10 (= +1), gain 0.8, narrowband 1 | OK |
| P6 | best gain at noise tol: B1 narrowband ~L, wideband ~L/9 (< 2x) | B1 narrowband 15.9x, wideband 1.6x | OK |
| P6' | (mine) default ~1.4x, B3 ~4x, B4 < 1.1x | default 1.6x, B3 2.7-4x, B4 7.8-11x (wide/default), 57-85x (narrowband) | MISS (B4) |

## 3. Mismatches and likely cause
- B4 is low rank at the noise level (P1, P4, P6'). I mixed up the two tolerances. Of course X[:, chunk] has rank ~r
  at ITS noise edge: that is exactly what the rank rule and randomized SVD rely on. Its gain 8-11x is the gain of
  storing (U, U^H X_chunk) instead of X_chunk, and the price is throwing away all the noise, i.e. the p3_04
  question. Below the edge, B4's large MP bulk spread (beta = 0.5 at K_b = 256) makes it lose rank faster than I
  estimated (30 % vs 40-60 % at -3 dB).
- B3 (spatial) has rank 2 for the single wideband jammer. Array delays (~2.5 ns across 8 elements) times B = 1 MHz
  give a second spatial component of relative amplitude ~pi B tau ~ 0.008 (-42 dB), and at JNR 60 dB that is still
  ~18 dB above the noise. Default: 2 + 1 = 3. "Narrowband in space" fails at 60 dB.
- The default per-antenna rank is 9, not 10. The narrowband tone (+0.2 MHz) lies inside the wideband band
  (-0.5 .. +0.5 MHz), so per antenna it adds no new temporal direction. The space-time rank (11) separates the two
  jammers only through their angles. In B1/B2 the default and wideband curves therefore coincide exactly (figure:
  black hidden under green).
- P3' 1-2 below: the weakest wideband Slepian component of the per-antenna block sits well above +3 dB (it is a
  single-antenna 60 dB jammer); the weak components that the Part 1 safe window talks about live in the SPACE-TIME
  matrix, not in a single antenna block.

## 4. Decisions taken without asking
- Added a narrowband-only scenario (gap_scenarios()["narrow"]) because P6 is about the narrowband case.
- Statistics are over seeds x ALL blocks of a type (all antennas, all full tiles, all taps, all 28 antenna pairs); a
  remainder chunk narrower than K_b is dropped (4000 = 3 x 1024 + 928, 15 x 256 + 160).
- sigma = 1 known (unit noise) for the B1-B4 levels, not estimated.
- B5 level = median top singular value of the jammer-off off-diagonal blocks (same seeds), 0.117, vs theory
  2 sqrt(L/K) = 0.126.
- Machine rank = numpy's rule s > s_1 max(rows, cols) eps.
- The spec calls X_m Hankel; it is Toeplitz as stored (row-reversed Hankel). Documented, both names used.

## 5. Limitations, suspicious points, bugs in frozen code
- XJ is full rank at machine tolerance for the wideband jammer (Slepian tail), so "rank of the jammer" only exists
  relative to a tolerance.
- Storage ratio and gain use the median rank and ignore the cost of building the factorization (p3_04).
- B4 gains are the randomized-SVD premise, not a new structure. The only structures that are new to Part 3 are the
  exact Toeplitz structure (p3_03, no approximation) and per-antenna low rank for narrowband jammers.
- No bug found in frozen code.

## 6. Tests
125 before, 129 after (+4 in tests/analysis/test_part3_structure.py), all pass.

## 7. Slide takeaway
No block of X is low rank below its noise level (noise is full rank). At the noise level, a per-antenna block has
rank 9 of 16 for a 1 MHz jammer (1.6x) and 1 for a tone (16x): ACA on antenna tiles can only pay for narrowband
jammers.

## Appendix: predictions as committed in c760e84 (before the run)

Spec predictions:

| # | Prediction |
|---|---|
| P1 | B1-B4 from X: full rank at machine tolerance and at tau <= -3 dB |
| P2 | B1 from XJ: rank ~ Slepian count per wideband jammer (6/9/14 for L = 8/16/32 at 1 MHz) + 1 per narrowband jammer, capped at L |
| P3 | B1/B2 from X at tau = +3 dB: rank <= the XJ rank; weak Slepian components drop first, more for small K_b |
| P4 | B3: rank ~ number of jammers; B4: rank ~ r for K_b = 1024, below r at K_b = 256 |
| P5 | B5 at tau = 0 dB of its fluctuation level: rank ~ XJ block rank; the only block genuinely low rank well below the noise floor |
| P6 | Best matvec gain at noise tolerance: B1 narrowband ~L (k = 1), wideband ~L/9 at L = 16 (< 2x) |

My refinements (MP bulk of each noise block: singular values in sigma (sqrt(cols) -/+ sqrt(rows)), the level is the
upper edge sigma (sqrt(rows) + sqrt(cols)); -3 dB = 0.708 x level):

| # | Refined prediction | Reason |
|---|---|---|
| P1' | Full rank at machine tolerance everywhere, and at -10 / -20 dB everywhere except B4 K_b = 256 at -10 dB. At -3 dB full rank only for B1, B3, B2 (K_b = 1024); NOT for B2 K_b = 256 (rank ~ L - 2 .. L) and NOT for B4 (K_b = 1024: ~70-90 % of N; K_b = 256: ~40-60 % of N) | lower MP edge 1 - sqrt(rows/cols) vs 0.708 (1 + sqrt(rows/cols)): B4 256: 0.29 vs 1.21, B4 1024: 0.65 vs 0.96, B2 256: 0.75 vs 0.88, B2 1024: 0.875 vs 0.80 |
| P2' | B1 XJ at tau = 0: wideband 9-10, default 10-11 (= r_true of p3_01: the one-direction wideband jammer has the same temporal rank at every antenna), narrowband 1. L sweep (wideband): L = 8: 6-7, L = 32: 13-15 | |
| P3' | B1 X at +3 dB: 1-2 below the XJ rank at tau = 0; B2 K_b = 1024 one more below, K_b = 256 2-4 below | weakest jammer component ~1.7 dB above the edge at K = 4000 (Part 1) |
| P4' | B3: 2 (default), 1 (wideband), 1 (narrowband) at tau = 0 and +3 dB (array delays << 1 / B). B4 at tau = 0: K_b = 1024 r - 2 .. r, K_b = 256 r - 4 .. r - 2 | |
| P5' | B5 is NOT much lower rank than B1: at tau = 0 of its fluctuation level (~2 sigma^2 sqrt(L / K) = 0.13 sigma^2) the 60 dB jammer shows Slepian components down to ~1e-7 of its power, so B5 rank ~ B1 XJ rank + 1-3 (12-15 of 16 for default/wideband); storage 2k/L > 1: no gain. Narrowband: 1 | |
| P6' | Gains at tau = 0 (B1 from X): narrowband ~L (15x at L = 16), wideband ~1.6x, default ~1.4x; tiles (B2) lower; B4 < 1.1x; B3 ~4x (2 of 8) but only for the spatial direction | |

