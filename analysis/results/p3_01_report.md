# p3_01 cheap rank: step report

CLEAN RERUN (p3_00 step 0): the first run had Chrome/Zoom open (absolute times 1.6-3x inflated); its cached
results and summary were deleted and E1-E3 rerun from the committed tree 10d2ce8 (stamp git_dirty = false;
load gate: every timing block ran at 1-min load <= 0.89, 3 waits in total, none flagged).
Predictions were committed in ea01b3f BEFORE any run (verbatim in the appendix).

## 1. Built
- `analysis/part3_rank.py`
  - `krylov_ranked(A, b=32, q=2, p=10, seed=0, fro2_value=None, check=False, **rule_opts) -> (r_hat, U, info)`:
    rank and U from one block Krylov run. When saturated, b doubles (capped at N // (q+1)) and the run is repeated.
    A is X or any operator with shape, dtype, matmat, rmatmat and fro2 (p3_03/p3_04 plug in here).
  - `krylov_ritz`: the Part 2 krylov half_qr basis rebuilt from the frozen helpers (find_U's info has no Ritz
    values). Returns the Ritz values theta, Q and Ub. U equals find_U(X, b-p, "krylov", half_qr=True)[:, :r] to 1e-12.
  - `noise_fixed_point`: sigma2 = (||X||_F^2 - sum_{i<=k} theta_i^2) / ((N-k) K). k = #theta above
    (1+margin) sqrt(sigma2 K) mp_edge, the same threshold and margin estimate_rank uses (gps_margin_db 3.42 dB).
  - `DenseOp`, `as_operator`, `fro2`, `orth_loss`, `rule_margin`.
  - Guard: sigma2 <= 0 raises FloatingPointError instead of returning a rank near N.
- `analysis/p3_01_cheap_rank.py`
  - E1 + E2 (rank agreement, sigma2, detection, residual, gps_loss) and E3 (timing).
  - Timing: interleaved repeats and a load-average gate.
  - `--replot`; produces figs p3_01_cost_vs_N and p3_01_rank_agreement, and results/p3_01_summary.json.
- `tests/analysis/test_part3_rank.py`: 8 tests.
  - Fixed point on a known spectrum.
  - theta <= sigma.
  - r_hat = estimate_rank and U = Part 2 krylov on seed 0.
  - Saturation doubling.
  - dtype.
  - Flat-bulk breakdown raises.
  - complex64 cancellation raises.
  - Operator input = dense.
- Theory: Ritz values interlace, theta_i <= sigma_i(X), so with the SAME sigma the Ritz count can only undercount
  estimate_rank, never overcount. Measured: max(theta_i - sigma_i) / sigma_1 <= 1.3e-15 on all 160 runs.

## 2. Predictions vs measured (20 seeds per case; times: median of 5 interleaved repeats, 1 thread)
| # | Prediction (before run) | Measured | |
|---|---|---|---|
| A1 | (a)2 TSQR svdvals(R) ~0.55x of svdvals(X) | 0.48x at default (0.33-0.55x over sizes) | OK |
| A2 | (a)3 eigvalsh ~0.2x of svdvals(X) | 0.14x at default (0.04-0.17x) | faster |
| A3 | (a)1-4 ranks identical | identical on 160/160 runs (8 cases x 20) | OK |
| P1 | r_hat = estimate_rank on >= 19/20; misses undercount by 1 | 20/20 in all 8 cases | OK |
| P2 | sigma2 within 1 % of sigma_hat | sigma2 / sigma_hat^2 - 1: -3.4 .. -0.06 % (median -2.3 % at K = 4000, -0.5 % at K = 20000) | MISS at K = 4000 |
| P2' | (mine) +1 .. +2 % (biased high) | biased LOW vs sigma_hat; vs the true noise power 1: -0.2 .. +2.9 % (median +0.5 %) | MISS (sign) |
| P3 | detection, residual within 0.1 dB of svd pipeline | detection identical seed by seed (160/160; rates 0.95 / 1.0); max abs dRes 0.003 dB; d gps_loss < 1e-4 dB | OK |
| P4 | 0 saturations | 0 in E1/E2 | OK |
| P4' | (mine) 1 saturation in E3 at N = 512 | r = 25 >= 22: saturated, rerun at b = 64 | OK |
| P5 | ~30 ms; ~0.4x of estimate_rank + krylov; ~1x svd pipeline | 50.2 ms (repeat 47.4); 0.62x (0.58x) of estimate_rank + krylov; 1.83x (1.70x) svd; 6.2x (5.8x) evd | MISS |
| P5' | (mine) 45-55 ms, 1.8-2x svd, ~0.65x | as predicted | OK |
| P6 | beats svd from N >= 256; evd crossover 256-512 or none | vs svd: 0.78x at N = 256 (crossover N ~ 209), 1.03x at 512 (saturated). vs evd: 1.97x at 256, 2.03x at 512: none up to 512 | OK (none) |
| P6' | (mine) svd crossover 200-250; evd none (saturation); ~400 for the first b = 32 run alone | crossover 209; first run alone at N = 512: 120 ms vs evd 183 ms, so it would cross evd near N ~ 400 | OK |
| P6'' | (mine) M vs L at N = 256 within 10 % | ratios 0.97-1.10 | OK |
| P6''' | (mine) all ~linear in K except svdvals; ratios constant | K slopes 4000 -> 40000: krylov_ranked 1.23, svd pipeline 1.46, svdvals 1.44, evd 0.84; krylov_ranked / svd 1.70 -> 0.91 -> 1.00 | MISS |
| P7 | undercounts concentrate at K = 20000 | no undercounts; K = 20000 has MORE headroom (weakest counted 1.4-1.7 dB above the threshold vs 0.3-0.9 dB at K = 4000) | MISS (no effect) |

Ritz convergence: relative error of theta at the weakest counted index <= 3.3e-6 (K = 4000), <= 1.3e-7
(K = 20000). orth_loss <= 4e-15. Fixed point: 4-7 iterations.

## 3. Mismatches and likely cause
- P2: sigma_hat (Part 1, median based) is itself biased HIGH by +1.0 .. +4.7 % against the true noise power (1 per
  entry). The Krylov sigma2 is closer to the truth (median +0.5 %: GPS power and jammer energy below the threshold,
  as predicted). At K = 20000 both biases shrink, and P2 holds.
  - Consequence: the Krylov threshold is 0.03-0.15 dB LOWER than estimate_rank's. The interlacing guarantee "never
    overcount" therefore does not strictly hold against estimate_rank: an overcount needs a singular value within
    0.15 dB below estimate_rank's threshold. The closest measured was 1.2 dB below (JNR 40), so 0 overcounts.
- P5: b = 32 instead of b = r + p = 21, and m = b (q+1) = 96 = 0.75 N.
  - The Ritz QR of K x 96 costs about half a TSQR of X, and the half_qr QRs scale with b^2.
  - The rank step is now free, but the U step costs about 1.6x Part 2's krylov.
- P6''': TSQR (svd pipeline) and svdvals are superlinear in K (slope ~1.45 from K = 4000 to 40000: X leaves the
  cache). krylov_ranked is closer to linear (1.23), so its ratio to svd falls from 1.7 to 1.0. herk/eigh (evd) is
  sublinear here (fixed eigh cost amortized).
- P7: the GPS margin keeps the GPS spikes 2.7-3.7 dB below the threshold at both K. The borderline components are
  jammer components, and they move AWAY from the threshold as K grows. The Ritz values converge to 1e-6 or better at
  q = 2, so convergence is not the limit.

## 4. Decisions taken without asking
- Ritz values: find_U's info has none, so krylov_ritz rebuilds the identical half_qr basis from the frozen helpers
  (import only). Test: same U as find_U to 1e-12.
- Timing
  - (a)2 and (a)3 are timed as full rank calls (source + estimate_rank(s=...)), comparable to estimate_rank(X).
  - A 7th timing (estimate_rank + krylov q=2, Part 2's 76 ms route) is added because P5 is a ratio to it.
  - Repeats are INTERLEAVED (all 7 callables per round, start rotated) rather than back-to-back
    (part2_cost.time_call), so background load hits all methods alike.
- sigma2 is compared as a variance (vs sigma_hat^2 at estimate_rank's own fixed point); the true noise power 1 is
  reported too.
- Saturation doubles b, capped at N // (q+1); saturation_resolved = False if capped (never happened).
- Added an orth_loss diagnostic (check=True, not timed) and the sigma2 <= 0 guard, both found while writing tests
  (section 5).
- The updated p3_01 spec asks for linear-operator input; implemented as a duck-typed interface (scipy
  LinearOperator works with fro2_value).
- The N = 128, K = 4000 point is measured twice (L and K sweeps): krylov_ranked / svd 1.83 vs 1.70 shows the
  reproducibility of a ratio.
- Unattended-run instruction: the specs were updated mid-step (p3_00 unattended rules, p3_01 operator input); they
  were committed (80f873c) and followed.

## 5. Limitations, suspicious points, bugs in frozen code
- Frozen methods._krylov (Part 2) has no breakdown handling.
  - If the Krylov space is invariant (exactly flat noise bulk, tested on a synthetic matrix), a new block is roundoff,
    _orth normalizes it, and Q loses orthonormality. The Ritz values then exceed sigma_1, so Part 2's U would be wrong.
  - It never happens with full-rank random noise (orth_loss <= 4e-15 on all runs). Not fixed (frozen).
- Part 1 sigma_hat is biased +1 .. +5 % at K = 4000 (section 3). Not a code bug: the median/MP-quantile estimator
  on Hankel-correlated data with GPS present.
- complex64: sigma2 = fro2 - sum theta^2 cancels.
  - Side check, 5 seeds: fine at 40 dB; at 60 dB sigma2 is off by -54 .. +84 % and the rank is off by 1 on 3/5
    seeds; from 80 dB sigma2 is 1e3-1e4 % off or negative (unguarded: rank 126).
  - It now raises. krylov_ranked is complex128-only at JNR >= 60 dB.
- Fixed b = 32: N = 512 (r = 25) saturates and pays a second run. The rank range must be known in advance.
- Absolute times match Part 2 again (svd 27.4 ms, evd 8.1 ms, estimate_rank 50 ms), but only ratios are claimed.

## 6. Tests
117 before, 125 after (+8 in tests/analysis/test_part3_rank.py), all pass.

## 7. Slide takeaway
One block Krylov run gives the same rank as estimate_rank (160/160) and the same detection at 0.6x the old fast
route, but at N = 128 it is still 1.8x svd and 6x evd and beats svd only from N ~ 210: the evd pipeline stays the bar.

## Appendix: predictions as committed in ea01b3f (before the run)

Spec predictions (p3_01_cheap_rank.md), verbatim in substance:

| # | Prediction |
|---|---|
| A1 | (a)2 TSQR R of X^H + svdvals(R): ~0.55x the time of (a)1 svdvals(X) |
| A2 | (a)3 eigvalsh(X X^H), s = sqrt(K max(lam, 0)): ~0.2x of (a)1 |
| A3 | (a)1-4 ranks identical on all seeds (float64, JNR <= 100 dB) |
| P1 | r_hat(krylov) = estimate_rank(X) on >= 19/20 seeds per case; any miss is an undercount by 1 |
| P2 | sigma2 within 1% of Part 1 sigma_hat |
| P3 | detection rate and residual within 0.1 dB of the svd pipeline |
| P4 | 0 saturations (r_true <= 14 < 22) |
| P5 | krylov_ranked ~30 ms at default (~0.4x of estimate_rank + krylov = 76 ms), ~1x the svd pipeline |
| P6 | beats the svd pipeline from N >= 256; vs evd pipeline: slower at N = 128, crossover N ~ 256-512 or "none up to 512" |
| P7 | undercounts concentrate at K = 20000 (Ritz values near the threshold not converged at q = 2) |

My own refinements, from the Part 2 cost data (p2_04_summary.json, krylov breakdown at b = 21, m = 63),
written before running:

| # | Refined prediction | Reason |
|---|---|---|
| P2' | sigma2 / sigma_hat^2 - 1 = +1% to +2% (sigma +0.5% to +1%): the 1% bound on sigma2 is borderline | fro2 = ||X||_F^2 holds the GPS power (-20 dB per entry = +1% of the noise) and the jammer power left below the threshold; the median-based sigma_hat ignores most of both. Effect on the threshold: < 0.05 dB, so no rank change from it |
| P5' | krylov_ranked ~45-55 ms at default: ~1.8-2x the svd pipeline, ~0.65x of estimate_rank + krylov | b = 32 instead of b = r + p = 21: matvecs x32/21 (12.7 -> 19 ms), half_qr QRs and the Ritz QR of K x m scale with m^2 (m = 96 vs 63: 4 + 7 -> 9 + 17 ms), B = Q^H X x96/63 (5 -> 8 ms). m = 96 is 0.75 N, so the Ritz QR alone costs about half a TSQR of X |
| P4' | 0 saturations in E1/E2, but 1 in E3 at N = 512 (L = 64): r ~ 25 >= b - p = 22, so b doubles to 64 and the run is repeated | p2_04 L sweep: r = 25 at N = 512 |
| P6' | vs svd pipeline: crossover N ~ 200-250 (wins at 256, ~0.8x). vs evd: slower at 128 (~6x) and 256 (~2x); at 512 the saturated rerun makes it slower than evd too, so "none up to 512" on the L sweep; the first b = 32 run alone would cross evd at N ~ 400 | p2_04 sweeps: evd 8 / 35 / 171 ms, krylov hqr b = 21 30 / 45 / 74 ms at N = 128 / 256 / 512 (M sweep) |
| P6'' | M vs L at N = 256: same time within ~10% (only N matters) | |
| P6''' | K sweep at N = 128: all methods ~linear in K except svdvals(X) (superlinear: p2_04 slope ~1.2 in K); ratios vs svd pipeline roughly constant | |
| P1' | P1 holds: 20/20 in every E1 and E2 case. P7 not observed (0 misses also at K = 20000) | the weakest counted jammer component sits >= ~1 dB above the threshold (p1 safe window) and q = 2 with b = 32 converges spikes that far above the edge to << 1% |
| P3' | detection identical seed by seed; residual and gps_loss equal to the svd pipeline to < 0.01 dB whenever the ranks agree | same span as Part 2 krylov q = 2 half_qr, which matched svd to < 0.1 dB |

