# p3_01: cheap rank (read p3_00 first)

## Why
The fast route loses because the rank step (`estimate_rank(X)`, svdvals on X, 50 ms) costs more than krylov (27 ms).
Faster matvecs (p3_03/p3_04) change nothing until rank is cheap. Here: get rank AND U from one krylov run.

## (a) Rank sources we already have: measure, ~no new code
Compare rank and time of 4 ways to get the spectrum that `estimate_rank(s=...)` needs:
1. `svdvals(X)` (current, 50 ms); 2. TSQR: R of X^H, then svdvals(R) (N x N);
3. `eigvalsh(X X^H)`, s = sqrt(max(lam,0)); 4. full pipelines `find_U_ranked` (svd, evd), where rank is a by-product.
Prediction: 2 costs ~= the svd method (~0.55x of 1, NOT 0.5x svd; the handoff table was wrong there);
3 ~= 0.2x of 1; rank identical to 1 on all seeds (float64, JNR <= 100 dB).

## (b) Rank + U from one block Krylov run (the new part)
New file `analysis/part3_rank.py`, function `krylov_ranked(X, b=32, q=2, **rule_opts) -> (r_hat, U, info)`:
1. One block Krylov run with block size b (r unknown: b = r_max + p, default 32). Reuse Part 2 krylov
   (call `find_U` with r = b - p if `info` exposes Ritz values; else a thin wrapper importing `half_qr`;
   do not edit methods.py). Get Ritz values theta_1 >= ... >= theta_b and Ritz vectors.
2. Noise level without a full SVD: fro2 = ||X||_F^2 (one O(NK) pass). Fixed point, start k=0:
   sigma2 = (fro2 - sum_{i<=k} theta_i^2) / ((N - k) * K); k = #theta above edge(sigma2) + GPS margin; repeat
   until k stable (expect 2-3 iterations). Edge and margin: reuse the SAME functions estimate_rank uses
   (read it first; same units, same defaults gps_snr_max_db=-15, buffer 0.5 dB).
3. r_hat = k; U = first r_hat Ritz vectors. If r_hat >= b - p: flag `saturated`, double b, rerun (count these).

Theory to state in the report: Ritz values satisfy theta_i <= sigma_i (interlacing), so errors are ONE-SIDED:
the Ritz rank can undercount, never overcount (given an accurate sigma2).

## Experiments
- E1 agreement: default + wideband, K=4000 and K=20000, 20 seeds each: r_hat(krylov) vs estimate_rank(X) vs r_true;
  sigma2 vs Part 1 `sigma_hat`; saturation count; detection rate, residual_jnr_db, gps_loss_db vs svd pipeline.
- E2 JNR: default, JNR 40/60/80/100 dB, 20 seeds: rank agreement for (a)1-3 and (b).
- E3 cost: K=4000, N = 128, 256, 512 (vary L, then M once at N=256 to check it does not matter);
  time of: estimate_rank(X), (a)2, (a)3, evd pipeline, svd pipeline, krylov_ranked. Single thread. Also K = 1e4, 4e4
  at N=128.

## Predictions (write measured next to each)
| # | Prediction |
|---|---|
| P1 | r_hat(krylov) = estimate_rank(X) on >= 19/20 seeds per case; any miss is an undercount by 1 |
| P2 | sigma2 within 1% of Part 1 sigma_hat |
| P3 | Detection rate and residual within 0.1 dB of the svd pipeline (same as Part 2 krylov q=2) |
| P4 | 0 saturations (r_true <= 14 < 22) |
| P5 | krylov_ranked ~30 ms at default (~0.4x of estimate_rank + krylov = 76 ms), about 1x the svd pipeline |
| P6 | krylov_ranked beats svd pipeline from N >= 256; vs evd pipeline (8 ms): still slower at N=128, crossover N ~ 256-512 (flops: 6 passes x b=32 ~ 192 vs N); state the measured crossover or "none up to 512" |
| P7 | Borderline risk: at K=20000 the GPS spikes sit near the threshold; Ritz values there may not converge at q=2 -> undercounts concentrate there |

## Outputs
`analysis/part3_rank.py`, `analysis/p3_01_cheap_rank.py` (--replot), `tests/analysis/test_part3_rank.py`
(sigma2 fixed point on a synthetic matrix with known spectrum; theta <= sigma; r_hat = estimate_rank on seed 0),
`analysis/figs/p3_01_cost_vs_N.{png,pdf}` (log-log, all 6 timings), `analysis/figs/p3_01_rank_agreement.{png,pdf}`,
`analysis/results/p3_01_summary.json`. Report per p3_00, commit, push, continue with p3_02.
`krylov_ranked` must also accept a linear operator (matvec/rmatvec on blocks + fro2) so p3_03/p3_04 can plug in
fast matvecs without changing it.
