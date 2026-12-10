# p3_01 cheap rank: step report

Status: PREDICTIONS ONLY (written and committed before any p3_01 experiment ran). Measured columns follow.

## Predictions (before the run)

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

## Measured

(pending)
