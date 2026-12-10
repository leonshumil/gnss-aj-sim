# p3_02 structure: step report

Status: PREDICTIONS ONLY (written before any p3_02 experiment ran). Measured columns follow.

## Layout (read from sim/build.py before predicting)
`X[m*L + l, k] = S[m, k + L - 1 - l]`, S = simulate()["S"] (M x (K + L - 1) antenna streams). Rows m*L .. m*L+L-1
are antenna m, tap l = 0 is the NEWEST sample. So X_m[l, k] depends on k - l only: X_m is TOEPLITZ as stored;
reversing its rows (l -> L-1-l) gives a Hankel block H_m[j, k] = s_m[k + j]. Every structural statement below
(and the FFT matvec of p3_03) is identical for both; p3_03 uses X_m[l, k] = s_m[k + L - 1 - l].

## Predictions (before the run)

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

## Measured

(pending)
