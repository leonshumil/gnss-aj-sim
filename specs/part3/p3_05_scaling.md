# p3_05: whole-pipeline scaling (read p3_00 first; uses p3_01, p3_03, p3_04)

## Why
Brick: "better complexity scaling with problem size". One figure that answers it: time of the WHOLE pipeline
(rank + U + projection) vs size, for the Part 2 baselines and the Part 3 versions, with detection checked.

## Pipelines
| id | pipeline |
|---|---|
| P0 | svd (Part 2, rank from s) |
| P1 | evd herk (Part 2) |
| P2 | estimate_rank + krylov (Part 2 fast route) |
| P3 | krylov_ranked dense (p3_01) |
| P4 | krylov_ranked HankelOp (p3_03) |
| P5 | evd hankel_gram (p3_03) |
| P6 | best p3_04 variant that kept detection within 0.01 of P0 (if none: column sampling at the smallest safe K_s) |

## Sizes
- Memory cap: X must be <= 1/4 of free RAM (read /proc/meminfo); skip larger sizes and list them.
- L in {16, 32, 64, 128} at M=8; M in {4, 8, 16, 32} at L=16; K in {2e3, 4e3, 1e4, 4e4, 1e5, 2.5e5} at N=128.
- Timing: 3 seeds x (warm-up + 5 repeats), median. Detection gate: 20 seeds at the default and at the largest feasible
  size of each axis (wideband scenario), for P0, P1, P4, P6.

## Theory to fit against (log-log slopes)
svd ~ N^2 K; evd ~ N^2 K + N^3; krylov dense ~ N K b * passes; HankelOp ~ M K log K * b * passes (slope in L ~ 0);
hankel_gram ~ M^2 L K + N^3; projection ~ N K r (common to all).

## Predictions
| # | Prediction |
|---|---|
| P1 | Slopes in L: P0 ~2, P1 ~2 (herk) then 3 at large N, P3 ~1, P4 ~0-0.3, P5 ~1 |
| P2 | Slopes in M: P0, P1 ~2; P3, P4 ~1 (HankelOp cost grows with M; no structure across antennas) |
| P3 | Slopes in K: all ~1; P0 above 1 once X > L3 cache (Part 2 measured 1.28) |
| P4 | Crossovers: P4 beats P1 at L >= 64 (M=8); P3/P4 beat P0 from N ~ 256; nothing beats P1 at the default size |
| P5 | Detection: P0 = P1 = P4 within 0.01 at every gated size; P6 as found in p3_04 |

## Outputs
`analysis/p3_05_scaling.py` (--replot), `analysis/figs/p3_05_time_vs_L`, `_vs_M`, `_vs_K` ({png,pdf}; log-log, theory
slope lines dashed, crossovers marked), `analysis/results/p3_05_summary.json` (times, fitted slopes, crossovers,
detection gate, skipped sizes). Report per p3_00, commit, push, continue with p3_06.
