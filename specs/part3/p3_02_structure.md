# p3_02: which sub-blocks of X are low rank (read p3_00 first)

## Why
Brick: compress rank-deficient sub-blocks of X. But noise is full rank, so no block of X is low rank at machine
tolerance. A block is only low rank DOWN TO a tolerance near its own noise level. This step measures that, per block
type, and gives p3_04 a table of where compression can pay off.

## First: verify the layout (no guessing)
Read how `sim` stacks X: which rows belong to antenna m and tap l, and the Hankel direction (x_m[k+l] or x_m[k-l]).
Check numerically that each antenna block is exactly Hankel (rebuild from one sequence, error <= 1e-14 relative).
Write the layout in the report; p3_03 depends on it.

## Block types (default + wideband scenarios, K=4000; use `return_parts=True` to get XJ = jammer only)
| id | block | size |
|---|---|---|
| B1 | per-antenna Hankel block X_m | L x K |
| B2 | tile X_m[:, chunk] | L x K_b, K_b in {256, 1024} |
| B3 | spatial block, all antennas at one tap | M x K |
| B4 | column block X[:, chunk] | N x K_b, K_b in {256, 1024} |
| B5 | off-diagonal covariance block (XX^H/K)[m, m'], m != m' | L x L |

For each block: singular values of the block from X and from XJ. Numerical rank vs tolerance tau, with tau in dB
relative to THAT block's noise level (MP edge sigma*(sqrt(rows)+sqrt(cols)) for B1-B4; for B5 the finite-K noise
fluctuation ~ sigma^2 * sqrt(L/K) estimated from a jammer-off run). tau grid: -20, -10, -3, 0, +3, +10 dB,
plus machine tolerance. 20 seeds; report median and range. Also the storage ratio k*(rows+cols)/(rows*cols) at
each tau, and the predicted matvec gain = 1 / that ratio.

## Predictions
| # | Prediction |
|---|---|
| P1 | B1-B4 from X: full rank at machine tolerance and at tau <= -3 dB (noise is full rank) |
| P2 | B1 from XJ: rank ~ Slepian count per wideband jammer (6/9/14 for L=8/16/32 at 1 MHz) + 1 per narrowband jammer, capped at L |
| P3 | B1/B2 from X at tau = +3 dB: rank <= the XJ rank; weak Slepian components drop out first, more so for small K_b (tile BBP threshold sqrt(L/K_b) rises) |
| P4 | B3: rank ~ number of jammers (spatial only); B4: rank ~ r for K_b = 1024, below r at K_b = 256 (BBP) |
| P5 | B5 at tau = 0 dB of its fluctuation level: rank ~ XJ block rank; the only block type that is genuinely low rank well BELOW the noise floor (noise is white, so it averages out across antennas) |
| P6 | Best matvec gain at noise tolerance: B1 narrowband ~L (k=1), wideband ~L/9 at L=16 (i.e. < 2x): ACA on X tiles pays only for narrowband or large L |

## Outputs
`analysis/part3_structure.py`, `analysis/p3_02_structure.py` (--replot), tests (layout/Hankel check, block extraction),
`analysis/figs/p3_02_rank_vs_tol.{png,pdf}` (one panel per block type, X and XJ curves),
`analysis/results/p3_02_summary.json` with a table: block type -> rank at tau = 0 and +3 dB -> storage ratio.
Report per p3_00, commit, push, continue with p3_03.
