# p3_00: Part 3 shared context (read first, every step)

## PHASE SWITCH: Part 2 is CLOSED
- Do NOT edit `sim/`, Part 1 code, or Part 2 code (`analysis/methods.py`, `analysis/part2_*.py`, `analysis/common.py`).
  Import only. If you find a bug there: report it in the step report, do not fix it.
- Branch: `part3-acceleration` (from `part2-algorithms`). New code goes in `analysis/part3_*.py`,
  scripts `analysis/p3_XX_*.py`, tests `tests/analysis/test_part3_*.py`.
- Do ONE step per spec. Implement, run, write the report, commit, STOP.

## Goal (Brick, 18 Nov)
Find rank-deficient sub-blocks of X, compress them (ACA/CUR), and show that the matvecs inside randomized SVD /
block Krylov get faster, with better complexity scaling vs problem size. The success metric is always GPS
detection after projection, not speed alone.

## Problem in one line
X (N x K, N = M*L Hankel-stacked) = jammer (rank r, strong) + GPS (below noise) + noise (full rank).
Rank r from the rule "singular values above the MP edge + GPS margin" (`estimate_rank`). Then U = top-r left
singular vectors, y = x - U(U^H x).

## Part 2 baselines (default N=128, K=4000, 1 thread, i7-10750H)
| pipeline (rank + U) | time | note |
|---|---|---|
| evd (herk + eigh, rank from eigenvalues) | 8 ms | **fastest; the real bar to beat** |
| svd (TSQR R + svd(R), rank from s) | 27 ms | backward stable |
| estimate_rank(X) + krylov q=2 | 76 ms | rank step alone 50 ms (1.75x svd) |
Krylov q=2 (p=10, half_qr) = svd accuracy (dRes < 0.1 dB, 20 seeds). Its final small step costs ~7 ms (N-independent).

## Imports (check real signatures before use; do not guess)
- `analysis/methods.py`: `find_U`, `find_U_ranked`, `project`, krylov `half_qr`.
- `analysis/part2_cost.py`: `time_call`, `mem_call`, `theory_flops`.
- `analysis/part1_rank_rule.py` / `analysis/common.py`: `estimate_rank(X, ..., s=None)`, `mp_edge`, `sigma_hat`,
  `gps_margin_db`, `run`, `svals`, `savefig`, `cache`, `parse_args`.
- `sim.metrics`: `detect`, `residual_jnr_db`, `gps_loss_db`.

## Rules
- Predict first (numbers in the report BEFORE running), then measure. Mismatches stay in the report.
- >= 20 seeds per statistic; detection as a RATE. Grade with residual_jnr_db, gps_loss_db, detection rate.
- Noise is full rank: any compression/truncation at the noise floor must be checked by detection and by rank.
- Timing: OMP/MKL/OPENBLAS threads = 1, warm-up + repeats (median), nothing heavy running. Report RATIOS vs the
  baselines measured in the same run (absolute ms varied 0.4-2x between runs).
- Cache raw results; `--replot` regenerates figures without recomputing. Figures PNG+PDF in `analysis/figs/`,
  `analysis/results/p3_XX_summary.json` tracked. Provenance stamp; final numbers from a clean tree; save
  figures before the JSON.
- Keep all existing tests passing (117) plus new ones.

## Step report (goes in the commit message body AND printed at the end)
Alon reviews from these reports without the chats, so make each one self-contained:
1. What was built (files, functions, one line each).
2. Predictions (as written before the run) vs measured: a table.
3. Mismatches and their likely cause.
4. Limitations / anything suspicious. Bugs found in frozen code.
5. Tests: count before/after, all pass.
6. One-line takeaway for the slides.
