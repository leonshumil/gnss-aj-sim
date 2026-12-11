# p2_02: accuracy and detection, 20 seeds (criterion: DETECTION)

Read `p2_00_context.md` first. Uses `find_U` and `project` from p2_01. No new methods in this step.

## Question
How much detection and residual does each method lose compared with "svd", and how many passes over X does
it need to stop losing? Seed 0 (p2_01) suggests: evd = svd, krylov q=2 ~ svd, rsvd q=2 slightly worse, rrqr fails.

## Script: `analysis/part2_accuracy.py`
- **Scenarios** (use the same configs as Part 1, and name them in the report):
  1. `default` (1 narrowband + 1 wideband jammer, r_true 11).
  2. `wideband`: the wideband-only scenario from p1_04. If there isn't one, use default without the narrowband jammer.
- Seeds 0..19, K = 4000, complex128. Each seed: r = estimate_rank(X), one X shared by every method.
- **Method grid:** svd, evd, rrqr; rsvd (p=10) q = 0,1,2,3,4; krylov (p=10) q = 1,2,3. U_true as reference.
  If krylov raises on b(q+1) > N, skip that cell and say so.
- **Per seed and method, record:** detect (bool + peak), residual_jnr_db, gps_loss_db, angle to the svd U (rad),
  passes, matvecs. Also record r and r_true per seed.
- **Paired excess:** dRes = residual(method) − residual(svd), computed on the same seed. Report median, max and how many
  seeds have dRes > 0.5 dB. Pairing removes the seed-to-seed spread, which matters for the small differences.
- **Summary** `analysis/results/p2_02_summary.json`, per scenario × method × opts: detection rate, median and range of
  residual_jnr_db, median dRes, max dRes, median gps_loss_db, median and max angle, passes, matvecs.
- Cache per-seed raw results. Support `--replot`.

## Figures (PNG+PDF in analysis/figs/)
- **fig_p2_02a** (the slide figure): median dRes (dB, log axis if it spans decades, floored at 1e-3) vs passes
  over X. rsvd and krylov as lines (q labelled on the points). svd, evd and rrqr as single points. Error bars from
  min to max over seeds. One panel per scenario.
- **fig_p2_02b:** detection rate per method, one bar group per scenario. Draw the svd and U_true rates as lines.

## Predictions
| Item | Prediction |
|---|---|
| evd vs svd | dRes < 0.01 dB on all 40 runs; identical detection |
| rsvd q=0 | large excess, several dB or more (Part 1: narrowband q=0 +29 dB) |
| rsvd q=2 | default: median dRes 0.2-0.6 dB (seed 0 gave 0.31); wideband: worse than default |
| rsvd q needed | dRes < 0.1 dB needs q ≥ 3 on wideband, so ≥ 8 passes |
| krylov | dRes < 0.1 dB already at q=2 (6 passes): same accuracy as rsvd for fewer passes |
| rrqr | detection rate ≤ 0.2; median residual above −5 dB |
| detection | svd, evd, krylov q≥2 and rsvd q≥2 all within ±0.05 of the svd rate (binomial noise at 20 seeds ≈ ±0.05) |
| U_true vs svd | svd is ~10 dB worse in residual on every seed (BBP floor, 7.3° at seed 0) |

Also explain in one line why rsvd's 6.6° angle cost only 0.31 dB at seed 0. Hypothesis: the error sits in the weakest
kept directions, which carry little jammer power. Check it: for rsvd q=2 at seed 0, print the per-direction angle
against the svd singular values s_i.

## Tests (`tests/analysis/test_part2_accuracy.py`)
Keep them fast: 2 seeds, default only.
1. The summary has every scenario × method key, and each detection rate lies in [0, 1].
2. Results are deterministic: the same seed and opts give the same U for rsvd and krylov.
3. dRes(evd) < 0.01 dB on both seeds.

STOP after the report.
