# p3_07: paired check of the Part 3 claims (read p3_00 first)

## Why
p3_04/p3_05 gated detection with "within 0.01" on 20 seeds. One seed = 0.05, so that rule could not be measured,
and the column-sampling variant was chosen after seeing the results. Here: a rule fixed BEFORE running, a continuous
paired metric, and enough seeds. Plus two numerical issues found in the run.

## A. Pre-registered rule (write it in the report before running; do not change it after)
Per seed, paired with svd (P0) on the SAME X: dRes = residual_jnr_db(variant) - residual_jnr_db(svd).
A variant KEEPS detection in a scenario if all three hold:
1. mean dRes <= 0.5 dB, and the 95th percentile of dRes <= 1.5 dB;
2. residual_jnr_db <= -16 dB on >= 95% of seeds (6 dB from the ~-10 dB loss cliff of Part 2);
3. exact McNemar test on per-seed detection (variant vs svd): p > 0.05. Also report discordant counts both ways.
Report detection rates with Wilson 95% CIs.

## B. Runs
| set | variants | sizes | seeds |
|---|---|---|---|
| B1 | P1 evd, P3 krylov_ranked dense, P4 krylov_ranked HankelOp, P6 column sampling K_s in {250, 500, 1000, 1250, 1500, 2000} + evd | default size; default, wideband, narrowband | 100 |
| B2 | P1, P4 | L = 128 (M = 8, K = 4000), wideband | 100 |
| B3 | P1, P6 at the smallest K_s that passed B1 in all 3 scenarios | K = 1e5 (N = 128), wideband | 50 (state why if < 100: runtime) |
Name the selected K_s from B1 by the rule, then use it in B3. If no K_s passes, say so: P6 is then reported only with its
BBP price, not as "detection kept".

## C. sigma2 cancellation in krylov_ranked
sigma2 = (fro2 - sum theta_i^2)/... subtracts two numbers dominated by jammer energy: relative error ~ eps * fro2 / noise
energy, which grows with JNR. Add `sigma2_mode="residual"`: compute the bulk energy as ||X - Q_b Q_b^H X||_F^2 (Q_b = all b
Ritz vectors; one extra pass, no cancellation), then add back theta_{k+1..b}^2. Keep "fro" as the default.
Run: default, JNR 60/80/100/120/140 dB, 20 seeds, both modes: rank agreement with svd-pipeline rank, sigma2 vs true.
Prediction: "fro" holds to 100 dB and fails by 120-140 dB; "residual" holds to 140 dB (like the svd pipeline).

## D. sigma_hat discrepancy
Part 1 notes say sigma_hat is within 0.6% of the truth; p3_01 says Part 1 sigma_hat is biased +1..+5%. Measure both
(Part 1 sigma_hat, krylov sigma2) against the true noise sigma (from cfg or XW) on default, wideband, K = 20000;
100 seeds. Say which scenarios each number came from. Do not change Part 1 code; report only.

## Predictions
| # | Prediction |
|---|---|
| P1 | P1 evd and P4 pass the rule everywhere (identical to svd up to rounding; dRes ~0) |
| P2 | P6: the residual cliff between K_s = 1000 and 2000 (p3_04) is the rank rule dropping the weakest wideband spike. Predict K_s* BEFORE running: smallest K_s with (1 + l_r)(1 + beta/l_r) >= (1 + sqrt(beta))^2 * 10^(m/10), beta = N/K_s, l_r = weakest kept spike (Part 1: 2.72 for the 60 dB wideband jammer), m = estimate_rank's margin (3.42 dB). Hand estimate: beta* ~ 0.106, K_s* ~ 1200. Expected: rank intact and the rule passes from K_s >= 1250 in default and wideband; narrowband has no cliff and passes everywhere. Compute K_s* per scenario from Part 1's predicted spikes and print it next to the measured cliff |
| P3 | In B3, P6's dRes grows with K (its U accuracy is fixed by K_s while svd improves with K, BBP beta = N/K) |
| P4 | C as stated above |
| P5 | D: both claims are right in their own scenarios; the Part 1 bias grows with K (GPS spikes inside the bulk) |

## Outputs
`analysis/p3_07_paired_check.py` (--replot), tests for the rule (synthetic paired data) and sigma2_mode="residual",
`analysis/figs/p3_07_dres_paired.{png,pdf}` (dRes per seed, per variant and scenario, rule lines drawn),
`analysis/figs/p3_07_sigma2_vs_jnr.{png,pdf}`, `analysis/results/p3_07_summary.json`.
Then update `private/notes/part3_findings.md` and `part3_for_alon.md`: replace every "within one seed" statement with the
rule outcome, and add the C and D results. Report per p3_00, commit, push, STOP.
