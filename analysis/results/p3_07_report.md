# p3_07 Paired check of the Part 3 claims: step report

Status: RULE AND PREDICTIONS ONLY. Written and committed before any p3_07 run; the measured sections are added below.

## A. Pre-registered rule (fixed before running; not changed afterwards)

The variant and svd (P0 = find_U_ranked(X, "svd")) are compared per seed on the SAME X, each with its own rank:

    dRes = residual_jnr_db(XJ, U_variant) - residual_jnr_db(XJ, U_svd)    [sim.metrics]

A variant KEEPS detection in a scenario if all three conditions hold:
1. mean(dRes) <= 0.5 dB AND the 95th percentile of dRes <= 1.5 dB (numpy percentile, linear interpolation);
2. residual_jnr_db(XJ, U_variant) <= -16 dB on >= 95% of the seeds;
3. exact two-sided McNemar test on per-seed detection (variant vs svd) gives p > 0.05.
   - b = #(svd detects, variant misses), c = #(variant detects, svd misses), n = b + c.
   - p = min(1, 2 sum_{i <= min(b, c)} C(n, i) 2^-n); p = 1 when n = 0.
   - Both discordant counts are reported.

Detection = `sim.metrics.detect(project(U, X)[0], prn, fs, doppler, code_delay)["detected"]` (GPS satellite 0, as in Parts 2-3). Rates are reported with Wilson 95% CIs (z = 1.96).

Fixed before the run:
- **P6 (column sampling + evd).** Uniform sampling (`part3_aca.sample_columns(X, K_s, "uniform", rng)`, rng = `default_rng([seed, K_s])`, one fresh draw per seed and K_s). The evd pipeline (`find_U_ranked(Xs, "evd")`) gives r and U; the full X is projected.
- **K_s for B3.** B3 uses the smallest K_s passing all three conditions in all three scenarios. If none passes, B3 uses the smallest K_s passing conditions 2 and 3 in all three scenarios; it is labelled "BBP-priced, NOT detection kept". If none passes those either, B3 uses K_s = 2000.
- **B3 seeds.** 100 seeds if one seed costs <= 9 s (<= 15 min total), else 50.
- **Krylov.** P3 = krylov_ranked(X), P4 = krylov_ranked(HankelOp(S, L)); b = 32, q = 2, p = 10.
- **Scenarios.** As p3_04 (default = J1 + J2; wideband = J2 only; narrowband = J1 only), M = 8, L = 16, K = 4000, seeds 0-99.
- **C.** `part2_stability.config_at(jnr)` (every jammer shifted so the strongest sits at jnr), seeds 0-19. "True" noise power = 1 (sim nominal) and the realized ||XW||_F^2 / (N K). Ranks are compared with the svd pipeline's rank (`find_U_ranked(X, "svd")[0]`). A FloatingPointError (sigma2 <= 0) counts as a failure.
- **C, residual mode.** `sigma2_mode="residual"`: bulk energy(k) = ||X - Q Q^H X||_F^2 + sum_{i > k} theta_i^2, with Q the whole Krylov basis (m = b (q+1) Ritz vectors) and the theta tail summed from the small end (no subtraction of large numbers).
  - Dense X: X - Q (Q^H X), one extra GEMM.
  - Operator: ||X^H (I - Q Q^H)||_F^2, one extra rmatmat with N columns.
- **D.** 100 seeds per case:
  - noise only (jammers off, GPS on), K = 4000;
  - default and wideband at K = 4000 and at K = 20000.
  - Part 1 sigma_hat = `sigma_hat(s, N, K, min(r, N // 2))` at `estimate_rank`'s fixed point (as p3_01). Krylov sigma2 = `krylov_ranked(X)` info["sigma2"].
  - Both are compared with the nominal noise power 1 and the realized ||XW||^2 / (N K), in amplitude (sigma) AND power (sigma^2).

## Predictions (before the run)

Spec predictions:

| # | Prediction |
|---|---|
| P1 | P1 evd and P4 pass the rule everywhere (identical to svd up to rounding; dRes ~0) |
| P2 | P6: the residual cliff between K_s = 1000 and 2000 (p3_04) is the rank rule dropping the weakest wideband spike. K_s* = smallest K_s with (1 + l_r)(1 + beta/l_r) >= (1 + sqrt(beta))^2 10^(m/10), beta = N/K_s, l_r = weakest kept spike, m = 3.42 dB. Hand estimate beta* ~ 0.106, K_s* ~ 1200. Rank intact and the rule passes from K_s >= 1250 in default and wideband; narrowband has no cliff and passes everywhere |
| P3 | In B3, P6's dRes grows with K (its U accuracy is fixed by K_s while svd improves with K, BBP beta = N/K) |
| P4 | C: "fro" holds to 100 dB and fails by 120-140 dB; "residual" holds to 140 dB (like the svd pipeline) |
| P5 | D: both claims are right in their own scenarios; the Part 1 bias grows with K (GPS spikes inside the bulk) |

K_s* computed before the run from Part 1's `predicted_spikes` (jammers only, BBP formula valid only for l > sqrt(beta)), with m = 3.417 dB (rule_margin):

| scenario | spikes kept at K = 4000 | weakest kept l_r | next spike | beta* | K_s* |
|---|---|---|---|---|---|
| default | 11 | 2.719 | 0.043 | 0.1067 | 1200 |
| wideband | 10 | 2.719 | 0.043 | 0.1067 | 1200 |
| narrowband | 1 | 1.28e8 | - | - | no cliff |

My refinements (before the run):

| # | Refined prediction | Reason |
|---|---|---|
| R1 | P1 evd, P3 and P4 pass all three conditions in all B1 scenarios and in B2: \|dRes\| <= 0.03 dB on every seed, 0 discordant detections, p = 1 | Part 2: evd dRes <= 0.026 dB; p3_01: krylov_ranked max \|dRes\| 0.003 dB; p3_03: HankelOp angle ~1e-12 |
| R2 | **P6 fails condition 1 at EVERY K_s < K, in all three scenarios, so by the rule no K_s keeps detection.** With the rank intact, P6's residual is ~10 log10(r/K_s) against the svd pipeline's ~10 log10(r/K). mean dRes ~ 10 log10(K/K_s): +3.0 / +4.3 / +5.1 dB at K_s = 2000 / 1500 / 1250, and +10 to +14 dB at K_s <= 1000 (rank dropped). Narrowband too: +3.4 dB at 2000, +12.6 dB at 250 (p3_04: -24.2 vs -36.8 dB). The spec's "passes from K_s >= 1250" can only hold for conditions 2 and 3. | Condition 1 compares with svd on the same K, and sampling discards (K - K_s)/K of the columns. p3_04 measured exactly this residual. |
| R3 | Condition 2 (res <= -16 dB on >= 95% of seeds). Default and wideband: fails at K_s <= 1000 (rank dropped: median -15.2 dB at 1000, p3_04); passes at 1500 and 2000 (-21.8, -22.5 dB). At 1250 (only 4% above K_s* = 1200, so the weakest spike is within its seed-to-seed spread of the threshold) the rank drops on 10-40% of seeds and condition 2 FAILS. Narrowband passes at every K_s (-24 dB at 250). | K_s* = 1200 |
| R4 | Condition 3 (McNemar) passes for P6 at every K_s and scenario (<= 4 discordant seeds either way) | p3_04: detection within one seed of 20 at every K_s, even at K_s = 250 (-12 dB) |
| R5 | Measured cliff (median rank drops by 1) between K_s = 1000 and 1250 in default and wideband; no rank change in narrowband | K_s* = 1200 |
| R6 | B3 uses the fallback, K_s = 1500 ("BBP-priced, not detection kept"). In B3 (K = 1e5, wideband): svd residual ~ -39.7 dB (-25.7 - 10 log10(25)); P6 at 1500 ~ -21.8 dB, so mean dRes ~ +18 dB (P3 of the spec: yes, it grows with K, from +4.3 dB at K = 4000). P6 fails condition 1 and passes 2 and 3. P1 evd: dRes ~ 0, passes. 100 seeds (~5 s per seed). | |
| R7 | C, "fro" mode: the relative error of sigma2 vs "residual" grows ~100x per 20 dB (~eps x fro2 / noise energy): ~1e-8 at 60 dB, ~1e-4 at 100 dB, ~1e-2 at 140 dB. The rank still agrees with the svd pipeline at every JNR (20/20): a 1% sigma2 error moves the threshold by 0.04 dB, and the margin is 3.42 dB. So "fro fails by 120-140 dB" shows up as degraded sigma2, not as a wrong rank or a negative sigma2. "residual" mode: sigma2 within 1e-6 of its 60 dB value relative to the truth at every JNR; rank 20/20. | The cancellation error is ~eps x JNR_eff; at 140 dB eps x 1e14 ~ 1e-2 |
| R8 | D (amplitude bias of sigma = sqrt(power) - 1, median over 100 seeds). Part 1 sigma_hat: noise only K = 4000 within +-0.6% (most likely where "within 0.6%" came from: the Part 1 noise-only helper check); default/wideband K = 4000 ~+1.2%; K = 20000 ~+0.4%. In power: ~+2.5% and ~+0.8% (p3_01: +3% / +1%). Krylov sigma2 (power): +0.3..+0.7% at K = 4000, +0.1..+0.3% at K = 20000, ~0 noise only. The Part 1 bias SHRINKS with K (opposite of spec P5): the MP bulk narrows (beta = N/K) and the median-of-the-rest estimator's error from the removed and sub-threshold components shrinks with it. Both claims are right: 0.6% = amplitude on noise only; +1..+5% = power with jammers at K = 4000. | p3_01 measured +3% (K = 4000) and +1% (K = 20000) |

## B5 question (answered from p3_02_summary.json, before the run; no new measurement)

Yes: p3_02_summary.json contains B5 = the 28 off-diagonal 16 x 16 antenna-pair blocks of X X^H / K ("blocks"/"B5"). Their noise level is 0.117 (jammer-off top singular value; theory 2 sqrt(L/K) = 0.126), about 19 dB below the per-sample noise power. Rank vs tau (dB re that level), median [min-max] over 20 seeds x 28 blocks:

| scenario | matrix | machine | -20 | -10 | -3 | 0 | +3 | +10 |
|---|---|---|---|---|---|---|---|---|
| default | X | 16 | 16 [14-16] | 14 [11-16] | 11 [10-13] | 10 [10-11] | 10 | 10 [9-10] |
| default | XJ | 13 | 10 | 10 | 10 | 10 | 10 | 10 [9-10] |
| wideband | X | 16 | 16 [14-16] | 14 [11-16] | 11 [10-13] | 10 [10-11] | 10 | 9 [9-10] |
| wideband | XJ | 13 | 10 | 10 | 10 | 10 | 10 | 9 |
| narrowband | X | 16 | 15 [13-16] | 11 [8-15] | 4 [1-8] | 1 [1-5] | 1 [1-2] | 1 |
| narrowband | XJ | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

At tau >= 0 dB, B5 from X has the jammer rank (10 wideband/default, 1 narrowband): it is low rank at its own fluctuation level, far below the noise floor. Storage gain at 0 dB: 0.8x (10 of 16 > L/2) for default/wideband, 8x for narrowband.

## Measured

(pending)
