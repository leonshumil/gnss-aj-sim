# p3_07 Paired check of the Part 3 claims: step report

Status: DONE.
- Rule (section A) and predictions committed before any run: d4bff7e.
- Raw run from clean commit a958016, 30 min (01:01-01:31 local).
- No timing in this step, so there is no load gate.

## 1. Built

- `analysis/part3_paired.py`: the pre-registered rule.
  - `keeps_detection(dres, res, det_var, det_svd)` checks the three conditions and returns every statistic.
  - `mcnemar_exact(b, c)` (exact two-sided); `wilson_ci(k, n)`.
- `analysis/part3_rank.py`:
  - `krylov_ranked(..., sigma2_mode="fro" | "residual")`; the default stays "fro".
  - `residual_energy(op, Q)`: ||X - Q Q^H X||_F^2 formed entrywise. Dense: X - Q (X^H Q)^H. Operator: ||X^H (I - Q Q^H)||_F^2.
  - `noise_fixed_point(..., residual=)`: bulk(k) = residual + the theta tail summed from the small end.
- `analysis/p3_07_paired_check.py`: B1, B2, B3 (paired with svd on the same X), C (sigma2 modes vs JNR), D (noise estimates). Supports `--replot`.
  - Outputs: `p3_07_dres_paired.{png,pdf}`, `p3_07_sigma2_vs_jnr.{png,pdf}`, `results/p3_07_summary.json`.
  - K_s* is computed from Part 1's predicted spikes and printed next to the measured cliff.
- `tests/analysis/test_part3_paired.py`: 5 tests.
  - Wilson and McNemar known values.
  - Rule: identical data passes; each condition fails on its own on synthetic paired data.
  - Residual mode equals the svd tail at 140 dB (fro does not); HankelOp equals dense.
  - Default and invalid mode.

## 2. Results and predictions vs measured

**B1, default size (N = 128, K = 4000), 100 seeds per scenario.** Each cell: mean dRes / p95 dRes (dB); fraction of seeds with residual <= -16 dB; discordant detections (svd only / variant only), McNemar p; verdict.

svd detection: default 0.97 [0.915, 0.990], wideband 0.99 [0.946, 0.998], narrowband 0.98 [0.930, 0.994] (Wilson 95%).

| variant | default | wideband | narrowband |
|---|---|---|---|
| P1 evd | 0.00 / 0.00; 1.00; 0/0, p 1; **keeps** | 0.00 / 0.00; 1.00; 0/0, p 1; **keeps** | 0.00 / 0.00; 1.00; 0/0, p 1; **keeps** |
| P3 krylov_ranked dense | 0.00 / 0.002; 1.00; 0/0, p 1; **keeps** | 0.00 / 0.001; 1.00; 0/0, p 1; **keeps** | 0.00 / 0.00; 1.00; 0/0, p 1; **keeps** |
| P4 krylov_ranked HankelOp | 0.00 / 0.002; 1.00; 0/0, p 1; **keeps** | 0.00 / 0.001; 1.00; 0/0, p 1; **keeps** | 0.00 / 0.00; 1.00; 0/0, p 1; **keeps** |
| P6 K_s 250 | 13.4 / 14.0; 0.00; 6/0, p 0.031; fails 1, 2, 3 (det 0.91 [0.84, 0.95]) | 13.3 / 13.9; 0.00; 5/0, p 0.062; fails 1, 2 | 12.8 / 16.0; 1.00; 0/0; fails 1 |
| P6 K_s 500 | 11.7 / 12.3; 0.00; 1/0; fails 1, 2 | 11.6 / 12.2; 0.00; 1/0; fails 1, 2 | 9.8 / 12.8; 1.00; 0/0; fails 1 |
| P6 K_s 1000 | 10.4 / 11.1; 0.00; 1/1; fails 1, 2 | 10.4 / 11.0; 0.01; 4/0, p 0.125; fails 1, 2 | 6.7 / 9.7; 1.00; 0/0; fails 1 |
| P6 K_s 1250 | 9.9 / 10.7; 0.05; 2/0; fails 1, 2 | 10.1 / 10.8; 0.02; 0/0; fails 1, 2 | 5.7 / 8.7; 1.00; 0/0; fails 1 |
| P6 K_s 1500 | 8.3 / 10.5; 0.29; 0/0; fails 1, 2 | 8.1 / 10.5; 0.35; 1/0; fails 1, 2 | 4.9 / 7.3; 1.00; 0/0; fails 1 |
| P6 K_s 2000 | 3.8 / 9.5; 0.99; 0/0; fails 1 | 4.0 / 9.8; 1.00; 2/0, p 0.5; fails 1 | 3.6 / 5.7; 1.00; 0/0; fails 1 |

**No column-sampling K_s keeps detection by the rule.** The pre-registered fallback therefore applies: B3 uses K_s = 2000, the smallest K_s passing conditions 2 and 3 in all scenarios, and P6 is reported with its BBP price, not as "detection kept".

**Rank cliff of P6** (fraction of seeds with rank below svd, default / wideband):

| K_s | 250 | 500 | 1000 | 1250 | 1500 | 2000 |
|---|---|---|---|---|---|---|
| default / wideband | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.99 | 0.95 / 0.98 | 0.72 / 0.70 | 0.13 / 0.18 |

- The cliff is between K_s = 1500 and 2000, against the predicted K_s* = 1200 (beta* = 0.1067, l_r = 2.719).
- Narrowband: no cliff; rank 1 at every K_s.

**B2 (wideband, L = 128, N = 1024, 100 seeds).**
- svd: detection 0.95 [0.888, 0.978], residual -18.9 dB.
- P1 evd: dRes 0.00, identical, **keeps**.
- P4: mean dRes -0.23 dB, p95 0.002; residual <= -16 dB on all seeds; 0/0 discordant; **keeps**. On 17 of 100 seeds P4 counts one more component than svd (rank 41 vs 40), with dRes of -1.2 to -1.5 dB there.

**B3 (wideband, K = 1e5, N = 128, 100 seeds;** one seed 4.6 s <= 9 s, so 100 seeds). P6 at K_s = 2000 is the fallback.
- svd: detection 0.97 [0.915, 0.990], residual -33.7 dB.
- P1: dRes 0.00, **keeps**.
- P6: mean dRes +10.9, p95 +11.1; residual -22.8 dB; residual <= -16 dB on 0.99 of seeds; discordant 0/1, p 1; detection 0.98 [0.93, 0.994]. Fails condition 1 only.

**C (sigma2 cancellation, default via config_at, 20 seeds).** Columns: rank = svd pipeline rank (fro / residual); median |sigma2 / svd tail - 1| (fro / residual); median sigma2 - 1 vs the true noise (fro / residual / svd tail).

| JNR | rank = svd | rel. error vs svd tail | sigma2 - 1 (%) |
|---|---|---|---|
| 60 | 20 / 20 | 7.2e-8 / 7.7e-8 | +0.53 / +0.53 / +0.53 |
| 80 | 20 / 20 | 8.1e-7 / 1.6e-8 | +0.54 / +0.54 / +0.54 |
| 100 | 20 / 20 | 1.7e-4 / 1.2e-8 | +0.53 / +0.53 / +0.53 |
| 120 | 20 / 20 | 8.1e-3 / 2.8e-8 | +0.93 / +0.49 / +0.49 |
| 140 | **13** / 20 (6 raised sigma2 <= 0, 1 wrong rank) | **1.3** (max 3.2) / 3.2e-11 | +132 / +2.12 / +2.12 |

**D (noise estimates vs the true noise power; 100 seeds per case).** Medians in %, [min, max] where useful. "Realized" is ||XW||^2 / (N K), which is -0.10% (K = 4000) and -0.06% (K = 20000) vs nominal 1.

| case | rank | Part 1 sigma_hat, amplitude | Part 1 sigma_hat^2, power | krylov sigma2, power | krylov, amplitude |
|---|---|---|---|---|---|
| noise only (GPS on), K = 4000 | 0 | **+0.32** [-0.49, +1.33] | +0.65 | +0.88 [-0.31, +2.09] | +0.44 |
| default, K = 4000 | 11 | +1.55 [+0.88, +2.38] | **+3.12** | +0.74 [-0.47, +2.03] | +0.37 |
| wideband, K = 4000 | 10 | +1.41 [+0.81, +2.32] | +2.84 | +0.74 [-0.45, +1.98] | +0.37 |
| default, K = 20000 | 11 | +0.81 [+0.44, +1.14] | **+1.62** | +1.02 [+0.35, +1.68] | +0.51 |
| wideband, K = 20000 | 10 | +0.76 [+0.45, +1.13] | +1.52 | +1.02 [+0.39, +1.65] | +0.51 |

**Predictions vs measured**

| # | Prediction | Measured | Verdict |
|---|---|---|---|
| P1 (spec) | evd and P4 pass the rule everywhere, dRes ~0 | P1, P3 and P4 keep detection in all 3 B1 scenarios and in B2; B1 \|dRes\| <= 0.002 dB | OK |
| P2 (spec) | cliff = weakest wideband spike dropping; K_s* ~ 1200; the rule passes from K_s >= 1250 (default, wideband); narrowband passes everywhere | The cliff is the weakest spike (rank -1), but it falls between 1500 and 2000 (72% / 70% of seeds still drop at 1500). The rule passes at NO K_s in any scenario (condition 1). Narrowband has no cliff but also fails condition 1 everywhere | mechanism OK; K_s* MISS (x1.5); "passes" MISS |
| P3 (spec) | B3: P6's dRes grows with K | +3.8 / +4.0 dB at K = 4000 -> +10.9 dB at K = 1e5 (K_s = 2000) | OK |
| P4 (spec) | fro holds to 100 dB, fails by 120-140; residual holds to 140 dB | fro: rank 20/20 up to 120 dB (sigma2 error 8e-3), 13/20 at 140 dB (6 raise); residual: rank 20/20 and error <= 8e-8 at every JNR | OK |
| P5 (spec) | both claims right in their own scenarios; the Part 1 bias grows with K | Both right: 0.6% is the noise-only amplitude (+0.32%); +1..+5% is the power with jammers at K = 4000 (+3.1%). The Part 1 bias SHRINKS with K (power +3.1% -> +1.6%); the krylov bias grows slightly (+0.74% -> +1.02%) | first half OK, "grows" MISS |
| R1 | P1, P3, P4 keep detection in B1 and B2; \|dRes\| <= 0.03 dB on every seed; 0 discordant | keeps everywhere, 0 discordant. B1 \|dRes\| <= 0.002 dB. B2: P4 dRes -1.2..-1.5 dB on 17 seeds (one extra component) | OK except the B2 per-seed bound |
| R2 | P6 fails condition 1 at every K_s < K in all scenarios; mean dRes ~10 log10(K/K_s) with rank intact (+3.0 at 2000); narrowband +3.4 at 2000 and +12.6 at 250 | fails condition 1 everywhere. 2000: +3.8 / +4.0 (residual rank drops on 13-18% of seeds, p95 9.5); narrowband +3.6 at 2000, +12.8 at 250 | OK |
| R3 | condition 2: default/wideband fail <= 1250, pass at 1500 and 2000; narrowband passes everywhere | pass only at 2000 (0.99 / 1.00); 1500 fails (0.29 / 0.35); narrowband passes everywhere | MISS at 1500 |
| R4 | condition 3 passes for P6 everywhere | fails at K_s = 250, default (6/0, p 0.031; detection 0.91 vs 0.97); wideband 250 borderline (5/0, p 0.062) | MISS at 250 |
| R5 | cliff between 1000 and 1250 | between 1500 and 2000 | MISS |
| R6 | B3 uses K_s = 1500; svd residual ~ -39.7 dB; dRes ~ +18 dB; P6 fails 1, passes 2 and 3; P1 dRes ~0 | K_s = 2000; svd -33.7 dB; dRes +10.9; P6 fails 1 only; P1 0 | K_s and svd floor MISS; pattern OK |
| R7 | fro error ~100x per 20 dB (1e-8 / 1e-4 / 1e-2 at 60 / 100 / 140); rank 20/20 everywhere; residual <= 1e-6 | fro 7e-8 / 1.7e-4 / 1.3 (!); rank 13/20 at 140 dB; residual <= 8e-8 | 60-120 dB OK; 140 dB MISS (error ~1, not 1e-2) |
| R8 | sigma_hat amplitude: noise only within +-0.6%, ~+1.2% at K = 4000, ~+0.4% at 20000 (power +2.5 / +0.8%); krylov +0.3..0.7% (K = 4000), +0.1..0.3% (20000), ~0 noise only; Part 1 bias shrinks with K | noise only +0.32% (median; seeds -0.5..+1.3); +1.41..+1.55%; +0.76..+0.81% (power +2.8..3.1 / +1.5..1.6%); krylov +0.74%, +1.02%, +0.88% noise only; shrinks: yes | direction OK; K = 20000 and krylov values MISS (krylov includes the GPS power, ~+0.9%) |

## 3. Mismatches

- **The P6 cliff sits at K_s ~1500-2000, not 1200.** A side check (12 wideband seeds, outside the committed script) put the weakest kept singular value of X[:, S] at only 3.10 / 3.27 / 3.54 dB above the sigma_hat-scaled MP edge at K_s = 1250 / 1500 / 2000, against the BBP prediction of 3.45 / 3.61 / 3.85 dB. The ~0.35 dB shortfall has two parts of similar size:
  - sigma_hat is biased high by +0.16..+0.20 dB in amplitude (+1.9..+2.3%). This is the D bias, larger at small K_s.
  - The spike sits 0.15-0.2 dB below its asymptotic BBP position even against the true sigma (finite N).
  - The threshold (3.42 dB) is crossed near K_s ~ 1800. The prediction used the asymptotic BBP formula with the true sigma; using the measured sigma_hat bias would have placed it there.
- **Condition 1 cannot be met by column sampling at K_s < K, by construction.** svd uses all K columns: its residual is ~10 log10(r/K), P6's ~10 log10(r/K_s). The spec's "passes from 1250" implicitly read the rule as "residual margin and detection" (conditions 2 and 3). By the rule as written, column sampling never "keeps detection"; at K_s = 2000 it keeps conditions 2 and 3 in all scenarios.
- **The svd residual floor in B3 is -33.7 dB, not -39.7.** The wideband jammer's sub-threshold DPSS components (l ~ 0.043, below the BBP threshold at every K) are never removed. They leave 10 log10(0.043/128) = -34.7 dB per entry independent of K, so svd improves with K only down to that floor. This is also why the B3 dRes is +10.9, not +18.
- **The fro cancellation at 140 dB is ~100x worse than my eps x JNR estimate.** The relative error reached ~1 (median) at 140 dB, and 6 of 20 seeds went negative (guarded: FloatingPointError). My estimate (eps x JNR ~ 1e-2) left out the accumulation factor of the two energies being subtracted. fro2 is a sum of N K = 5e5 terms, and sum theta^2 comes out of a K x m QR and an SVD; each carries rounding of ~1e2 x eps relative to the TOTAL energy (~1e14 x the bulk at 140 dB). The residual mode removes this entirely (3e-11).
- **The krylov sigma2 is not unbiased in noise only (+0.88%).** Unlike sigma_hat's median, it holds all the GPS energy (several satellites at -15..-20 dB SNR). With jammers the counted Ritz values also carry some noise energy (BBP: spikes sit above (1 + l) sigma^2 K), which lowers sigma2 at small K. That is why it rises from +0.74% (K = 4000) to +1.02% (K = 20000). This explains the spec's "grows with K": true for krylov, false for Part 1's sigma_hat.
- **B2: P4 counts one component more than svd on 17% of seeds** (P1 never does). P4 thresholds with the krylov sigma2, which sits ~2% below sigma_hat^2. A component just above the krylov threshold is then counted and removed (dRes -1.3 dB, better). The p3_01 interlacing argument ("Krylov can only undercount") assumes the same sigma, as p3_01 noted.
- **Detection at K_s = 250 (default) drops by a measurable amount**: 0.91 vs 0.97, McNemar p = 0.031. This is the first time the drop is statistically visible; p3_04's 20 seeds could not see it.

## 4. Decisions taken without asking

1. **Specs changed mid-task.** The user pasted revised p3_07 (P3 added to B1, K_s grid {250, 500, 1000, 1250, 1500, 2000}, P2 with K_s*) and part3_plan versions while the code was being read, before any run. Both spec files were updated to the pasted text, and the plan copy in private/ was replaced (main 2b2a759; private: first copy 5a0bebf, then the revised plan).
2. **The rule's open points were fixed in the committed section A before the run:**
   - P6 sampling: uniform, one draw per seed (rng [seed, K_s]), evd pipeline.
   - B3 K_s fallback chain.
   - B3 seeds: 100 if one seed <= 9 s.
   - Percentile method: numpy linear.
3. **C reference.** Besides the true noise, I added the svd tail at the same k (sum_{i>k} s_i^2 / ((N - k) K)) as the exact-arithmetic reference. It separates rounding error (what C is about) from the real bias (sub-threshold jammer energy, +2.1% at 140 dB). The decision came from a check while implementing, before the run.
4. **D cases.** Noise only (GPS on) at K = 4000 was added, to test where Part 1's "within 0.6%" came from. That number is not in any Part 1 note, summary JSON or commit message. The only Part 1 source is the helpers test "sigma_hat within 2% on noise only". The measured noise-only amplitude bias (+0.32%) is the reading consistent with "0.6%".
5. **Residual mode on an operator.** It uses one rmatmat with N columns (I - Q Q^H), not a dense X. That is fine for HankelOp at N = 128 and exact (test: equals dense to 1e-8).
6. **The cliff side check** (12 seeds, ad hoc, run while B2 was running) is reported in section 3. It is not in the committed script.

## 5. Limitations / bugs in frozen code

- No bug found in frozen code.
- **krylov_ranked's default sigma2_mode="fro" is unsafe from ~120 dB** (complex128): 8e-3 error at 120 dB, rank failures at 140 dB. Recommendation: make "residual" the default where the extra pass is affordable; that is a decision for Leon and Alon, so the default is unchanged.
- Condition 2 (-16 dB) is absolute. At L = 128 the svd residual itself is only -18.9 dB (beta = 0.256, more weak components), so the margin to the condition is small for every method there.
- 100 seeds resolve rates to ~0.03 (Wilson half-width at 0.97: ~0.04). Discordance counts are small everywhere except P6 at K_s = 250.

## 6. Tests

138 before, 143 after (+5 in tests/analysis/test_part3_paired.py). Full suite: 143 passed.

## 7. Slide takeaway

On 100 paired seeds, the cheap-rank Krylov routes (dense and FFT) and evd are indistinguishable from svd (dRes <= 0.002 dB, 0 discordant detections), and the residual-based noise estimate fixes Krylov to 140 dB. Column sampling never matches svd's residual (+4 to +13 dB, priced by BBP), and keeps the residual margin and detection only from K_s = 2000 of 4000.

## Appendix: rule, predictions and B5 answer as committed before the run (d4bff7e)

### A. Pre-registered rule (fixed before running; not changed afterwards)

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

### Predictions (before the run)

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

### B5 question (answered from p3_02_summary.json, before the run; no new measurement)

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

