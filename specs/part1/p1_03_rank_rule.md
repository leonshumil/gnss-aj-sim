# P1-03 Blind rank rule: analysis/part1_rank_rule.py (main step, ~2-3 h)

Read P1-00. Goal: r from X only, sigma unknown.

Known from P1-02: GPS at -20 dB is NOT invisible. `predicted_spikes(cfg)` (Toeplitz route) gives GPS spikes
ell = 0.30 / 0.27 / 0.22, all above sqrt(beta) = 0.18 at K = 4000 (about edge + 0.16 dB). A rule that counts
everything above the MP edge counts 1-2 GPS directions as jammer and projects them out.

## Rules
1. `mp_median`: r = #{s > (1+margin) * sigma_hat * sqrt(K) * (1+sqrt(beta))}, sigma_hat with r=0.
2. `mp_iter`: same, re-estimate sigma_hat with the current r, repeat to a fixed point (<= 5 iterations).
3. `oracle_mp`: rule 1 with the true sigma (best case for sigma estimation).
4. `mdl`: Wax-Kailath MDL on eigenvalues of X X^H/K (classic array-processing baseline; assumes independent
   snapshots, columns here overlap, note it).
5. `max_gap`: argmax of log(s_k/s_{k+1}) over k < N/2 (expected to find only the first big drop).
6. `mp_db_margin`: count s above edge + m dB, m in {0, 0.25, 0.5, 1, 2, 3, 5} (sigma_hat from the `mp_iter`
   fixed point with that threshold). Report the curve (P(under/exact/over), detection rate vs m).

## Step A: margin
Smallest margin giving <= 1% false counts, calibrated on GPS-on, jammer-off runs (200 seeds; any count > 0 is
false since r_true = 0). Also calibrate on noise-only runs (jammers and GPS off). Report both margins
(fraction and dB); use the GPS-on margin in rules 1-3. Calibrate at every K used in the grid.

## Step B: GPS check (do before the grid)
No jammers, K = 4000 and K = 1e5, 20 seeds: count by rule 1 (calibrated margin and margin 0), and for r = 1..3
project out the top r SVD directions of X (these are GPS-only directions: jammer off) and report gps_loss_db
and detection rate (r = 0 as reference).

## Safe window (from `predicted_spikes`, per scenario)
[GPS top spike dB, weakest visible jammer spike dB], both relative to the MP edge. A dB-margin rule can separate
jammers from GPS only inside this window. Report scenarios where it closes (weakest jammer spike below GPS top).

## Step C: scenario grid
~30 scenarios: narrow jammers 0..3, wide 0..2, B in {0.5, 1, 2} MHz, JNR in {30, 45, 60, 75} dB,
angles random >= 5 deg apart (fixed per scenario by a scenario seed), K in {4000, 20000}. 20 seeds each.
Per run and rule: r_hat - r_true.

## Step D: cost of a wrong r
Per run, project with SVD U_r for r = r_true + d, d in -4..+12: residual_jnr_db, gps_loss_db, detect.
Expect: too small = jammer left, detection fails (expensive); too large = small GPS loss (cheap while r << N).
Separate "extra direction is GPS" from "extra direction is noise": for k = 1..12 log the overlap of the
(r_true+k)-th SVD direction u with the true GPS subspace G (||G^H u||^2; ~3/N for a noise direction).
For GPS spikes (jammer off), compare measured cos^2 between the k-th SVD vector and the k-th true GPS direction
with the BBP prediction (1 - beta/ell^2) / (1 + beta/ell); expected ~0.59 / 0.50 / 0.30 at K = 4000.

## Figures
- fig2_rank_rule: left, histogram of r_hat - r_true per rule; right, detection rate and median residual per rule.
- fig2b_db_margin: the mp_db_margin curve vs m.
- fig3_cost: residual_jnr_db, gps_loss_db and detection rate vs d (mean + band); GPS overlap of the
  (r_true+k)-th direction vs k.

## Output
`results/rank_rule_summary.json`: per rule P(under), P(exact), P(over), detection rate, mean gps_loss_db;
both margins; mp_db_margin curve; GPS-check counts and losses; safe windows (closed ones listed);
GPS overlap and BBP cos^2 (measured vs predicted). Export `estimate_rank(X) -> r` (recommended rule) for Part 2.
