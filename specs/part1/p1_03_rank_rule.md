# P1-03 Blind rank rule: analysis/part1_rank_rule.py (main step, ~2-3 h)

Read P1-00. Goal: r from X only, sigma unknown.

## Rules
1. `mp_median`: r = #{s > (1+margin) * sigma_hat * sqrt(K) * (1+sqrt(beta))}, sigma_hat with r=0.
2. `mp_iter`: same, re-estimate sigma_hat with the current r, repeat to a fixed point (<= 5 iterations).
3. `oracle_mp`: rule 1 with the true sigma (best case for sigma estimation).
4. `mdl`: Wax-Kailath MDL on eigenvalues of X X^H/K (classic array-processing baseline; assumes independent
   snapshots, columns here overlap, note it).
5. `max_gap`: argmax of log(s_k/s_{k+1}) over k < N/2 (expected to find only the first big drop).

## Step A: margin
Smallest margin giving <= 1% false detections on 200 noise-only seeds. Report it.

## Step B: GPS check (do before the grid)
No jammers, K = 4000 and K = 1e5, 20 seeds: count by rule 1 and the gps_loss_db it causes if projected.
Prediction: GPS spikes ell ~ 0.16; edge sqrt(beta) = 0.18 at K=4000 (invisible) but 0.036 at K=1e5 (several
GPS directions may be counted as jammer and projected out).

## Step C: scenario grid
~30 scenarios: narrow jammers 0..3, wide 0..2, B in {0.5, 1, 2} MHz, JNR in {30, 45, 60, 75} dB,
angles random >= 5 deg apart (fixed per scenario by a scenario seed), K in {4000, 20000}. 20 seeds each.
Per run and rule: r_hat - r_true.

## Step D: cost of a wrong r
Per run, project with SVD U_r for r = r_true + d, d in -4..+12: residual_jnr_db, gps_loss_db, detect.
Expect: too small = jammer left, detection fails (expensive); too large = small GPS loss (cheap while r << N).

## Figures
- fig2_rank_rule: left, histogram of r_hat - r_true per rule; right, detection rate and median residual per rule.
- fig3_cost: residual_jnr_db, gps_loss_db and detection rate vs d (mean + band).

## Output
`results/rank_rule_summary.json`: per rule P(under), P(exact), P(over), detection rate, mean gps_loss_db;
chosen margin; GPS-check counts. Export `estimate_rank(X) -> r` (recommended rule) for Part 2 to import.
