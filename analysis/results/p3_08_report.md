# p3_08 Wrap-up: cliff provenance, cost of sigma2_mode="residual", notes for Alon (step report)

## Predictions (written and committed BEFORE any p3_08 run)

### A. Cliff side check (20 seeds, wideband, K_s in {1250, 1500, 1750, 2000}, uniform sampling rng [seed, K_s])
Quantity per seed: the weakest kept singular value s_r of X[:, S] (r = svd pipeline rank on the full X of that seed,
median 10) in dB above the sigma_hat-scaled MP edge, 20 log10(s_r / (sigma_hat sqrt(K_s) (1 + sqrt(beta)))), beta = N / K_s,
sigma_hat = Part 1 sigma_hat on X[:, S] at estimate_rank's fixed point. Threshold m = 3.42 dB (rule_margin).
- (a) asymptotic BBP, true sigma: 10 log10[(1 + l_r)(1 + beta / l_r) / (1 + sqrt beta)^2], l_r = 2.719 (weakest kept
  predicted wideband spike): **3.45 / 3.61 / 3.74 / 3.85 dB** at K_s = 1250 / 1500 / 1750 / 2000 (computed from the
  formula, not measured). Crossing at **K_s ~ 1200** (p3_07: 1199).
- (b) = (a) - 20 log10(sigma_hat / sigma), with the sigma_hat bias measured on X[:, S] at each K_s.
  - Spec prediction: (b) crosses 3.42 dB at **K_s ~ 1800**.
  - My prediction differs. p3_07's 12-seed side check put the sigma_hat amplitude bias at +0.16..+0.20 dB, about HALF of
    the 0.35 dB shortfall; the other half was the finite-N spike shortfall against the true sigma. So (b) is
    ~3.27 / 3.43 / 3.56 / 3.67 dB, and the **(b) crossing is at K_s ~ 1500 (1400-1600)**, not 1800. Using sigma_hat bias
    alone explains about half of the gap between 1200 and the measured cliff. The p3_07 report's sentence "using the
    measured sigma_hat bias would have placed it there [~1800]" overclaims and will be corrected if this holds.
- Measured (sigma_hat-scaled) median: ~3.10 / 3.27 / 3.41 / 3.54 dB; **measured crossing K_s ~ 1750-1800**.
- Against the true sigma (finite-N shortfall alone): median 0.1-0.25 dB below (a) at every K_s.
- Fraction of seeds with rank(X[:, S]) < svd rank: ~0.95 / ~0.7 / ~0.4 / ~0.15 (p3_07 B1 wideband: 0.98 / 0.70 / - / 0.18).
- sigma_hat amplitude bias on X[:, S]: +2.3 / +2.1 / +2.0 / +1.9 % (shrinks slowly with K_s; p3_07 D: +1.41 % at K = 4000).

### B. Cost of sigma2_mode="residual" (krylov_ranked alone, rank + U; default scenario, seeds 0-2, b = kr_b(N) = 32,
q = 2, p = 10; load gate, warm-up + 5 interleaved repeats, median per seed, median over seeds; ratio residual / fro)
Mechanics (part3_rank.py): residual_energy is computed once per Krylov run, on Q with b (q + 1) = 96 columns (192 after
a saturation rerun at b = 64). Krylov itself is 2q + 2 = 6 passes with b columns per run, plus QR/SVD.
- Dense: X - Q (X^H Q)^H is two products with 96 columns (~ 6 b-column passes) plus an N x K subtraction and fro2.
  - Spec prediction: +10-20 %.
  - My prediction: **+40-80 % at default size (N = 128)**. At L = 128 (N = 1024), saturation means two runs
    (b = 32, then 64) and two residuals, so again ~+1 Krylov run of matmul work: **+50-100 %**.
- HankelOp: one rmatmat with N columns vs the Krylov 6 x b column-passes.
  - Default: 128 vs 192 column-passes, **+50-90 %** (spec: +50-100 %).
  - L = 128: 2 x 1024 columns (two runs) vs 6 x 32 + 6 x 64 = 576, **+200-400 %** (x 3-5).
- Decision 10 (plan): "residual if cost < 20 %": predicted outcome **fro stays default**, with the stated validity
  range (to ~100 dB; 8e-3 error at 120 dB).
