# P1-04 Gaps: add subcommand `gap` to analysis/part1_spectrum.py (~1 h)

Read P1-00. Why: how well U is estimated, and how fast rSVD/Lanczos converge, depends on gaps, not on r alone.
- Davis-Kahan: sin(angle(U_hat_r, U_r)) <~ ||E|| / (sigma_r - sigma_{r+1}).
- rSVD with q power iterations, oversampling p: error of direction k ~ (sigma_{r+p+1} / sigma_k)^(2q+1).

## Experiment A: gaps vs accuracy
Scenarios: narrow only, wide only, default, wide 1 MHz at JNR {30, 45, 60, 75} dB. 20 seeds.
Per run at r = r_true: gap_dB = 20 log10(s_r / s_{r+1}); consecutive gaps for all k <= r;
largest principal angle between SVD U_r (from X) and meta U_true (`scipy.linalg.subspace_angles`).

## Experiment B: rSVD (Halko-Martinsson-Tropp), add `rsvd(X, k, p, q)` to common.py
Complex Gaussian Omega (K x (k+p)), Y = X Omega, q power iterations with QR re-orthonormalization each step,
B = Q^H X, svd(B). Grid p in {5, 10}, q in {0, 1, 2}, k = r_true; scenarios narrow, wide, default.
Measure: max relative error of s_1..s_r; largest angle to SVD U_r; residual_jnr_db (rSVD U) minus (SVD U).

## Figure fig4_gaps
Left: consecutive gaps (dB) vs index for narrow / wide / default. Middle: sin(largest angle to U_true) vs gap_dB,
all runs. Right: residual difference rSVD - SVD vs q, one line per (scenario, p).

## Output
`results/gap_summary.json`: which scenarios need q >= 1 for rSVD to match SVD within 1 dB of residual.
