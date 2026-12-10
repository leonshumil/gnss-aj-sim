# P1-01 Helpers: analysis/common.py + tests (~1 h)

Read P1-00 first.

## Functions
1. `run(cfg, seed) -> out`: calls `simulate` with the seed set the way `sim` expects.
2. `svals(X)`: svdvals, descending.
3. `mp_quantile(beta, p)`: x = s^2/(sigma^2 K) follows the MP law on [a, b], a,b = (1 -+ sqrt(beta))^2,
   density sqrt((b-x)(x-a)) / (2 pi beta x). Solve CDF(x) = p with `scipy.integrate.quad` + `brentq`.
4. `mp_edge(beta) = 1 + sqrt(beta)` (normalized singular-value units).
5. `sigma_hat(s, N, K, r=0)`: treat s[r:] as the N-r smallest of N noise values:
   sigma_hat = median(s[r:]) / sqrt(K * mp_quantile(N/K, (N-r)/(2N))).
6. `predicted_spikes(cfg) -> list of ell` (formulas in P1-00; DPSS via
   `scipy.signal.windows.dpss(L, NW, Kmax=L, return_ratios=True)`). First check in `sim` how jammers are generated;
   if the wideband PSD is not flat, use eigenvalues of the actual L x L Toeplitz autocorrelation instead.
7. `predicted_count(ells, beta)` = #{ell > sqrt(beta)}; `predicted_sdb(ell, beta)` = 10 log10((1+ell)(1+beta/ell)),
   NaN when ell <= sqrt(beta).
8. `savefig(fig, name)`, `cache(name, fn, replot)`, `parse_args()` (--seeds, --quick, --replot).

## Tests (tests/analysis/test_common.py), all must pass
- mp_quantile median: -> 1 as beta -> 0; matches Monte Carlo of iid complex Gaussian N x K within 1%.
- Noise only (no jammers; GPS off if cfg allows, else note it), 20 seeds: mean s_1/(sigma sqrt K) within 2% of
  1+sqrt(beta), and sigma_hat within 2% of true sigma. This checks MP still holds when X columns overlap (Hankel).
  If it fails, report the measured edge; do not tune silently.
- Default cfg: predicted_sdb of the top 10 spikes within 0.5 dB of the reference list in P1-00, the 11th within 2 dB;
  predicted_count == 11.
