# P1-00 Shared context: PHASE SWITCH to Part 1 (analysis). Read first, every step.

## What changed
- The simulator phase is DONE. `sim/` is frozen at master 072d57f (59 tests). It is now a library we import.
- We now start **Part 1: analysis of X**. Different code, different folder, different goal.
- Do NOT edit `sim/`, its tests, `app.py`, or `specs/00..10`. Do NOT work on pending simulator items (v0.2.2,
  README, true_subspace via QR). If you find a simulator bug: stop, describe it, do not fix it.
- Work on branch `part1-analysis`. New code only in `analysis/`; figures `analysis/figs/`; cached results
  `analysis/results/`; tests `tests/analysis/`.

## Part 1 goal (one sentence)
A receiver sees only X. Find a rule that picks r (how many jammer directions to remove) from X alone, measure how
often it is wrong and what that costs, and measure the gaps that will make Part 2 algorithms hard.

## Simulator interface (read `sim/` for exact names, do not guess)
`simulate(cfg, return_parts=True, floor_db=0.0) -> {X, XJ, XG, XW, S, meta{U_true, r_true, code_delay, floor_db, cfg}}`
`sim.metrics`: project, detect, residual_jnr_db, gps_loss_db, max_angle. `sim.provenance.stamp()`.
Default: M=8 ULA, L=16, K=4000, fs=4 MHz; J1 narrow 30 deg 60 dB; J2 wide -40 deg 60 dB 1 MHz; GPS 10 deg -20 dB.
X is N x K, N = M*L = 128, beta = N/K.

## Rules
- Every number over >= 20 seeds (`--seeds 20` default, `--quick` = 3 seeds). Plot mean and 10-90% band.
- Detection = rate over seeds (single runs miss ~2% even without a jammer).
- Grade with residual_jnr_db, gps_loss_db, detection rate. max_angle only if r == r_true. Never jammer_capture.
- Cache per-seed results in `analysis/results/<name>.npz`; `--replot` redraws without simulating.
- Every figure: provenance stamp in a footer, saved as PNG and PDF.
- Singular values via `scipy.linalg.svdvals(X)` (course rule: avoid X X^H when not needed). For experiments that also
  need U, `sim.truth.qr_svd(X)` is allowed (TSQR + SVD of R, no X X^H; matches svdvals to ~1e-16).

## Units and theory (implemented in P1-01)
- sigma^2 = noise power per sample. dB of s_k = 20 log10(s_k / (sigma sqrt K)).
- Spike strength ell (excess eigenvalue over noise, units of sigma^2): narrowband ell = M*L*JNR;
  wideband (flat band B) ell_k = M*JNR*(fs/B)*lambda_k, lambda_k = DPSS ratios of (L, NW = L*B/(2 fs)).
- Noise edge (Marchenko-Pastur): top noise s = sigma sqrt(K) (1 + sqrt(beta)).
- A spike is visible iff ell > sqrt(beta); its expected size: (s/(sigma sqrt K))^2 = (1+ell)(1+beta/ell).
- Checked offline at seed 0: predicts 81.1, 75.1, 75.0, 74.9, 73.7, 69.4, 61.0, 49.6, 36.1, 21.0, 5.8 dB, count 11.
