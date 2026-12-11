# x_02 Correlated (coherent) jammers (step report)

## Predictions (written and committed BEFORE any x_02 run)

Setup: M = 8, L = 16, K = 4000 (beta = 0.032), default GPS (PRN 1, 10 deg, -20 dB, Doppler 1 kHz), 20 seeds per
scenario. Rule: estimate_rank, margin m = 3.42 dB, i.e. a spike is counted if ell >= ell_thr = 2.00 (asymptotic
BBP: (1 + ell)(1 + beta / ell) >= (1 + sqrt beta)^2 10^(m/10)). Wideband 60 dB, 1 MHz: predicted DPSS spikes
ell_k = M JNR (fs/B) lambda_k = 3.2e7, 3.19e7, 3.08e7, 2.32e7, 8.7e6, 1.27e6, 9.1e4, 4.0e3, 124, 2.72, 0.043, ...
(Part 1 formula): 10 above ell_thr. Numbers below come from that formula and sim.array.delays; nothing has been run.

**P1 (C1, rank): a coherent wideband pair has the rank of ONE wideband jammer.**
- Coherent pair: estimate_rank median **10**, r_true 10 (spec sanity run: 10).
- Incoherent pair: estimate_rank median **20**, r_true 20.
- Single wideband jammer at -40 deg: **10**.
- The coherent spikes are the single jammer's times the array gain |a(30) + a(-40)|^2 / M = 2.25 (|a1^H a2| / M =
  0.125), i.e. **+3.5 dB** on every spike. That does not add a component (the 11th, ell = 0.043, becomes 0.097, still
  far below 2.0).

**P2 (C1, detection): coherent is no worse than incoherent.**
- Detection rate (svd and evd, identical seed by seed) **0.95-1.00** for all three variants; the Wilson CIs overlap.
- Residual (svd): coherent ~ single jammer (same subspace dimension, BBP angle set by the weakest kept spike, which
  is 3.5 dB stronger: residual a few dB lower than single). Incoherent: ~ single (two independent copies of the same
  structure). GPS loss: incoherent removes 20 directions vs 10, so a slightly larger loss (~0.1-0.3 dB more).

**P3 (C2, rank vs 1 - rho^2): falls one component at a time from 20 to 10.**
Predicted estimate_rank = 10 (A + B_c combined) + number of B_i DPSS spikes with ell_k (1 - rho^2) >= 2.0:

| 1 - rho^2 | 1 | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 1e-10 | 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| estimate_rank | 20 | 19 | 18 | 18 | 17 | 16 | 15 | 14 | 10 | 10 | 10 | 10 |
| r_true (ell > 1) | 20 | 19 | 19 | 18 | 17 | 16 | 16 | 14 | 10 | 10 | 10 | 10 |

- The step from 14 to 10 between 1e-7 and 1e-8 is the 4 strong, nearly equal DPSS spikes (3.2e7 ... 2.3e7) dropping
  together. Spec sanity (seed 0, r_true): 20, 19, 18, 17, 15, 10, 10 at 1, 1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 0: matches
  except 15 vs 16 at 1e-6 (the 6th spike, ell 1.27e6 x 1e-6 = 1.27, sits just above 1).
- Emulation check (seed 0): measured |corr(B stream, A base)| = rho to within ~0.03 (sample correlation of
  independent 1 MHz noise over 4000 samples ~ 1/sqrt(1000)).

**P4 (C2, detection vs 1 - rho^2): flat.** Detection 0.95-1.00 at every 1 - rho^2, CIs overlapping. A B_i component is
dropped only when its spike is below ~2 (3.4 dB over the edge), i.e. at the noise level, so leaving it costs nothing.

**P5 (C3, narrowband rank vs df): rank 2 down to df ~ 0.1-1 Hz.**
- Window T = K / fs = 1 ms. 1 - |rho| = (pi df T)^2 / 6: 1.6e-10, 1.6e-8, 1.6e-6, 1.6e-4 at df = 0.01, 0.1, 1, 10 Hz;
  1 at 1000 Hz (Dirichlet zero).
- Second spike ell_2 = M L JNR (1 - |rho|)(1 - |c|^2), c = 0.125: 0.02 / **2.07** / 207 / 2.1e4 / 1.3e8.
- estimate_rank: **1** at df = 0 and 0.01 Hz; **df = 0.1 Hz is on the threshold** (2.07 vs 2.00: 3.51 vs 3.42 dB), so rank
  2 on roughly half the seeds, fewer because sigma_hat is biased high (p3_07 D: +1.4 % amplitude, -0.12 dB);
  **2** at df >= 1 Hz. r_true (ell > 1): 1 / 1 / 2 / 2 / 2 / 2.
- Detection flat (0.95-1.00): the uncounted second component at df <= 0.1 Hz is at the noise level.

**C4 (coherent wideband pair, A at -40 deg, B at -40 + sep, sep = 5 / 20 / 70 deg; GPS at 10 deg is >= 30 deg away).**
- Rank 10 at every separation (one source). The array gain |a1 + a2|^2 / M = 3.27 / 2.32 / 2.25 (+5.1 / +3.7 / +3.5 dB)
  changes the spike heights, not the count. Detection 0.95-1.00.
