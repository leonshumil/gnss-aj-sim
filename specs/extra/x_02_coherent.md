# x_02: correlated (coherent) jammers (read x_00 first)

Brick asked (18 Nov) how A depends on "correlation between jammers". Not tested so far. `sim` supports it:
jammers with the same `Jammer.group` share one base waveform (same kind, offset_hz, bw_hz required).
NOTE: a sim narrowband jammer is a pure CW tone (only phase0 is random). Two tones at the SAME frequency are always
coherent, with or without `group`. For narrowband, correlation = frequency separation.

## Physics (predictions)
- Coherent pair, one waveform s through two channels: x = (h1 + h2) * s, a single source. Narrowband: the space-time
  vector is (g1 a1 + g2 a2) (x) t(f0) -> rank 1. Wideband: inter-element delays (~ns) << 1/fs (250 ns), so
  P1 rank = rank of ONE wideband jammer, not double. The null removes the combined subspace and uses fewer DOF,
  so P2 detection no worse than incoherent. (MUSIC-type DOA fails on coherent sources; nulling needs no DOA.)
- Partial correlation rho (wideband): B = rho-part coherent with A + uncorrelated part with
  JNR_i = JNR + 10 log10(1 - rho^2). The uncorrelated part has its own DPSS spikes l_k ~ M JNR_i (fs/B) lambda_k
  (Part 1 formula); they drop below the 3.42 dB margin ONE BY ONE as 1 - rho^2 shrinks (weakest lambda_k first).
  P3 rank falls gradually from 2r_w to r_w, reaching r_w near 1 - rho^2 ~ 1e-8 at 60 dB.
  P4 detection stays flat: a dropped component is at the noise level when it drops.
- Narrowband frequency separation df over window T = K/fs: tone correlation |rho| = |Dirichlet(pi df T)|,
  1 - |rho| ~ (pi df T)^2 / 6. P5 rank 2 down to df ~ 0.1-1 Hz at 60 dB (spike M L JNR (1 - |rho|) vs margin).

Sanity run (seed 0, r_true, done in chat): wide incoherent 20, wide coherent 10, one wide 10; narrow same-f 1
(with or without group), df = 1 Hz -> 2. Partial (wide): 1 - rho^2 = 1, 1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 0 ->
r_true 20, 19, 18, 17, 15, 10, 10.

## Scenarios (M=8, L=16, K=4000, GPS PRN 1 at 10 deg, -20 dB, 20 seeds each)
- C1 wideband pair 30 / -40 deg, 60 dB, 1 MHz: incoherent vs group=1; plus the single wideband jammer at -40 as reference.
- C2 partial correlation, wideband. At 30 deg: A (group 1, 60 dB). At -40 deg: B_c (group 1, JNR 60 + 10 log10 rho^2)
  and B_i (no group, JNR 60 + 10 log10(1 - rho^2)). 1 - rho^2 in {1, 1e-1, ..., 1e-10, 0}.
  Check the emulation on one seed: measured correlation of the B stream with A's base waveform vs rho.
- C3 narrowband, 30 / -40 deg, 60 dB, offsets 0.2 MHz and 0.2 MHz + df, df in {0, 0.01, 0.1, 1, 10, 1000} Hz.
- C4 (if time) coherent wideband pair, angle separation 5, 20, 70 deg.

## Per scenario and seed
estimate_rank r, r_true, find_U_ranked svd and evd: residual_jnr_db, gps_loss_db, detection (row 0).
Spectrum (dB over MP edge) for C1 (three variants), seed 0.

## Outputs
`analysis/figs/x_02_spectra.{png,pdf}` (C1), `x_02_partial.{png,pdf}` (C2: rank, r_true and detection rate vs
1 - rho^2, predicted spike heights vs margin), `x_02_narrow.{png,pdf}` (C3), `analysis/results/x_02_summary.json`,
report with P1-P5 vs measured. Add a short "Coherent jammers" section to `private/notes/part1_findings.md`.
Commit "x_02: coherent and partially correlated jammers".
