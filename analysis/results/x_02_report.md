# x_02 Correlated (coherent) jammers (step report)

Status: DONE.
- Predictions P1-P5 (+ C4) committed before any run: 9b4b8c3.
- Raw run from clean commit 95ab1e5. Figures and summary re-plotted (`--replot`, same raw data) at clean commit
  3d01007, which adds the post-hoc overlap correction (labelled post-hoc) and moves a legend.
- 24 scenarios x 20 seeds; seeds 0-19 shared, so noise and GPS are paired across scenarios. No timing.

## 1. Built
- `analysis/extra_coherent.py`: scenario builders (`c1_jammers`, `partial_jammers`, `narrow_jammers`, `c4_jammers`,
  `config`), `measured_corr` (emulation check from sim.signals.jammer_streams), `array_gain`, `height_db`,
  `kept_count`, `tone_corr`, and the post-hoc `orth_fraction`.
- `analysis/x_02_coherent.py`: C1-C4. Per scenario and seed: r_true, find_U_ranked svd and evd (rank =
  estimate_rank on their singular values), residual_jnr_db, gps_loss_db, detection on row 0. Supports `--replot`.
  - Outputs: `x_02_spectra`, `x_02_partial`, `x_02_narrow` (PNG + PDF), `analysis/results/x_02_summary.json`.
- `tests/analysis/test_extra_coherent.py`: 7 tests (C2 endpoints; measured correlation = rho at 0, 0.5, 1; tone
  correlation; predicted counts and array gain; coherent pair r_true = single, incoherent = 2x; same-frequency tones
  rank 1).
- `private/notes/part1_findings.md`: new section 5 "Coherent jammers".

## 2. Results and predictions vs measured

svd and evd give the same rank and the same detection on every seed of every scenario.

**C1 (wideband pair 30 / -40 deg, 60 dB, 1 MHz)**

| variant | r_true | estimate_rank median [min, max] | detection [Wilson 95%] | residual (dB) | GPS loss (dB) |
|---|---|---|---|---|---|
| incoherent | 20 | 20 [19, 20] | 0.95 [0.76, 0.99] | -22.7 | -0.21 |
| coherent (group 1) | 10 | 10 [10, 10] | 0.90 [0.70, 0.97] | -25.2 | -0.17 |
| single (-40 deg) | 10 | 10 [10, 10] | 1.00 [0.84, 1.00] | -25.7 | -0.04 |

- Spectrum, seed 0: coherent spikes are the single jammer's +3.52 dB (top spikes; predicted +3.5 dB from |a1 + a2|^2 / M
  = 2.25); the 10th rises 4.1 -> 6.9 dB; the 11th stays at the edge.
- Failing seeds: incoherent {14}, coherent {14, 17}, single none. Coherent vs incoherent: 1 discordant seed (McNemar
  p = 1); coherent vs single: 2/0 (p = 0.5).

**C2 (partial correlation, wideband)**

| 1 - rho^2 | 1 | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 1e-10 | 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| predicted rank (before run) | 20 | 19 | 18 | **18** | 17 | 16 | 15 | **14** | 10 | 10 | 10 | 10 |
| post-hoc rank (x 0.44 overlap) | 20 | 19 | 18 | 17 | 17 | 16 | 15 | 10 | 10 | 10 | 10 | 10 |
| estimate_rank median | 20 | 19 | 18 | 17 | 17 | 16 | 15 | 10 | 10 | 10 | 10 | 10 |
| r_true median | 20 | 19 | 18 | 18 | 17 | 16 | 15 | 14 | 10 | 10 | 10 | 10 |
| detection (svd = evd) | 0.85 | 0.90 | 0.90 | 0.90 | 0.95 | 0.95 | 0.95 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 |
| residual (dB) | -23.1 | -22.7 | -20.8 | -17.5 | -22.6 | -21.5 | -20.8 | -13.3 | -21.3 | -24.6 | -25.1 | -25.2 |

- Every detection CI overlaps every other (widest [0.64, 0.95] at 1, narrowest [0.76, 0.99]).
- Emulation check (seed 0): measured |corr(B, A)| = 0.0305 / 0.9479 / 0.9950 / 0.99950 ... at rho = 0 / 0.9487 /
  0.99499 / 0.99950 ...; equal to rho to <= 1e-3 from 1 - rho^2 = 1e-1 down (sample-correlation floor ~0.03 at rho = 0).

**C3 (narrowband tones 30 / -40 deg, 60 dB, 0.2 MHz and 0.2 MHz + df)**

| df (Hz) | 0 | 0.01 | 0.1 | 1 | 10 | 1000 |
|---|---|---|---|---|---|---|
| predicted ell_2 / rank | 0 / 1 | 0.02 / 1 | 2.07 / 1-2 (on threshold) | 207 / 2 | 2e4 / 2 | 1e8 / 2 |
| estimate_rank median [min, max] | 1 [1, 1] | 1 [1, 1] | 1 [1, 2], rank 2 on 9/20 | 2 | 2 | 2 |
| r_true | 1 | 1 | 2 | 2 | 2 | 2 |
| detection | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| residual (dB) | -36.9 | -34.5 | -18.3 | -34.2 | -34.1 | -34.5 |

**C4 (coherent wideband pair, A at -40 deg, B at -40 + sep)**: rank 10 [10, 10] at sep = 5 / 20 / 70 deg; detection
1.00 / 1.00 / 0.90; GPS loss -0.01 / -0.03 / -0.17 dB; residual -24.7 / -25.1 / -25.2 dB.

**Predictions vs measured**

| # | Prediction (before the run) | Measured | Verdict |
|---|---|---|---|
| P1 | coherent pair rank = one wideband jammer (10); incoherent 20; single 10; coherent spikes +3.5 dB | 10 / 20 [19, 20] / 10; +3.52 dB | OK |
| P2 | coherent no worse than incoherent; all detection 0.95-1.00, CIs overlap | coherent 0.90, incoherent 0.95, single 1.00; 1 discordant seed (p = 1); CIs overlap | OK ("no worse" holds; level 0.90 just below the range, from 2 seeds) |
| P2 residual | coherent a few dB below single; incoherent ~ single | coherent -25.2 vs single -25.7 (+0.5); incoherent -22.7 (+3.0) | MISS (both) |
| P2 GPS loss | incoherent 0.1-0.3 dB more than single | -0.21 vs -0.04 (+0.17) | OK |
| P3 | rank 20, 19, 18, 18, 17, 16, 15, 14, 10, 10, 10, 10 | 20, 19, 18, 17, 17, 16, 15, 10, 10, 10, 10, 10 | 10/12 points; MISS at 1e-3 (17 vs 18) and 1e-7 (10 vs 14); the post-hoc overlap factor gives 12/12 |
| P3 r_true | 20, 19, 19, 18, 17, 16, 16, 14, 10, ... | 20, 19, 18, 18, 17, 16, 15, 14, 10, ... | 10/12 (the spec's sanity run had 15 at 1e-6, as measured); post-hoc 12/12 |
| P3 check | measured corr = rho within ~0.03 | <= 1e-3 from 1e-1 down; 0.03 at rho = 0 | OK |
| P4 | detection flat, 0.95-1.00 | flat 0.85-0.95, all CIs overlap | flat: OK; level: MISS by 1-2 seeds (seeds 14, 17, not rho) |
| P5 | rank 1 at df = 0, 0.01; ~half at 0.1 (fewer, sigma_hat bias); 2 from 1 Hz; detection flat | 1, 1, 9/20 at 0.1, 2, 2, 2; detection 1.00 everywhere | OK |
| C4 | rank 10 at every separation; detection 0.95-1.00 | 10 / 10 / 10; 1.00 / 1.00 / 0.90 | OK (0.90 = the C1 coherent geometry, same 2 seeds) |

## 3. Mismatches
- **P3 at 1e-3 and 1e-7: the uncorrelated part shares its direction with the coherent source.** B_i arrives at
  -40 deg, as does B_c, and A + B_c is one source with spatial vector v = a(30) + rho a(-40). Only the part of a(-40)
  orthogonal to v, 1 - |v^H a(-40)|^2 / (|v|^2 M) = 0.44 (0.98 at rho = 0), forms a separate spike; the rest lies in
  the subspace already removed. Applying that factor to the Part 1 spikes (post-hoc, after the run):
  - at 1e-7 the four strong DPSS spikes become ell ~ 1.0-1.4 (< 2.0) instead of 2.3-3.2: rank 10, not 14;
  - at 1e-3 the 8th spike becomes 1.8 (< 2.0): 17, not 18;
  - the same factor reproduces r_true at all 12 points (it counts ell > 1: 18 at 1e-3, 14 at 1e-7, 15 at 1e-6).
  The before-run prediction treated B_i as if orthogonal to the strong subspace.
- **Detection level 0.85-0.95, not 0.95-1.00, in the scenarios with a jammer at 30 deg.** The same seeds (14, 17)
  fail in every configuration with a component at 30 deg (C2 at 1 - rho^2 = 1, the incoherent pair with another B
  waveform, also fails seed 2); no seed fails with only
  -40 deg jammers (single, C4 at 5 / 20 deg). 30 deg is 20 deg from the GPS satellite at 10 deg: the GPS overlap of
  a(30) is 0.044 vs 0.009 for a(-40), and the GPS loss follows (-0.17..-0.21 vs -0.01..-0.04 dB). This is geometry,
  not correlation: coherent vs incoherent differ by one seed.
- **P2 residual.** Incoherent is 3.0 dB worse than single: two jammers, two sets of leaking weak components (x 2 =
  +3 dB). Coherent is 0.5 dB worse than single, not better: the array gain raises the weakest kept spike (smaller
  BBP angle) but also every leaking component's power by 3.5 dB; the two roughly cancel.
- **C2 residual dips (-17.5 dB at 1e-3, -13.3 dB at 1e-7)** are the uncounted B_i components (post-hoc ell ~ 1.0-1.8,
  just below the rule): (1.40 + 1.39 + 1.35 + 1.02) / 128 = -13.9 dB per entry at 1e-7, measured -13.3. Detection is unchanged there (0.90), so leaving
  a component with ell < 2 costs nothing, as P4 said; "at the noise level" is "within ~2 dB of it".

## 4. Decisions taken
1. **Zero-amplitude jammers instead of removing them.** At 1 - rho^2 = 1 (B_c) and 0 (B_i) the jammer is kept with
   JNR = -inf dB (sim: db2amp(-inf) = 0). sim draws jammer i from rngs["jam"][i], so removing one would change the
   other jammers' waveforms between neighbouring points.
2. **GPS** = default_config's satellite (PRN 1, 10 deg, -20 dB, Doppler 1 kHz); detection at the true code delay, row 0.
3. **C4 geometry:** A at -40 deg, B at -40 + sep, so the GPS at 10 deg stays >= 30 deg away; sep = 70 puts B at 30 deg
   (the C1 coherent geometry, a cross-check: identical results).
4. **"Rank" = estimate_rank inside find_U_ranked** (svd and evd singular values; identical everywhere). Spectra in dB
   over the MP edge use the true unit noise, not sigma_hat.
5. **Post-hoc correction shown, labelled.** The overlap factor (orth_fraction) is added to the C2 figure (dashed,
   "post-hoc") and to the JSON under predictions.C2.*.posthoc_*; the before-run prediction is unchanged.
6. **Emulation check** on antenna 0: correlation between A's stream and B_c + B_i's summed stream, built with
   sim.signals.jammer_streams and the other jammers zeroed.

## 5. Limitations
- 20 seeds: Wilson half-widths ~0.1-0.15, so 0.85 vs 0.95 is 2 seeds. The level differences are geometry (seeds 14, 17).
- sim's coherent group is one waveform through each steering vector, in phase at antenna 0, with no extra path delay.
  Real coherent jammers (multipath, repeaters) arrive with delays; a delay tau >~ 1/B (1 us at 1 MHz) decorrelates a
  wideband copy (|rho| ~ |sinc(B tau)|), which is C2's partial correlation, not C1's coherence. Not tested.
- One geometry per case (30 / -40 deg, plus C4 separations); one narrowband offset (0.2 MHz).
- No bug found in sim or existing analysis code.

## 6. Tests
145 before, 152 after (+7 in tests/analysis/test_extra_coherent.py). Full suite: 152 passed.

## 7. Takeaway
Correlation between jammers does not hurt nulling: a coherent pair is one source (rank of one jammer, +3.5 dB array
gain, detection unchanged), and partial correlation lowers the rank one Slepian component at a time, predictable from
the Part 1 spike formula once the shared direction (0.44) is included; detection stays flat. For tones, correlation is
frequency separation: rank 2 from df ~ 0.1-1 Hz at 60 dB over a 1 ms window.

## Appendix: predictions as committed before the run (9b4b8c3)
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
