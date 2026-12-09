# Part 3: GPS C/A signal and detection

Read `00_context.md` first. Parts 1-2 exist.

## Build
1. `sim/signals.py: ca_code(prn) -> (1023,)` of +1/-1.
   G1: 10-bit LFSR, feedback taps 3,10. G2: taps 2,3,6,8,9,10. Both start all ones.
   Chip = G1[10] XOR G2[s1] XOR G2[s2]; map 0 -> +1, 1 -> -1. (s1, s2) per PRN:
   1:(2,6) 2:(3,7) 3:(4,8) 4:(5,9) 5:(1,9) 6:(2,10) 7:(1,8) 8:(2,9) 9:(3,10) 10:(2,3)
2. `gps_streams(cfg, rngs) -> (S_G (M, n), code_delay: dict[prn, float])`. Per satellite, exact analytic delay:
   - draw t0 ~ U[0, 1 ms), phase0 ~ U[0, 2pi) from that satellite's rng.
   - t_m = arange(n)/fs - tau_m; chip = floor((t_m + t0) * 1.023e6) mod 1023.
   - s_m = db2amp(snr_db) * code[chip] * exp(j(2 pi doppler t_m + phase0)) * exp(-j 2 pi fc tau_m).
   - code Doppler is ignored (0.65 chip/s at 1 kHz, negligible over 1 ms).
   - truth: with n1 = fs*1e-3 and replica c[n] = code[floor(n*1.023e6/fs) mod 1023], row 0 of X satisfies
     y[n] ~ c[n - d] with `d = (-(t0*fs + L - 1)) mod n1` (antenna 0 has tau = 0). Store d (float).
3. `sim/metrics.py: detect(y, prn, fs, doppler_hz, code_delay=None, thr=DETECT_THR) -> dict`
   - assert n1 = fs*1e-3 is an integer and len(y) >= n1; use y[:n1].
   - remove Doppler: `y * exp(-j 2 pi doppler n/fs)`. Circular correlation with the replica via FFT;
     corr = |.|^2 over all n1 code phases.
   - `peak_ratio` = max / mean of corr excluding +-2 samples (circular) around the peak.
   - `detected` = peak_ratio > thr and (code_delay is None or circular |peak_idx - code_delay| <= 2).
   - returns `{"peak_ratio", "peak_idx", "detected", "corr"}`.
   - `DETECT_THR = 20.0`. Reason: pure noise gives peak_ratio ~ 8.5 (max of ~4000 exponentials ~ ln 4000),
     so a "< 3" test can never pass. Expected with GPS: 0.01 * 4000 = 40 (16 dB), minus <~1 dB sampling loss.
4. Wire GPS into the stream sum used by the tests (full `simulate` comes in part 4).

## Tests (`tests/test_gps.py`)
- `ca_code(p)` for p = 1..10: length 1023; 512 entries of -1; circular autocorrelation peak 1023,
  side lobes in {-65, -1, 63}; first 10 chips (0 -> 0, 1 -> 1 before mapping) in octal:
  1:1440 2:1620 3:1710 4:1744 5:1133 6:1455 7:1131 8:1454 9:1626 10:1504.
- Truth: one satellite, no noise, no jammer: `peak_idx` within 1 of round(code_delay).
- **Check 4:** default, jammers off: `detected` on row 0. Print peak_ratio.
- **Check 5:** default, jammers on: not detected. Print peak_ratio.
- Print only: same as check 4 but `doppler_hz=0` in detect -> peak collapses (why Doppler removal matters).
- Print only: rank of noise-free X of one satellite (sigma_i/sigma_1 > 1e-3). Unfiltered rectangular chips spread to fs/2,
  so expect ~L (16 at default). A ~2 MHz front-end filter would give ~8; not modeled.

## Done when
`pytest -q` green; commit "part 3: gps".
