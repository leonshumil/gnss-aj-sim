# Part 2: wideband jammer with exact delay

Read `00_context.md` first. Part 1 exists.

## Idea
Build the wideband waveform in the frequency domain over the whole stream (n = K+L-1 samples, so it is
periodic in the buffer). A delay is then an exact phase ramp `exp(-j 2 pi f tau)` on the bins.
No zero padding, no edge artifacts. (Zero-padded FFT delay leaks: a tone gave sigma_2/sigma_1 ~ 1.5e-5.)

## Build (`sim/signals.py`)
1. `wideband_spectrum(n, fs, bw_hz, offset_hz, rng) -> Z (n,)`:
   f = `np.fft.fftfreq(n, 1/fs)`; complex Gaussian on bins with |f - offset| <= bw/2, zero elsewhere;
   scale so that `ifft(Z)` has unit mean power exactly. Assert the band lies inside (-fs/2, fs/2).
2. `delay_spectrum(Z, taus, fs) -> (M, n)`: `ifft(Z * exp(-j 2 pi f tau_m))` per antenna (broadcast).
3. `wideband(Z, taus, fs, fc) -> (M, n)`: `delay_spectrum(...) * exp(-j 2 pi fc tau_m)[:, None]`.
4. `jammer_streams`: handle `kind == "wide"` (one Z per jammer or per coherent group).

## Tests (`tests/test_jammers.py`)
- `delay_spectrum` with tau = 0 equals `ifft(Z)` (1e-12); with tau = 3/fs equals `np.roll(ifft(Z), 3)` (1e-10).
- Unit power of the base waveform (1e-12).
- **Check 3:** one wide jammer, bw 1 MHz, L = 16, no noise: count sigma_i/sigma_1 > 1e-3.
  B(L-1)/fs + 1 = 4.75 counts only the strong directions; at a -60 dB threshold the Slepian tail adds more.
  Theory: eigenvalues of the L x L sinc covariance (B/fs) sinc((B/fs)(i-j)) -> 6 / 9 / 14 for L = 8 / 16 / 32.
  Assert count >= 3 and within +-1 of that theory count; print count, theory, and 4.75.
- Sweep L in {8, 16, 32} x bw in {0.25, 0.5, 1, 2} MHz: print the count table; assert non-decreasing along
  each axis.
- Coherence: two wide jammers, same band (1 MHz), angles 30 and -20, no noise, count sigma_i/sigma_1 > 1e-3:
  `group=None` (independent waveforms) -> about 2x the single-jammer count; `group=0` (shared waveform,
  multipath) -> clearly fewer. Assert count(grouped) < count(ungrouped); print both.
  (Grouped is not exactly the single count: the ~ns envelope delay difference adds weak extra directions.)
- Use `group_leaders` from part 1 so each group draws one Z.
- Part 1 tests still pass.

## Done when
`pytest -q` green; commit "part 2: wideband".
