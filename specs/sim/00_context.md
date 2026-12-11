# Context: GNSS anti-jamming simulator (read first, every part)

## What this repo is
A test bench for an NLA course project. It generates the space-time data matrix X of an antenna array
under jamming, with a KNOWN ground truth, plus the tools to grade any jammer-removal algorithm.
It does NOT estimate the jammer subspace (SVD / rSVD / Lanczos / ACA live in a separate later stage).

## How to work
- One part file at a time (`01_core.md` ... `05_handover.md`). Each part ends with `pytest -q` green.
- `git init` in part 1; commit after each part: `git commit -am "part N: <title>"`.

## Conventions
- Complex baseband, complex128. numpy, scipy, matplotlib, pytest only.
- Noise power per sample = 1. All dB (JNR, SNR) relative to noise. `db2amp(db) = 10**(db/20)`.
- No Python loops over samples or snapshots; vectorize. Loops over antennas/sources are fine.
- Small pure functions, type hints, one-line docstrings. c = 299792458.

## Layout
```
sim/__init__.py  config.py  rng.py  array.py  signals.py  build.py  truth.py  metrics.py
tests/test_core.py  test_jammers.py  test_gps.py  test_truth.py
run_demo.py  README.md  requirements.txt  .gitignore  specs/
```
`sim/__init__.py` exports: `Config, Jammer, Gps, default_config, simulate, build_X` and module `metrics`.

## Frozen interface (other code depends on it; do not change names)
```python
out = simulate(cfg, return_parts=True)
out["X"]      # (N, K), N = M*L
out["XJ"], out["XG"], out["XW"]   # jammers / GPS / noise, (N, K); None if return_parts=False
out["S"]      # (M, K+L-1) total antenna streams (for Hankel/FFT tricks later)
out["meta"]   # {"U_true": (N, r) or None, "r_true": int or None,
              #  "code_delay": {prn: float samples}, "cfg": cfg}
```
`sim.metrics`: `project, detect, residual_jnr_db, gps_loss_db, max_angle, spatial_response`.
`sim.save_sim(path, out)` / `sim.load_sim(path) -> out`: `.npz` or `.mat` by extension, same dict layout,
config stored as JSON, no pickle. v5 `.mat` caps a single variable at 2 GB.

## Geometry
ULA, x_m = m * lambda/2 (antenna 0 at origin), lambda = c/fc. Angle from broadside.
tau_m = x_m * sin(theta) / c. A source with baseband waveform u(t) arrives at antenna m as
u(t - tau_m) * exp(-j 2 pi fc tau_m). Apply BOTH the envelope delay and the carrier phase, exactly.

## The matrix X (N x K)
- Antenna m has stream s_m[0 .. K+L-2].
- Row m*L + l, l = 0 newest tap. Column k = snapshot at time n = k + L - 1:
  `X[m*L + l, k] = s_m[k + L - 1 - l]`
- Each antenna block (L x K) is Hankel. Build with `np.lib.stride_tricks.sliding_window_view`.

## Randomness
`sim/rng.py: make_rngs(cfg) -> {"noise": Generator, "jam": [Generator per jammer], "gps": [Generator per sat]}`
from `np.random.SeedSequence(cfg.seed)`: `ss.spawn(3)` -> noise / jam / gps; then `jam_ss.spawn(len(jammers))`,
`gps_ss.spawn(len(gps))`. Effect: adding a jammer changes neither the noise nor the GPS nor earlier jammers.

## Physical basis of the noise and power model (for README and report)
- Noise = receiver thermal noise: circular complex Gaussian CN(0, 1), white, independent per antenna
  (each antenna has its own LNA). Density kT = -174 dBm/Hz at 290 K; over ~2 MHz ~ -111 dBm (+2-3 dB NF).
- GPS L1 C/A received power: guaranteed minimum -128.5 dBm (IS-GPS-200), typically 1-5 dB higher.
  -> SNR ~ -20 dB worst case, ~ -15 dB typical. Default -20 dB = worst case.
- Wideband jammer = band-limited Gaussian noise (barrage / partial-band noise jamming), the standard model.
  Subspace projection does not rely on the jammer being Gaussian.
- Not modeled (state as limitations): noise figure (pure rescale), ADC quantization/clipping, front-end
  filter (noise not white at band edges, GPS chips not band-limited), I/Q imbalance (non-circular noise),
  mutual coupling between antennas (correlated noise).

## Default scenario (`default_config()`)
| Param | Value |
|---|---|
| M, spacing | 8, lambda/2 |
| L, K, fs | 16, 4000 (1 ms), 4e6 Hz |
| fc | 1.57542e9 Hz (GPS L1) |
| Jammer 1 | narrow, 30 deg, JNR 60 dB, offset 0.2 MHz |
| Jammer 2 | wide, -40 deg, JNR 60 dB, bandwidth 1 MHz, offset 0 |
| GPS | PRN 1, 10 deg, SNR -20 dB, Doppler 1 kHz |
| seed | 0 |
