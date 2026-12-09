# gnss-aj-sim

Test bench for GNSS anti-jamming. It simulates the space-time data matrix X of an antenna array
under jamming, with a known ground-truth jammer subspace, and provides the metrics to grade
any jammer-removal method.

## Quick start

```bash
pip install -r requirements.txt
pytest -q              # checks 1-6
python run_demo.py     # prints the check-6 table, writes figs/spectrum.png and figs/correlation.png
streamlit run app.py   # UI: pick a preset or edit the scenario, press Run simulation
```

## New scenario

```python
from sim import Jammer, default_config, metrics, simulate

cfg = default_config(); cfg.jammers[0].angle_deg = 45; out = simulate(cfg)

U = out["meta"]["U_true"]                        # or your own estimate, (N, r) orthonormal
g = cfg.gps[0]
print(metrics.residual_jnr_db(out["XJ"], U))     # jammer left after projection, dB re noise
print(metrics.gps_loss_db(out["XG"], U))         # GPS energy lost, dB
print(metrics.jammer_capture(out["XJ"], U))      # share of jammer energy inside span(U), 0..1 (any r)
d = metrics.detect(metrics.project(out["X"], U)[0], g.prn, cfg.fs, g.doppler_hz,
                   out["meta"]["code_delay"][g.prn])
print(d["peak_ratio"], d["detected"])
```

Every field of `Config`, `Jammer` and `Gps` can be changed the same way (see `sim/config.py`), e.g.
`cfg.jammers.append(Jammer(-10, 50, "narrow", offset_hz=-1.3e6))`. Jammers with the same non-None
`group` share one waveform (coherent multipath).
`Jammer(..., rate_deg_s=100)` sweeps a jammer's angle linearly over the record (stress test); with
the default `rate_deg_s=0` the simulation is unchanged.
`cfg.frontend_bw_hz = 2.046e6` low-passes the GPS signal like a real receiver front end (default `None`:
unfiltered chips). `simulate(cfg, floor_db=-10)` moves the cutoff that defines `r_true` (jammer directions with
energy above 10**(floor_db/10) times one noise direction; default 0 dB).

## Import / export

```python
from sim import load_sim, save_sim

save_sim("scenario.npz", out)     # or "scenario.mat" for MATLAB/Octave; any dict with "X" works
back = load_sim("scenario.npz")   # same layout as simulate(): back["X"], back["XJ"], back["meta"]["cfg"], ...
```

A file holds X, S, XJ, XG, XW, U_true, the GPS code delays (`code_delay_prn`, `code_delay_samples`),
the config as JSON (`cfg_json`) and the indexing rule; missing parts load as None. In MATLAB,
`load('scenario.mat')` gives complex double arrays with the same names (indices are 1-based there).
In the UI, the sidebar's "Import / export" box downloads the current scenario and shows an uploaded file
(it needs a full export: X, the parts, U_true and the config).
Every saved file and every figure (`run_demo.py`, the UI) carries a provenance stamp: git commit, whether the
working tree had uncommitted changes, UTC time and simulator version (`meta["provenance"]` after `load_sim`).

## Interface (frozen)

```python
out = simulate(cfg, return_parts=True)
out["X"]      # (N, K), N = M*L
out["XJ"], out["XG"], out["XW"]   # jammers / GPS / noise, (N, K); None if return_parts=False
out["S"]      # (M, K+L-1) total antenna streams (for Hankel/FFT tricks later)
out["meta"]   # {"U_true": (N, r) or None, "r_true": int or None,
              #  "code_delay": {prn: float samples}, "cfg": cfg}
```

`sim.metrics`: `project, detect, residual_jnr_db, gps_loss_db, max_angle`.

## The matrix X (N x K)

- Antenna m has stream s_m[0 .. K+L-2].
- Row m*L + l, l = 0 newest tap. Column k = snapshot at time n = k + L - 1:
  `X[m*L + l, k] = s_m[k + L - 1 - l]`
- Each antenna block (L x K) is Hankel.

Noise power per sample is 1; JNR and SNR are in dB relative to it.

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

## Physical basis

- **Noise** is receiver thermal noise: circular complex Gaussian CN(0, 1), white, independent per antenna
  (one LNA each). kT = -174 dBm/Hz at 290 K, so about -111 dBm over ~2 MHz (plus a 2-3 dB noise figure).
  All powers are in dB relative to this noise.
- **GPS** L1 C/A has a guaranteed minimum received power of -128.5 dBm (IS-GPS-200), typically 1-5 dB higher:
  SNR about -20 dB worst case and -15 dB typical. The default (-20 dB) is the worst case.
- **Wideband jammer** is band-limited Gaussian noise (barrage / partial-band noise jamming), the standard
  model. Subspace projection does not rely on the jammer being Gaussian.
- **Not modeled** (limitations): noise figure (a pure rescale), ADC quantization and clipping, front-end
  filtering (noise not white at the band edges, GPS chips not band-limited), I/Q imbalance (non-circular
  noise), and mutual coupling between antennas (correlated noise).

## Not here

Estimating the jammer subspace U from X (SVD, rSVD, Lanczos, ACA) is the analysis stage.
This repo only generates X with its ground truth and grades an estimate.

Design notes and the reasoning behind each check are in `specs/`.

`private/` is a private submodule (course material); clone without it works.
