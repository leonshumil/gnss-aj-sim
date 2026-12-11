# gnss-aj-sim

Test bench for GNSS anti-jamming. It simulates the space-time data matrix X of an antenna array
under jamming, with a known ground-truth jammer subspace, and provides the metrics to grade
any jammer-removal method. Estimating the subspace (SVD, rSVD, Lanczos, ACA) is not part of this repo.

## Quick start

```bash
pip install -r requirements.txt   # numpy, scipy, matplotlib, pytest, streamlit (use a virtualenv)
pytest -q                         # all checks, about 50 s
python run_demo.py                # prints the check-6 table, writes figs/spectrum.png and figs/correlation.png
streamlit run app.py              # interactive UI at http://localhost:8501
```

## The UI (`streamlit run app.py`)

- **Sidebar:** a *Preset* (Default, Narrowband only, Wideband only, GPS next to wideband jammer, 4 jammers,
  Moving jammer) and *Import / export*.
- **Scenario:** array size, jammer and GPS tables (angles in deg, offsets and bandwidths in MHz), and the
  removal settings: *Directions* (U_true or estimated from the SVD of X), *Rank cutoff*, and *r*.
  Nothing is computed until you press **Run simulation**; a preset only fills the form.
- **Results:** a green or red banner (is GPS detected after removal?), five metrics with tooltips, and a
  sketch of the scenario (directions on the sky, spectra below). *Details* holds the singular values,
  the spatial response (nulls at the jammer angles) and the GPS correlation panels.

The page uses a dark theme and listens on localhost only (`.streamlit/config.toml`).

## New scenario

```python
from sim import Jammer, default_config, simulate

cfg = default_config(); cfg.jammers[0].angle_deg = 45; out = simulate(cfg)
```

Every field of `Config`, `Jammer` and `Gps` can be changed the same way (see `sim/config.py`):

- `cfg.jammers.append(Jammer(-10, 50, "narrow", offset_hz=-1.3e6))` adds a jammer
  (`"wide"` jammers also take `bw_hz`).
- Jammers with the same non-None `group` share one waveform (coherent multipath).
- `Jammer(..., rate_deg_s=100)` sweeps the jammer's angle linearly over the record (stress test).
- `cfg.frontend_bw_hz = 2.046e6` low-passes the GPS signal like a real receiver front end
  (default `None`: unfiltered chips).
- `simulate(cfg, floor_db=-10)` moves the cutoff that defines `r_true`: jammer directions whose energy
  exceeds 10**(floor_db/10) times one noise direction (default 0 dB).
- `cfg.seed` changes every random draw; adding a jammer leaves the noise, GPS and earlier jammers unchanged.

## Grading an estimate

```python
from sim import metrics
from sim.truth import gram_svd

r = out["meta"]["r_true"]
U = gram_svd(out["X"])[0][:, :r]                  # replace with your estimate: orthonormal, (N, r)
g = cfg.gps[0]
print(metrics.residual_jnr_db(out["XJ"], U))      # jammer left, dB over noise
print(metrics.gps_loss_db(out["XG"], U))          # GPS energy lost, dB
d = metrics.detect(metrics.project(out["X"], U)[0], g.prn, cfg.fs, g.doppler_hz,
                   out["meta"]["code_delay"][g.prn])
print(d["peak_ratio"], d["detected"])
```

| Metric | Meaning | Default scenario, U_true / Uhat |
|---|---|---|
| `residual_jnr_db(XJ, U)` | jammer power left after removal, dB over noise; the main grade, < 0 dB = buried in noise | -34.8 / -25.1 dB |
| `gps_loss_db(XG, U)` | GPS energy removed along with the jammer; near 0 is good | -0.07 / -0.08 dB |
| `detect(...)` | 1 ms code correlation on row 0; detected if `peak_ratio` > 20 at the true code phase | 34.5 / 34.2 |
| `max_angle(U, U_true)` | largest principal angle to the true jammer subspace (radians) | 0 / 7.3 deg |
| `jammer_capture(XJ, U)` | share of jammer energy in span(U); saturates near 1 at high JNR (0.999 can leave +30 dB), so grade with `residual_jnr_db` | |
| `spatial_response(X, M, L, fc, angles)` | beam power vs angle, dB over noise; shows the nulls | |

`project(X, U)` removes span(U) from X without forming an N x N matrix. Without jammers the default
peak ratio is 43.1; with them and no removal it is 9.2 (not detected).

## Import / export

```python
from sim import load_sim, save_sim

save_sim("scenario.npz", out)     # or "scenario.mat" for MATLAB/Octave; any dict with "X" works
back = load_sim("scenario.npz")   # same layout as simulate(): back["X"], back["XJ"], back["meta"]["cfg"], ...
```

A file holds X, S, XJ, XG, XW, U_true, the GPS code delays (`code_delay_prn`, `code_delay_samples`),
the config as JSON (`cfg_json`), `floor_db` and the indexing rule; missing parts load as None. Loading
never unpickles anything. In MATLAB, `load('scenario.mat')` gives complex double arrays with the same
names (indices are 1-based there); a v5 `.mat` file holds at most 2 GB per variable. In the UI,
*Import / export* downloads the current scenario and shows an uploaded full export.

Every saved file and every figure (`run_demo.py`, the UI) carries a provenance stamp: git commit, whether
the working tree had uncommitted changes, UTC time and simulator version (`meta["provenance"]` after `load_sim`).

## Interface (frozen)

```python
out = simulate(cfg, return_parts=True, floor_db=0.0)
out["X"]      # (N, K), N = M*L
out["XJ"], out["XG"], out["XW"]   # jammers / GPS / noise, (N, K); None if return_parts=False
out["S"]      # (M, K+L-1) total antenna streams (for Hankel/FFT tricks later)
out["meta"]   # {"U_true": (N, r) or None, "r_true": int or None,
              #  "code_delay": {prn: float samples}, "cfg": cfg, "floor_db": float}
```

`sim` exports `Config, Jammer, Gps, default_config, simulate, build_X, save_sim, load_sim` and `metrics`.
`sim.metrics`: `project, detect, residual_jnr_db, gps_loss_db, max_angle, jammer_capture, spatial_response`.
New arguments always have defaults, so code written against v0.1 still runs.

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

The jammers occupy r_true = 11 directions of X: 1 for the tone, 10 for the 1 MHz noise band.

## Physical basis

- **Noise** is receiver thermal noise: circular complex Gaussian CN(0, 1), white, independent per antenna
  (one LNA each). kT = -174 dBm/Hz at 290 K, so about -111 dBm over ~2 MHz (plus a 2-3 dB noise figure).
  All powers are in dB relative to this noise.
- **GPS** L1 C/A has a guaranteed minimum received power of -128.5 dBm (IS-GPS-200), typically 1-5 dB higher:
  SNR about -20 dB worst case and -15 dB typical. The default (-20 dB) is the worst case.
- **Wideband jammer** is band-limited Gaussian noise (barrage / partial-band noise jamming), the standard
  model. Subspace projection does not rely on the jammer being Gaussian.
- **Delays are exact:** every source gets both the envelope delay and the carrier phase at each antenna.
  For a moving wideband jammer the envelope delay is held at the mean angle (delays are ~ns against
  250 ns per sample); the carrier phase, which carries the direction, follows the motion exactly.
- **Not modeled** (limitations): noise figure (a pure rescale), ADC quantization and clipping, front-end
  filtering of noise and jammers (GPS can be filtered with `frontend_bw_hz`), I/Q imbalance
  (non-circular noise), and mutual coupling between antennas (correlated noise).

## Tests

`pytest -q` checks, among other things:

- **Checks 1-2:** X indexing; narrowband jammers give exactly one direction each.
- **Check 3:** a wideband jammer's rank matches the prolate (Slepian) theory for its band and L.
- **Checks 4-5:** GPS is detected without jammers and lost with them.
- **Check 6:** removing U_true or the top-r SVD directions brings the jammer below the noise and the GPS back,
  within 3 dB of the no-jammer peak.
- **Seeds 0-9:** checks 4-6 hold for each. The margin is thin at the worst-case -20 dB SNR: the
  lowest peak ratios are 25.7 without jammers and 24.9 after removal, against a threshold of 20.
- Moving jammers, import/export round trips, the extras (capture, `floor_db`, front-end filter, provenance),
  and that the scenario sketch never overlaps its labels.

## Repository layout

```
sim/config.py      Config, Jammer, Gps, default_config      sim/build.py       build_X, simulate
sim/signals.py     noise, jammers, GPS C/A streams          sim/truth.py       true_subspace (QR-SVD)
sim/array.py       ULA geometry and delays                  sim/metrics.py     grading metrics, detect
sim/rng.py         independent random streams               sim/fileio.py      save_sim, load_sim
sim/sketch.py      scenario sketch                          sim/provenance.py  provenance stamp
app.py             Streamlit UI                             run_demo.py        demo figures and table
tests/             pytest suite                             specs/             design notes per part
```

Versions are tagged: v0.1 (core simulator), v0.2 (moving jammer, UI, grading extras), v0.2.1 (grading
metric fix, seed robustness).

`private/` is a private submodule (course material); cloning without it works.
