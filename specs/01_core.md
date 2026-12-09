# Part 1: config, geometry, noise, narrowband jammer, build X

Read `00_context.md` first. Start with `git init`, `.gitignore` (`__pycache__/ .pytest_cache/ figs/ *.npy`).

## Build
1. `sim/config.py` (dataclasses; lists via `field(default_factory=list)`)
   - `Jammer(angle_deg, jnr_db, kind: Literal["narrow","wide"], offset_hz=0.0, bw_hz=0.0, group: int | None = None)`
     `group`: jammers with the same non-None group share ONE base waveform (coherent, e.g. multipath),
     each with its own angle and power. Assert members share kind, offset_hz, bw_hz.
   - `Gps(prn, angle_deg, snr_db=-20.0, doppler_hz=0.0)`
   - `Config(M=8, L=16, K=4000, fs=4e6, fc=1.57542e9, jammers=[], gps=[], seed=0)`
   - `default_config()` -> the table in context (fresh objects every call).
2. `sim/rng.py: make_rngs(cfg)` exactly as in context.
3. `sim/array.py`: `positions(M, fc) -> (M,)`, `delays(M, fc, angle_deg) -> (M,)` seconds.
4. `sim/signals.py`
   - `db2amp(db)`; `noise(M, n, rng) -> (M, n)`: (randn + j randn)/sqrt(2).
   - `narrowband(n, fs, fc, offset_hz, taus, phase0) -> (M, n)`, unit power, exact analytic delay:
     `exp(j(2 pi offset (t - tau_m) + phase0)) * exp(-j 2 pi fc tau_m)`, t = arange(n)/fs, broadcast over m.
   - `jammer_streams(cfg, rngs) -> (M, n)`, n = K+L-1: per jammer draw phase0 ~ U[0, 2pi) from its rng
     (the group's first member's rng for coherent groups), scale by `db2amp(jnr_db)`, sum.
     `kind == "wide"` -> `NotImplementedError` for now (part 2).
5. `sim/build.py: build_X(S, L) -> (M*L, K)`: `sliding_window_view(S, L, axis=1)` -> (M, K, L),
   reverse last axis, transpose to (M, L, K), reshape. No loops.

## Tests (`tests/test_core.py`)
- Indexing: M=2, L=3, K=5, integer streams: `X[m*L+l, k] == S[m, k+L-1-l]` for all entries.
- **Check 1:** one narrow jammer, no noise -> exactly 1 value with sigma_i/sigma_1 > 1e-8.
- **Check 2:** 3 narrow jammers, different angles and offsets, no noise -> exactly 3.
- Two pure tones at the same offset are always coherent -> rank 1 with or without `group`
  (fixed spatial vector times one time function). `group=0` shares one phase0; different offsets -> rank 2;
  a group with mismatched offsets raises. Grouping matters for rank only for wideband (part 2).
- Noise only (default M, L, K): all sigma_i within sqrt(K) * (1 +- sqrt(N/K)) widened by 10%
  (Marchenko-Pastur band). Print min and max.

## Done when
`pytest -q` green; commit "part 1: core".
