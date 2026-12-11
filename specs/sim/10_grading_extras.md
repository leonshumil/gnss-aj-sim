# Part 10: grading extras (capture, floor_db, front-end filter, provenance)

Read `00_context.md` first. Parts 1-9 exist. Interface stays backward compatible (new args have defaults).

## Build
1. `sim/metrics.py: jammer_capture(XJ, U) -> float` = ||U^H XJ||_F^2 / ||XJ||_F^2 in [0, 1].
   Works for any number of columns in U (grading when r != r_true). Show it in the UI metrics row
   as "Jammer captured (%)".
2. `simulate(cfg, return_parts=True, floor_db=0.0)`: pass `floor_db` to `true_subspace`; store it in
   `meta["floor_db"]`. UI: number input "Rank cutoff (dB over one noise direction)" in the Removal row.
3. Front-end filter: `Config.frontend_bw_hz: float | None = None`. If set, low-pass the GPS streams in the
   frequency domain (zero bins with |f| > bw/2, same exact FFT approach as wideband) BEFORE scaling, then
   rescale so GPS power stays at snr_db. Jammers and noise unchanged (keeps the comparison about GPS shape).
   Docstring: real receivers filter to ~+-1 MHz; default None = unfiltered chips.
4. Provenance: `sim/provenance.py: stamp() -> {"git_commit", "git_dirty", "created_utc", "sim_version"}`
   (subprocess `git rev-parse HEAD`, fall back to "unknown"). `save_sim` stores it; `run_demo.py` and the
   UI's figure export write it into figure metadata / a small footer text.

## Tests (`tests/test_extras.py`)
- `jammer_capture(XJ, U_true)` >= 0.999 at default; `jammer_capture(XJ, empty U)` == 0; monotone
  non-decreasing as columns of Uhat are added one by one.
- `floor_db` = -10 gives r_true >= the 0 dB value; +10 gives <=.
- Front-end filter 2.046e6: noise-free single-satellite rank (sigma_i/sigma_1 > 1e-3) drops below the
  unfiltered value (~16 -> ~8); GPS power unchanged (1e-6 relative); check 4 still detected.
- Print only: default scenario with satellite at -38 deg, gps_loss_db filtered vs unfiltered.
- `stamp()` returns a 40-char hash inside the repo.

## Done when
`pytest -q` green; commit "part 10: grading extras", push, tag `v0.2`.
