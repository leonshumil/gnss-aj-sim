# Part 6: local Streamlit UI

Read `00_context.md` first. Parts 1-5 exist. The UI only calls the public API (`sim`, `sim.metrics`); no physics in the UI.

## Build `app.py` (run: `streamlit run app.py`)
1. Sidebar
   - Array: M (2-32), L (4-64), K (select 4000 / 8000 / 20000), seed. fs, fc fixed (show as text).
   - Jammers: `st.data_editor` table, one row per jammer: kind (narrow/wide), angle_deg (-90..90), jnr_db,
     offset_hz, bw_hz, group (blank = None). Start from `default_config()`. Rows can be added/removed.
   - GPS: same kind of table: prn (1-10), angle_deg, snr_db, doppler_hz.
   - Removal: method radio {U_true, Uhat (top-r SVD of X)}; r slider, default r_true, max min(N, 60).
2. `@st.cache_data` on a function `(cfg fields as plain tuples) -> simulate(...)` so moving the r slider
   does not resimulate. Convert table rows -> `Config`; show a red `st.error` on invalid rows (e.g. band
   outside +-fs/2, group mismatch) instead of crashing.
3. Main area
   - Metrics row (`st.metric`): r_true, r used, max_angle (deg), residual_jnr_db, gps_loss_db.
   - Plot 1: singular values of X, XJ, XW (log y), vertical line at r.
   - Plot 2: per PRN, |corr| vs code phase in 3 panels (no jammer / jammed / projected), title shows
     peak_ratio and detected; mark the true code_delay. "No jammer" = same cfg with jammers=[] and the
     same seed (separate RNG streams make the noise and GPS identical).
   - Plot 3: spatial response: for angles -90..90, power of `project(X, U)` vs unprojected X in that
     direction (narrowband steering at fc, tap 0 rows only). Shows nulls at the jammer angles.
   - Expander "What am I looking at": 4 short sentences.
4. matplotlib via `st.pyplot`; close figures after drawing.
5. `requirements.txt`: add `streamlit`. README: one line under "Run": `streamlit run app.py`.

## Done when
- Default view opens in < 5 s; changing r updates in < 1 s.
- Moving the GPS angle onto a jammer angle visibly raises gps_loss_db and drops the projected peak.
- `pytest -q` still green. Commit "part 6: streamlit ui", push.
