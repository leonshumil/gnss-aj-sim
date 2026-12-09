# Part 9: UI redesign (simpler, Run button, consistent look)

Read `00_context.md` first. Replaces the layout of `app.py`; no physics changes, API unchanged.

## 1. Nothing runs until "Run"
- All inputs live inside ONE `st.form("scenario")`; one primary button **Run simulation**.
- Moving a slider or editing a table does nothing until Run. Keep results in `st.session_state`
  so they stay on screen between runs. Show "Inputs changed, press Run" (st.caption) when the form
  differs from the last run.
- First page load: show the default scenario's results (run once automatically).

## 2. Layout (main area, not a cramped sidebar)
Sidebar: only a **Preset** selectbox + Run button + import/export expander.
Presets: Default | Narrowband only | Wideband only | GPS next to wideband jammer | 4 jammers | Moving jammer
(the last one only if part 8 exists). Choosing a preset fills the form; still needs Run.

Main area, top to bottom:
1. **Scenario** expander (open by default), 3 columns: Array (M, L, K, seed) | Jammers table | GPS table.
   Tables full width of their column, friendly headers with units, MHz not Hz:
   Jammers: Type (narrow/wide), Angle (deg), Power (dB over noise), Offset (MHz), Bandwidth (MHz), Group
   [, Rate (deg/s)]. GPS: PRN, Angle (deg), Power (dB, -20 = worst case), Doppler (Hz).
   Removal row: Directions = U_true / Estimated (SVD of X); r slider (default = r_true after run).
2. **Result banner**: one line, green `st.success` "GPS detected after removal (peak 34.5, threshold 20)"
   or red `st.error` "GPS lost after removal".
3. **Metrics row** (`st.metric` with `help=` tooltips in plain words): Jammer directions (r_true),
   Removed (r), Jammer left (dB), GPS lost (dB), Subspace error (deg).
4. **Scenario sketch**, full width: the ONLY image on the front page. Drawn from `cfg` alone (no
   simulation), by `sim/sketch.py: draw_scenario(cfg) -> matplotlib Figure`:
   - Top: half-circle "sky" from -90 to +90 deg, dashed broadside line at 0 deg, the M antennas as small
     squares on a line at the bottom center, caption "M antennas, lambda/2 apart, L taps, K = .. (.. ms)".
   - Each jammer: coral line from the array to the arc at its angle, dot at the end. Narrow = thin line;
     wide = translucent wedge (symbolic width). Label "J1 narrow, 30 deg, 60 dB, +0.2 MHz". Same group:
     same marker letter. Moving (part 8): curved arrow along the arc from start to end angle.
   - Each GPS satellite: teal dashed line, hollow circle, label "PRN 1, 10 deg, -20 dB, 1 kHz".
   - Bottom strip: frequency axis -fs/2..+fs/2 with the GPS hump (+-1.023 MHz, teal outline), each
     jammer as a spike (narrow) or translucent block (wide) at its offset/bandwidth.
   - Labels never overlap: alternate label sides/heights when angles are within 10 deg.
5. **Details** expander, collapsed by default, with tabs "Jammer structure" (singular values) |
   "Directions" (spatial response) | "GPS detection" (3 correlation panels per PRN). Compute these only
   when the expander is opened (or cache them per run) so Run stays fast.

## 3. Plot style (one helper, used everywhere)
- Read the active theme (`st.get_option("theme.base")`); transparent figure and axes background,
  text/grid colors from the theme, thin grid, no box frame on top/right.
- Fixed colors with meaning: jammer = coral #D85A30, GPS = teal #1D9E75, noise = gray #888780,
  after-removal = blue #378ADD. Legends outside the data area.
- Correlation panels: shared style, y label "correlation power", mark true code phase (teal dashed) and
  threshold note in the title.
- `.streamlit/config.toml`: `[theme] base = "dark"` (or light), keep `[server] address = "localhost"`.

## Done when
- No computation happens on input changes, only on Run (check: edit a cell, nothing reruns).
- Default view: one banner, five metrics, the scenario sketch; details collapsed; no white boxes on a dark page.
- Test: `draw_scenario` runs for the default cfg, for no jammers, and for 4 jammers + 2 satellites.
- `pytest -q` green; commit "part 9: ui redesign", push.
