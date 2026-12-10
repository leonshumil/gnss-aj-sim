# Part 4: simulate(), ground truth, grading metrics, end-to-end check

Read `00_context.md` first. Parts 1-3 exist.

## Build
1. `sim/build.py: simulate(cfg, return_parts=True) -> dict` with the frozen interface from context.
   S_W, S_J, S_G from `make_rngs(cfg)`; S = sum; X = build_X(S, L).
   If return_parts: XJ, XG, XW = build_X of each part, and U_true/r_true from `true_subspace`.
   Else: parts and U_true are None (big runs for timing).
2. `sim/truth.py: true_subspace(XJ, K, floor_db=0.0) -> U (N, r)`
   left singular vectors of XJ with sigma_i^2 > 10**(floor_db/10) * K.
   Reason: one noise direction carries sigma^2 ~ K. Weaker jammer directions cannot be seen in X anyway
   and leave little residual. (A threshold relative to sigma_1 keeps directions far below noise.)
3. `sim/metrics.py`
   - `project(X, U)` -> `X - U @ (U.conj().T @ X)`. Never form an N x N matrix.
   - `max_angle(U, V)` -> largest principal angle, radians (`scipy.linalg.subspace_angles`).
   - `residual_jnr_db(XJ, U)` -> 10 log10(||project(XJ, U)||_F^2 / (N K)).
   - `gps_loss_db(XG, U)` -> 10 log10(||project(XG, U)||_F^2 / ||XG||_F^2). (GPS is multi-dimensional,
     so no single steering vector.)

## Tests (`tests/test_truth.py`)
- `X == XJ + XG + XW` (1e-10). Same seed twice -> identical X.
- Adding a 3rd jammer leaves XW, XG and the first two jammers' contribution unchanged.
- `project(U, U)` ~ 0; `U^H project(X, U)` ~ 0.
- **Check 6** (default scenario), for U in {U_true, Uhat = top r_true left singular vectors of X}:
  residual_jnr_db < 0; `detect` on row 0 of project(X, U) is detected; peak_ratio within 3 dB of the
  no-jammer value. Print a table: method, r, max_angle (deg), residual_jnr_db, gps_loss_db, peak_ratio.
- Scale: M=16, L=32, K=20000, `return_parts=False`: simulate < 5 s. Print time and X.nbytes.

## Reference numbers (committed implementation, seed 0, default scenario)
no jammer peak_ratio 43.1; jammed 9.2 (not detected); r_true = 11;
U_true: peak 34.5, residual -34.8 dB, gps loss -0.07 dB; Uhat: peak 34.2, residual -25.1 dB, max_angle 7.3 deg.
Scale case (M=16, L=32, K=20000): 0.6 s, X = 164 MB.
Note: projection costs ~1 dB of peak on row 0 vs 0.07 dB GPS loss averaged over all rows (analysis topic).

## Done when
`pytest -q` green; commit "part 4: truth and metrics".
