# p2_01: methods.py, five ways to find U, plus the projection

Read `p2_00_context.md` first. This step builds the methods and checks them on one scenario. No sweeps yet.

## Interface (`analysis/methods.py`)
`find_U(X, r, method, **opts) -> (U, info)`
- U: N x r with orthonormal columns, **same dtype as X**.
- info: `{method, opts, passes, matvecs, time_s}`.
  - passes = number of full passes over X.
  - matvecs = columns multiplied by X or X^H.
  - time_s = perf_counter time of the core work.

`project(U, X) -> Y = X - U @ (U^H @ X)`. Never form the N x N projector.
If `sim.metrics.project` already computes it this way, re-export it. Otherwise write your own and say so in the report.

## The 5 methods
1. **"svd"**: tall-skinny QR. Q, R = qr(X^H, economic); svd(R^H); keep the first r left vectors. passes 1.
   Write it locally so it keeps dtype. Check it against `sim.truth.qr_svd` in complex128 to 1e-10 rad.
2. **"evd"**: C = X @ X^H / K; `eigh(C)`; keep the top r (eigh sorts ascending). Forming C is deliberate:
   this is the method under test (it squares kappa). passes 1.
3. **"rsvd"** (opts p=10, q=2, seed). Omega is K x (r+p), complex Gaussian. Y = X @ Omega.
   Then q power steps Y = X @ (X^H @ Q), with a QR re-orthonormalization after each half-step.
   B = Q^H X, svd(B), U = Q @ Ub[:, :r]. passes = 2q + 2.
   Use `common.rsvd` if its signature fits; otherwise implement it here and say which in the report.
4. **"krylov"**: block Krylov (Musco & Musco 2015), opts p=10, q=2, seed. Block size b = r + p.
   Basis = [Y0, (XX^H)Y0, ..., (XX^H)^q Y0] with Y0 = X @ Omega. Apply XX^H as X @ (X^H @ Y); **never form XX^H**.
   Orthonormalize each new block against all earlier blocks with block Gram-Schmidt, done twice.
   Then B = Q^H X, svd(B), U = Q @ Ub[:, :r]. passes = 2q + 2.
   If b(q+1) > N, raise a ValueError.
5. **"rrqr"**: `scipy.linalg.qr(X, mode='economic', pivoting=True)`; U = Q[:, :r]. passes 1.
   Note for later: scipy runs the full factorization (~N^2 K). A version stopped after r steps would cost ~N K r.

## Check script: `analysis/part2_methods_check.py`
Run the default scenario, seed 0, r = estimate_rank(X). Print N, K, r, r_true.
For each method, print one row: angle to the "svd" U (largest principal angle, in degrees), `residual_jnr_db`,
`gps_loss_db`, `detect`, passes, matvecs, time_s. Include U_true as an extra reference row.

## Predictions (seed 0, default)
| Method | Angle to svd U | residual_jnr_db |
|---|---|---|
| svd | 0 | about -25.1 (simulator status) |
| evd | ~1e-8 rad (eps * kappa^2, kappa ~1e4) | same as svd to 0.01 dB |
| rsvd q=2 | ~0.1 rad (0.63^5 from Part 1), a few degrees | 0.5-1.5 dB worse than svd |
| krylov q=2 | well below rsvd q=2 | within 0.3 dB of svd |
| rrqr | large, over 10 deg (single snapshots, no averaging) | many dB worse, maybe above 0 |

## Tests (`tests/analysis/test_part2_methods.py`)
Use the default scenario, seed 0, complex128 unless stated.
1. Every method returns shape (N, r) and satisfies ||U^H U - I|| < 1e-12.
2. Local "svd" vs `sim.truth.qr_svd`: angle < 1e-10 rad. "evd" vs "svd": angle < 1e-6 rad.
3. `project`: ||U^H Y||_F / ||Y||_F < 1e-13. If `sim.metrics.project` exists, agree with it to 1e-12.
4. complex64 input gives complex64 U for every method (no upcast).
5. info["passes"] matches the formulas above.
6. "krylov" raises ValueError when b(q+1) > N.

Do not assert on rsvd, krylov or rrqr accuracy. Report those numbers only. Then STOP.
