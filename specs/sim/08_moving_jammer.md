# Part 8: moving jammer (stress option)

Read `00_context.md` first. Parts 1-7 exist.

## Model
`Jammer` gets `rate_deg_s: float = 0.0`. Angle over the record: theta(t) = angle_deg + rate_deg_s * t, t = n/fs.
tau_m(t) = x_m sin(theta(t)) / c, per sample (vectorized, shape (M, n)).
- narrow: exact: `exp(j(2 pi offset (t - tau_m(t)) + phase0)) * exp(-j 2 pi fc tau_m(t))`.
- wide: envelope delay at the mean angle (FFT phase ramp, as now) times the time-varying carrier phase
  `exp(-j 2 pi fc tau_m(t))`. Justification: envelope delays are ~ns vs 250 ns per sample, the carrier
  phase is what carries direction. State this in the docstring.
- GPS satellites are not given a rate (~0.5 deg/min, negligible).
- `rate_deg_s = 0` must reproduce the current X exactly (same RNG draws).

## UI
New column `rate_deg_s` in the jammer table; K select gets 100000. Spatial-response plot marks the
start and end angle of a moving jammer.

## Tests (`tests/test_moving.py`)
- rate 0 -> X identical to before (1e-12).
- One narrow jammer, no noise, K = 100000: rate 0 -> rank 1; rate 100 deg/s -> rank > 1; count of
  sigma_i/sigma_1 > 1e-3 non-decreasing in rate over {0, 10, 100, 1000} deg/s. Print the counts.
- Default scenario with jammer 1 at 100 deg/s, K = 100000: print r_true, residual_jnr_db and peak_ratio
  for U_true vs Uhat. (Analysis, not an assertion: expect r_true to grow.)

## Done when
`pytest -q` green; commit "part 8: moving jammer", push.
