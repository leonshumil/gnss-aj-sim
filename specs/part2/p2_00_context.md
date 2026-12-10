# p2_00: Part 2 (algorithms), shared context

## PHASE SWITCH: Part 1 is CLOSED, this is a new part
- Part 1 is finished (branch `part1-analysis`, 19 tests in `tests/analysis`). Simulator frozen at `072d57f` (59 tests).
- **Do NOT edit** `sim/`, `analysis/common.py`, or any `analysis/part1_*` file. **Import only.**
- Found a bug in frozen code? Write it in your step report. Do not fix it.
- First step only: `git checkout part1-analysis && git checkout -b part2-algorithms`. Specs live in `specs/part2/`.

## Goal of Part 2
Find U (N x r, the jammer directions) and remove the jammer: y = x - U(U^H x).
Compare 5 methods on **3 criteria**:
1. **Detection**: GPS detection rate after projection (+ `residual_jnr_db`, `gps_loss_db`).
2. **Stability**: backward error vs JNR, complex128 and complex64.
3. **Cost**: time and memory vs M, L (N = M*L), K, r. Theory vs measured.

r always comes from `estimate_rank(X)` (blind). `r_true` is a reference only.

## What to import
- `analysis/common.py`: `run, svals, rsvd, sigma_hat, mp_edge, savefig, cache, parse_args`.
- `analysis/part1_rank_rule.py`: `estimate_rank`.
- `analysis/methods.py` (built in p2_01): `find_U(X, r, method, **opts)`, `project(U, X)`.
- `sim.simulate(cfg, return_parts=True)` -> `{X, XJ, XG, XW, S, meta{U_true, r_true, cfg}}`.
- `sim.metrics`: `project, detect, residual_jnr_db, gps_loss_db, max_angle`.
- `sim.truth.qr_svd`: SVD via tall-skinny QR (never forms X X^H).

## Rules
- **One step per session:** implement it, run it, write the report, then STOP and wait for review.
- **Predict, then measure.** Each step gives predictions. Report predicted vs measured. Keep mismatches in the report; don't tune them away.
- Use >= 20 seeds per statistic. Report detection as a rate over seeds. Use `max_angle` only when r == r_true.
- **Timing:** single thread. Set `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1` before numpy is imported.
- Default dtype is complex128. Use complex64 only where a step asks for it. Methods must not silently upcast.
- Cache raw results and support `--replot`. Save figures as PNG+PDF in `analysis/figs/` (git-ignored).
  Track `analysis/results/p2_XX_summary.json` in git, with a provenance stamp, regenerated from a clean tree.
- Tests go in `tests/analysis/test_part2_*.py`. All old tests (59 + 19) must stay green.
- Commit on `part2-algorithms`. Push only when Leon says.

## Files in Part 2
`analysis/methods.py` (p2_01), `analysis/part2_accuracy.py` (p2_02), `analysis/part2_stability.py` (p2_03),
`analysis/part2_cost.py` (p2_04).

## Report format (end of every step)
1. What was built: files and functions.
2. Commands run.
3. Table: predicted vs measured, with one line on each mismatch.
4. Test count (old + new) and whether all pass.
5. Anything odd, including bugs found in frozen code (not fixed).
6. Commit hash.
