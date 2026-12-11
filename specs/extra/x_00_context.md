# x_00: wrap-up extras, shared context (read first, every step)

- Parts 1-3 are CLOSED and merged into `master` (PR #1, 09cda60). Branch `extras` from `master`.
- Do NOT edit `sim/` or existing `analysis/*.py` logic. Import only. New code: `analysis/extra_*.py`,
  scripts `analysis/x_XX_*.py`, tests `tests/analysis/test_extra_*.py`. Bugs found elsewhere: report, don't fix.
- Unattended: do x_01 then x_02 without stopping. Per step: implement, run, tests pass, commit with a short report
  in the commit body and in `analysis/results/x_XX_report.md`, push (main repo and `private/`), next step.
- Ambiguity: take the most reasonable reading, write it under "Decisions taken" in the report, continue.
- Predict first: commit predictions before any run (as in p3_XX). Mismatches stay in the report.
- Detection is the primary metric: rate over >= 20 seeds, Wilson CI. Rank vs r_true is secondary.
- Grade with `sim.metrics`: residual_jnr_db, gps_loss_db, detect (row 0). Rank: `estimate_rank`; U: `find_U_ranked`
  (svd and evd). Check real signatures before use.
- No timing in these steps.
