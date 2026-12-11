# p3_08 Wrap-up: cliff provenance, cost of sigma2_mode="residual", notes for Alon (step report)

Status: DONE.
- Predictions for A and B committed before any run: bb5fb03.
- Raw run from clean commit 1ed9324 (finished 09:53 UTC, ~18 min including load-gate waits).
- Timing: load gate per seed. 1 of 6 timed seeds is flagged (L = 128, seed 2: load 1.57 after 5 waits). Chrome and Zoom were open throughout (idle, < 5% CPU each).

## 1. Built

- `analysis/p3_08_wrapup.py` (new script; p3_07's cached 30-min run left untouched). Supports `--replot`.
  - A: commits p3_07's ad hoc cliff side check. 20 wideband seeds, K_s in {1250, 1500, 1750, 2000}, same column draws as p3_07 P6 (rng [seed, K_s]).
    - Per seed: the weakest kept singular value of X[:, S] (r = svd pipeline rank of the full X), in dB above the MP edge scaled by Part 1 sigma_hat and by the true (realized) sigma.
    - Compared with (a) asymptotic BBP and (b) BBP minus the measured sigma_hat bias.
    - `bbp_db(l, beta)`; `crossing(ks, y, thr)` interpolates in log K_s.
  - B: krylov_ranked "fro" vs "residual", dense and HankelOp, at (8, 16, 4000) and (8, 128, 4000).
    - evd and svd in the same interleaved group; seeds 0-2.
  - Outputs: `analysis/figs/p3_08_cliff.{png,pdf}`, `analysis/results/p3_08_summary.json`.
- `tests/analysis/test_part3_wrapup.py`: 2 tests.
  - bbp_db equals the margin at p3_07's K_s*.
  - crossing: log interpolation, plus the "already above" and "never reaches" cases.
- Docs (private/, part C):
  - `notes/part3_findings.md`: sections 2-3 rewritten to the 6-point claim, plus a p3_08 finding.
  - `notes/part3_for_alon.md`: rewritten around the claim. The main slide figure is now p3_05_time_vs_M; p3_08_cliff is added as a backup figure.
  - `notes/part3_plan.md`: Status rows for p3_07 and p3_08; Open decisions rows 10-11, with the Alon column empty.

## 2. Results and predictions vs measured

**A. Cliff (wideband, 20 seeds, svd rank median 10, rule margin 3.42 dB).** Heights in dB above the MP edge (medians).

| K_s | (a) BBP, true sigma | sigma_hat bias (amplitude) | (b) = (a) - bias | measured, true sigma | measured, sigma_hat [IQR] | rank < svd |
|---|---|---|---|---|---|---|
| 1250 | 3.45 | +2.17 % (0.19 dB) | 3.27 | 3.37 | 3.20 [2.99, 3.27] | 0.95 |
| 1500 | 3.61 | +2.11 % (0.18 dB) | 3.43 | 3.48 | 3.28 [3.19, 3.41] | 0.75 |
| 1750 | 3.74 | +1.89 % (0.16 dB) | 3.58 | 3.67 | 3.48 [3.37, 3.57] | 0.45 |
| 2000 | 3.85 | +1.81 % (0.16 dB) | 3.69 | 3.71 | 3.55 [3.41, 3.63] | 0.25 |

Crossings of 3.42 dB (log-K_s interpolation):

| | K_s |
|---|---|
| (a) asymptotic BBP (exact solve) | 1200 |
| (b) BBP + measured sigma_hat bias | **1476** |
| measured with true sigma (finite-N shortfall only) | 1357 |
| **measured with sigma_hat (the rule's view)** | **1665** |
| half of the seeds drop the weakest spike | 1706 |
| p3_07 B1 cliff (100 seeds) | between 1500 and 2000 |

Shortfall of the measured height below (a) is 0.25-0.33 dB. It splits into:
- the sigma_hat bias, 0.16-0.19 dB (~60%);
- the finite-N spike shortfall against the true sigma, 0.07-0.14 dB (~40%).

**B. Cost of sigma2_mode="residual"** (krylov_ranked alone, rank + U; median over 3 seeds of per-seed interleaved medians).

| size | evd | svd | fro dense | residual dense | **ratio** | fro HankelOp | residual HankelOp | **ratio** |
|---|---|---|---|---|---|---|---|---|
| N = 128 (8, 16, 4000), r = 11, 1 run | 9.3 ms | 40.1 | 53.9 | 76.0 | **1.41** | 162.4 | 265.3 | **1.55** |
| N = 1024 (8, 128, 4000), r = 41-42, 2 runs | 2378 ms | 2134 | 671 | 1072 | **1.62** | 695 | 3453 | **5.00** |

- Per-seed ratios: dense 1.40-1.47 / 1.60-1.70; HankelOp 1.53-1.63 / 4.97-5.18. The flagged seed (L = 128, seed 2) gives 1.70 / 5.18, close to the others.
- Ranks are identical in both modes on every seed.
- At L = 128, relative to evd: fro dense 0.28x, residual dense 0.46x, fro HankelOp 0.29x, residual HankelOp **1.48x**. With the residual mode, HankelOp loses its win over evd.

**Predictions vs measured**

| # | Prediction (before the run) | Measured | Verdict |
|---|---|---|---|
| A (a) | 3.45 / 3.61 / 3.74 / 3.85 dB, crossing 1200 | same (formula) | OK |
| A (b), spec | (b) crosses at K_s ~ 1800 | 1476 | MISS |
| A (b), mine | (b) ~3.27 / 3.43 / 3.56 / 3.67, crossing ~1500 (1400-1600) | 3.27 / 3.43 / 3.58 / 3.69, crossing 1476 | OK |
| A meas | sigma_hat-scaled ~3.10 / 3.27 / 3.41 / 3.54; crossing 1750-1800 | 3.20 / 3.28 / 3.48 / 3.55; crossing 1665 (rank drop on half the seeds: 1706) | values OK; crossing ~100 early (MISS, small) |
| A true sigma | 0.1-0.25 dB below (a) | 0.07-0.14 dB | OK (low end) |
| A rank drop | ~0.95 / 0.7 / 0.4 / 0.15 | 0.95 / 0.75 / 0.45 / 0.25 (p3_07, 100 seeds: 0.98 / 0.70 / - / 0.18) | OK (2000 within 20-seed noise) |
| A bias | +2.3 / +2.1 / +2.0 / +1.9 % | +2.17 / +2.11 / +1.89 / +1.81 % | OK |
| B dense, spec | +10-20 % | +41 % / +62 % | MISS |
| B dense, mine | +40-80 % (N = 128), +50-100 % (N = 1024) | +41 % / +62 % | OK |
| B HankelOp, spec | +50-100 % | +55 % / +400 % | OK at N = 128, MISS at N = 1024 |
| B HankelOp, mine | +50-90 % / x3-5 | +55 % / x5.0 | OK (top of the range at N = 1024) |
| B decision 10 | cost >= 20 %, so "fro" stays default | cost >= 41 % everywhere | OK |

## 3. Mismatches

- **(b) does not reach ~1800, and the p3_07 report overclaimed.** The sigma_hat bias moves the predicted cliff from 1200 to ~1480; the measured crossing is ~1670. The rest (~190 columns) is the finite-N spike shortfall, which asymptotic BBP leaves out.
  - p3_07 section 3 wrote that "using the measured sigma_hat bias would have placed it [near 1800]". That holds only for bias plus finite-N shortfall together. The committed p3_07 report is left as is; this report is the correction.
  - The notes now say "Part 1 theory + the measured sigma_hat bias predicts ~1480; measured ~1670".
- **The measured crossing (1665) is ~100 columns earlier than my 1750-1800.** The 12-seed side check in p3_07 read 3.10 dB at K_s = 1250; 20 seeds give 3.20. That was small-sample noise in the earlier side check.
- **Dense residual mode costs +41 %, not +10-20 % (spec).**
  - residual_energy forms X - Q (X^H Q)^H with Q of b(q + 1) = 96 columns: two 96-column products plus an N x K temporary and fro2. That is about one more Krylov run's matmul work, not one pass of X.
  - The Krylov run itself is 6 passes at b = 32, plus QR and SVD.
- **HankelOp residual at N = 1024 costs x5.0.**
  - rmatmat(I - QQ^H) has N = 1024 columns and is computed in BOTH Krylov runs (saturation rerun at b = 64; the first residual is discarded).
  - Compare 2 x 1024 = 2048 FFT column-correlations against the Krylov's 6 x 32 + 6 x 64 = 576.

## 4. Decisions taken without asking

1. **A and B are in a new script** (`p3_08_wrapup.py`, allowed by the spec), not in p3_07. Adding a section to p3_07 would invalidate its 30-min cache and its committed summary.
2. **A's "weakest kept" is the r-th singular value**, with r = the svd pipeline rank of the full X of the same seed. That is the spike whose loss p3_07 counts as "rank below svd".
   - "True sigma" is the realized noise of XW[:, S].
   - The "(b) bias" is the median of 20 log10(sigma_hat / sigma_true) per K_s.
3. **B times krylov_ranked alone** (rank + U), not the pipeline with projection: the spec asks for the cost of the mode.
   - HankelOp is built inside the call, as in p3_05 P4.
   - b = kr_b(N) = 32 at both sizes, as in p3_05.
4. **Plan decision 10:** Leon's proposal column says "per B: residual if cost < 20 %, else fro with the stated validity range". B gives >= 41 %, so the proposal reads "fro". The row is added as specified; the outcome is stated here and in the notes, not in the Alon column.
5. **Item 3 of the claim (docs) was worded to the measurement.** The spec text says the cliff is "predicted by Part 1 theory with the sigma_hat bias". A shows that this gets ~1480 of the ~1670, so the notes give the three numbers (1200 / 1480 / 1670) and name the finite-N remainder.
6. **The obsolete "Open decisions" table in part3_for_alon.md was replaced by a pointer to part3_plan.md.** That table was written when the plan did not exist in private/; it does now. The plan is the single place for decisions.
7. **Two one-phrase consistency edits in part3_findings.md outside sections 2-3.** Section 4 (course links) now says interlacing makes the rank one-sided "for the same sigma". Section 5 (limitations) adds the residual-mode cost. Without them the file would contradict claim 5.

## 5. Limitations / anything suspicious

- No bug found in frozen code.
- A has 20 seeds. Crossings from medians on a 4-point grid are good to ~+-100 columns, and rank-drop fractions to ~+-0.1.
- **krylov_ranked residual mode computes the residual in every Krylov run.** On a saturation rerun the first residual is wasted (half of the L = 128 HankelOp extra cost). A cheaper variant would use "fro" for the saturation test and the residual only on the final run. For HankelOp the residual could be formed from the explicit Hankel X (NK memory, as dense). Neither is implemented: that is a decision for Leon and Alon (plan decision 10).
- At L = 128, fro krylov_ranked on HankelOp (695 ms) is not faster than on dense X (671 ms) in this run. p3_05's pipeline (with projection) had HankelOp ~10% faster (581 vs 649 ms). Both are within the 0.4-2x run-to-run spread of absolute times; the claim "only ~10% faster" stays as p3_05 measured it.
- One timed seed is flagged (load 1.57). Chrome and Zoom were open.

## 6. Tests

143 before, 145 after (+2 in tests/analysis/test_part3_wrapup.py). Full suite: 145 passed.

## 7. Slide takeaway

The column-sampling cliff is Part 1 theory plus two measured corrections: BBP alone gives K_s* = 1200; the sigma_hat bias moves it to ~1480; the finite-N spike shortfall puts it at ~1670 of 4000 (measured). The exact "residual" noise estimate costs +41..62 % on dense X and x1.6-5 on the FFT operator, so "fro" stays the default, valid to ~100 dB.

## Appendix: predictions as committed before the run (bb5fb03)


### A. Cliff side check (20 seeds, wideband, K_s in {1250, 1500, 1750, 2000}, uniform sampling rng [seed, K_s])
Quantity per seed: the weakest kept singular value s_r of X[:, S] (r = svd pipeline rank on the full X of that seed,
median 10) in dB above the sigma_hat-scaled MP edge, 20 log10(s_r / (sigma_hat sqrt(K_s) (1 + sqrt(beta)))), beta = N / K_s,
sigma_hat = Part 1 sigma_hat on X[:, S] at estimate_rank's fixed point. Threshold m = 3.42 dB (rule_margin).
- (a) asymptotic BBP, true sigma: 10 log10[(1 + l_r)(1 + beta / l_r) / (1 + sqrt beta)^2], l_r = 2.719 (weakest kept
  predicted wideband spike): **3.45 / 3.61 / 3.74 / 3.85 dB** at K_s = 1250 / 1500 / 1750 / 2000 (computed from the
  formula, not measured). Crossing at **K_s ~ 1200** (p3_07: 1199).
- (b) = (a) - 20 log10(sigma_hat / sigma), with the sigma_hat bias measured on X[:, S] at each K_s.
  - Spec prediction: (b) crosses 3.42 dB at **K_s ~ 1800**.
  - My prediction differs. p3_07's 12-seed side check put the sigma_hat amplitude bias at +0.16..+0.20 dB, about HALF of
    the 0.35 dB shortfall; the other half was the finite-N spike shortfall against the true sigma. So (b) is
    ~3.27 / 3.43 / 3.56 / 3.67 dB, and the **(b) crossing is at K_s ~ 1500 (1400-1600)**, not 1800. Using sigma_hat bias
    alone explains about half of the gap between 1200 and the measured cliff. The p3_07 report's sentence "using the
    measured sigma_hat bias would have placed it there [~1800]" overclaims and will be corrected if this holds.
- Measured (sigma_hat-scaled) median: ~3.10 / 3.27 / 3.41 / 3.54 dB; **measured crossing K_s ~ 1750-1800**.
- Against the true sigma (finite-N shortfall alone): median 0.1-0.25 dB below (a) at every K_s.
- Fraction of seeds with rank(X[:, S]) < svd rank: ~0.95 / ~0.7 / ~0.4 / ~0.15 (p3_07 B1 wideband: 0.98 / 0.70 / - / 0.18).
- sigma_hat amplitude bias on X[:, S]: +2.3 / +2.1 / +2.0 / +1.9 % (shrinks slowly with K_s; p3_07 D: +1.41 % at K = 4000).

### B. Cost of sigma2_mode="residual" (krylov_ranked alone, rank + U; default scenario, seeds 0-2, b = kr_b(N) = 32,
q = 2, p = 10; load gate, warm-up + 5 interleaved repeats, median per seed, median over seeds; ratio residual / fro)
Mechanics (part3_rank.py): residual_energy is computed once per Krylov run, on Q with b (q + 1) = 96 columns (192 after
a saturation rerun at b = 64). Krylov itself is 2q + 2 = 6 passes with b columns per run, plus QR/SVD.
- Dense: X - Q (X^H Q)^H is two products with 96 columns (~ 6 b-column passes) plus an N x K subtraction and fro2.
  - Spec prediction: +10-20 %.
  - My prediction: **+40-80 % at default size (N = 128)**. At L = 128 (N = 1024), saturation means two runs
    (b = 32, then 64) and two residuals, so again ~+1 Krylov run of matmul work: **+50-100 %**.
- HankelOp: one rmatmat with N columns vs the Krylov 6 x b column-passes.
  - Default: 128 vs 192 column-passes, **+50-90 %** (spec: +50-100 %).
  - L = 128: 2 x 1024 columns (two runs) vs 6 x 32 + 6 x 64 = 576, **+200-400 %** (x 3-5).
- Decision 10 (plan): "residual if cost < 20 %": predicted outcome **fro stays default**, with the stated validity
  range (to ~100 dB; 8e-3 error at 120 dB).
