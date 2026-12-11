# p3_08: wrap-up for Alon (read p3_00 first). Small: one side check, one timing, docs.

## A. Commit the cliff side check (provenance)
p3_07 section 3 explains the K_s cliff (1500-2000, not 1200) from a 12-seed ad hoc check. Move it into
`analysis/p3_07_paired_check.py` as section E (or a new `p3_08` script), 20 seeds, wideband, K_s in {1250, 1500, 1750, 2000}:
weakest kept singular value of X[:, S] in dB above the sigma_hat-scaled MP edge, vs (a) asymptotic BBP with true sigma,
(b) BBP with the measured sigma_hat bias. Prediction: (b) puts the 3.42 dB crossing at K_s ~ 1800; (a) at ~1200.
Report the predicted K_s* from (b) next to the measured cliff.

## B. Cost of sigma2_mode="residual"
Time krylov_ranked fro vs residual (dense and HankelOp) at the default size and at L = 128 (N = 1024). Single thread, load
gate as in p3_00. Report the ratio. Prediction: dense +1 pass of X (~+10-20%); HankelOp: rmatmat with N columns ~ N/b
extra block passes, so much more expensive (~+50-100%).

## C. Docs (no new claims beyond the summaries and reports)
Rewrite `private/notes/part3_findings.md` sections 2-3 and `part3_for_alon.md` to this claim:
1. The scaling win comes from the cheap rank (krylov_ranked, p3_01), not from the FFT: dense krylov_ranked crosses evd at
   N ~ 390 along M and ~ 690 along L; HankelOp at ~ 730, only ~10% faster at L = 128 and slower along M and K.
   Reason: X V needs only L lags of a length-K correlation (direct L K vs FFT K log K, break-even L ~ c log K ~ 80) and the
   full-length FFT leaves the cache (K slope 1.32). Overlap-save would give K log L.
2. Exactness: evd, dense and HankelOp Krylov are indistinguishable from svd on 100 paired seeds (p3_07).
3. Column sampling: BBP-priced, not "detection kept": dRes ~ 10 log10(K/K_s) (+4 dB at K_s = 2000), residual margin and
   detection kept from K_s = 2000 of 4000; the cliff is the weakest wideband spike crossing edge + margin, predicted by
   Part 1 theory with the sigma_hat bias (A above). Loss visible at K_s = 250 (0.91 vs 0.97, p = 0.031).
4. ACA tiles: negative; wideband per-antenna rank grows with L (Slepian), gain capped ~fs/(2B). B5 covariance blocks are low
   rank at their fluctuation level (19 dB below the noise floor) but give 0.8x storage at L = 16 (8x narrowband).
5. Numerical stability: "fro" noise estimate cancels (error ~ eps x total/noise energy: 8e-3 at 120 dB, rank failures at
   140); "residual" is exact to 140 dB (cost from B). Interlacing "only undercount" holds for the same sigma only (B2: +1 on
   17% of seeds at L = 128, harmless there).
6. svd residual floor ~ -34.7 dB from sub-BBP wideband components, independent of K.
Main slide figure: p3_05_time_vs_M (not vs L). Add p3_07_dres_paired and p3_07_sigma2_vs_jnr to the figure list.

In `private/notes/part3_plan.md`: update Status (p3_07, p3_08 done) and add two rows to Open decisions (Leon column only;
Alon column empty; do not change existing rows):
| 10 | krylov_ranked default sigma2_mode: "fro" (valid to ~100 dB, faster) or "residual" (exact to 140 dB)? | per B: residual if cost < 20%, else fro with the stated validity range | |
| 11 | Column sampling on slides: present as "BBP-priced speed-up" with K_s >= 2000? | yes | |

Commit, push both repos, print the report, STOP.
