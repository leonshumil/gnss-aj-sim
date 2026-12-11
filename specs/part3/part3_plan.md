# Part 3 plan and status (Leon + Alon edit this file)

Lives in `private/notes/part3_plan.md`. Results: `part3_findings.md`; slide figures: `part3_for_alon.md`;
per-step reports: `part3_reports/`. Branch `part3-acceleration`. Status as of 11 Dec 2026.

## How we work
- Leon drives with Claude (chat) + Claude Code. Specs: `specs/part3/p3_00` (shared context) + one small file per step.
- Claude Code runs the steps unattended; each step ends with a self-contained report in the commit body and in
  `part3_reports/`, so Alon can review without the chats.
- Predict first, then measure; mismatches stay in. >= 20 seeds (100 for claims); detection as a rate; ratios, not ms.
- Alon: change anything here. Write your answer in the Alon column; it wins over Leon's proposal.

## Status
| Step | What | Status | One-line result |
|---|---|---|---|
| p3_01 | rank + U from one Krylov run | done | same rank 160/160; 0.62x the Part 2 Krylov route; still 6.2x evd at N=128 |
| p3_02 | which blocks of X are low rank | done | none below the noise level; per-antenna blocks compress only for narrowband |
| p3_03 | exact FFT (Hankel) matvec, structured Gram | done | exact; FFT beats GEMM only from L ~ 80; structured Gram never wins |
| p3_04 | ACA / CUR | done | column subsampling (sketching along K) follows BBP; ACA tiles never pay |
| p3_05 | whole-pipeline scaling | done | evd fastest at default; FFT-Krylov 0.40x evd at L=128; column subsampling 0.50x at K=250k |
| p3_06 | notes | done | `part3_findings.md`, `part3_for_alon.md` |
| p3_07 | paired 100-seed check, sigma2 cancellation, sigma_hat discrepancy | next | replaces the unmeasurable "within 0.01" gate |

## The Part 3 claim (draft, revised after reading the figures)
Removing the rank bottleneck buys better SCALING, not a faster default. At N=128, K=4000 the Part 2 evd pipeline stays fastest.
- **The win comes from the cheap rank (p3_01), not from the FFT.** krylov_ranked on DENSE X crosses evd at N ~ 390 along
  antennas (M ~ 25, L=16) and N ~ 690 along taps; the FFT operator crosses at ~730, and at L=128 it is only ~10% faster
  than dense. Along M and K the FFT is slower than dense (fig p3_05 vs M, vs K). Exact: identical rank and detection.
- **Why the FFT disappoints:** X V needs only L lags of a length-K correlation, so direct cost L K vs FFT ~K log K:
  break-even L ~ c log K (measured ~80). The full-length FFT also leaves the cache (K slope 1.32). Overlap-save blocks
  (length ~2L) would give ~K log L and K slope ~1 (decision 8: dropped 11 Dec).
- **Along K:** column subsampling (BBP-priced; sketching along K, not compression of a sub-block) prices its loss in advance: BBP angle (beta = N/K_s) plus the rank rule
  predict the K_s where the weakest wideband spike drops (~1200 of 4000; p3_07 checks). 0.50x evd at K=250k; the gain
  is bounded because the projection still touches all K columns.
- **Compression of X (ACA tiles): honest negative.** Noise is full rank, so no block of X is low rank at the noise floor.
  Wideband per-antenna rank grows with L (Slepian count ~ 2 L B / fs + 1), so the gain is capped near fs/(2B) ~ 2.
  The only truly low-rank blocks are the off-diagonal covariance blocks B5 (rank = jammer rank at their fluctuation level,
  far below the noise floor), but at L=16 they are 16x16 with rank 10: no gain at this size.

## Caveats found in review (11 Dec)
1. The scaling win along L needs L ~ 90-128 taps. Typical GNSS STAP uses far fewer taps: decide whether this regime is
   realistic (decision 3). The realistic large axis is K (longer recordings), where only column subsampling helps.
2. Column subsampling at K_s=250 has residual -12 dB vs -26 dB for svd: 2 dB from the ~-10 dB loss cliff. Only the K_s that
   passes the p3_07 rule may be called "detection kept".
3. krylov_ranked's noise estimate subtracts fro2 - sum theta^2 (cancellation, grows with JNR). Tested only to 100 dB.
   p3_07 C tests 120-140 dB and a residual-based fix.
4. Noise estimate (fig p3_01, right): Krylov sigma2 is +0..+1% above the true noise power (+1..+3% at JNR 40 dB, where
   sub-threshold jammer energy stays in the bulk); Part 1's sigma_hat^2 is ~+3% at K=4000 and ~+1% at K=20000. In
   amplitude that is ~1.5%, vs "within 0.6%" in the Part 1 notes. p3_07 D states which scenario each number is from.
5. B5 was measured (p3_02): low rank exactly where predicted; see the claim above.
6. JNR 40 dB: estimate_rank != r_true on 20/20 seeds (p3_01 left, first column). r_true counts components with l > 1,
   which the 3.4 dB margin cuts; Part 2 shows detection is unaffected. Say so on the slide if the figure is shown. Exact vs r_true is partly true by construction (r_true counts components with l > 1). Detection rate is the primary metric.

## Open decisions
| # | Question | Leon (proposal) | Alon |
|---|---|---|---|
| 1 | float32 from Part 2: drop, or keep one panel (no hardware claim)? | DECIDED 11 Dec: KEEP one panel, labelled "precision sweep: same algorithms with eps raised ~1e9; not hardware" | |
| 2 | Report claim: "scaling, not faster default" + ACA negative? | yes | |
| 3 | Are L ~ 100 taps / K ~ 1e5 realistic sizes? Present the L win as a trend or as a use case? | trend only; K is the realistic axis | |
| 4 | Adopt krylov_ranked as the Krylov route, and present it (not the FFT) as the source of the scaling win? | yes | |
| 5 | Krylov block size: fixed b=32 or rank-adaptive (avoids the rerun that cost the L=64 crossover)? | DECIDED 11 Dec: DROPPED (fixed b = 32) | |
| 6 | Column subsampling: which K_s; accept a BBP-priced residual? | the K_s chosen by the p3_07 rule | |
| 7 | ACA: drop the tile variant; mention covariance blocks (B5) as where it would pay? | drop tiles; B5 sentence if measured | |
| 8 | Blocked (overlap-save) FFT: K log L instead of K log K, fixes the K slope. Do it before Feb? | DECIDED 11 Dec: DROPPED (the FFT is not the source of the win) | |
| 9 | 30 Dec slides, Part 3 scope | 2-3 slides: p3_05 vs M (cheap-rank Krylov crosses evd), p3_04 BBP-priced column subsampling with the predicted K_s*, ACA negative + B5 in one line | |

## Timeline
| When | What |
|---|---|
| 11 Dec | p3_07 (Claude Code, unattended) |
| ~19-20 Dec | Alon: review Parts 2-3 from the notes, answer decisions, edit this plan; slides start |
| 30 Dec | Presentation (no AI for slides) |
| Feb 2027 | 6-page IEEE report, defense |
