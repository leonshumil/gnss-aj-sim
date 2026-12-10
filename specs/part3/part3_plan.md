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
| p3_04 | ACA / CUR | done | column sampling follows BBP; ACA tiles never pay |
| p3_05 | whole-pipeline scaling | done | evd fastest at default; FFT-Krylov 0.40x evd at L=128; sampling 0.50x at K=250k |
| p3_06 | notes | done | `part3_findings.md`, `part3_for_alon.md` |
| p3_07 | paired 100-seed check, sigma2 cancellation, sigma_hat discrepancy | next | replaces the unmeasurable "within 0.01" gate |

## The Part 3 claim (draft)
Structure and sampling buy better SCALING, not a faster default. At N=128, K=4000 the Part 2 evd pipeline stays fastest.
- Along taps L: krylov_ranked on the exact FFT operator grows almost flat (slope 0.84; ~0.1-0.2 without the b=32 rerun)
  and crosses evd at N ~ 730 (M=8, L ~ 90). Exact: identical rank and detection to svd.
- Along K: column sampling (the C of CUR) prices its accuracy loss in advance by BBP (beta = N/K_s); 0.50x evd at K=250k.
  Accuracy is fixed by K_s, not by K.
- Compression of X (ACA tiles): honest negative. Noise is full rank, so no block of X is low rank at the noise floor; ACA
  either keeps full rank or, past +10 dB, discards the noise model and loses 20-33 dB of residual.

## Caveats found in review (11 Dec)
1. The scaling win along L needs L ~ 90-128 taps. Typical GNSS STAP uses far fewer taps: decide whether this regime is
   realistic (decision 3). The realistic large axis is K (longer recordings), where only sampling helps.
2. Column sampling at K_s=250 has residual -12 dB vs -26 dB for svd: 2 dB from the ~-10 dB loss cliff. Only the K_s that
   passes the p3_07 rule may be called "detection kept".
3. krylov_ranked's noise estimate subtracts fro2 - sum theta^2 (cancellation, grows with JNR). Tested only to 100 dB.
   p3_07 C tests 120-140 dB and a residual-based fix.
4. Part 1 says sigma_hat is within 0.6% of the truth; p3_01 says +1..+5% bias. p3_07 D resolves which scenario is which.
5. Open: did p3_02 measure B5 (off-diagonal covariance blocks)? That is where white noise averages out and real low
   rank should appear; it is the natural "where ACA would pay" sentence for Brick.

## Open decisions
| # | Question | Leon (proposal) | Alon |
|---|---|---|---|
| 1 | float32 from Part 2: drop, or keep one panel (no hardware claim)? | drop (over-reach) | |
| 2 | Report claim: "scaling, not faster default" + ACA negative? | yes | |
| 3 | Are L ~ 100 taps / K ~ 1e5 realistic sizes? Present the L win as a trend or as a use case? | trend only; K is the realistic axis | |
| 4 | Adopt krylov_ranked as the Krylov route? | yes | |
| 5 | Krylov block size: fixed b=32 or rank-adaptive (avoids the rerun that cost the L=64 crossover)? | adaptive, only if time before Feb | |
| 6 | Column sampling: which K_s; accept a BBP-priced residual? | the K_s chosen by the p3_07 rule | |
| 7 | ACA: drop the tile variant; mention covariance blocks (B5) as where it would pay? | drop tiles; B5 sentence if measured | |
| 8 | Blocked (overlap-save) FFT for large K? | skip (time) | |
| 9 | 30 Dec slides, Part 3 scope | 2-3 slides: p3_05 vs L, p3_04 BBP sampling, ACA negative in one line | |

## Timeline
| When | What |
|---|---|
| 11 Dec | p3_07 (Claude Code, unattended) |
| ~19-20 Dec | Alon: review Parts 2-3 from the notes, answer decisions, edit this plan; slides start |
| 30 Dec | Presentation (no AI for slides) |
| Feb 2027 | 6-page IEEE report, defense |
