# p2_06: Part 2 notes (one page) + housekeeping

Read `p2_00_context.md` first. Write no new experiments. Every number must come from the summary JSONs
(p2_01..p2_04, post-p2_04b). Quote each number with its JSON path in a comment, or in a short table at the end.

## A. Housekeeping (before the notes)
1. **"+dirty" figure footers:** make each script stamp and save its figures before writing the JSON, or stamp
   them both once at the start. Then regenerate all Part 2 figures with `--replot` from a clean tree.
   Footers must read clean.
2. Don't change `_gaussian` (it draws complex128 and then casts): fixing it would change the random numbers.
   List it under limitations: rsvd complex64 memory is 0.69×, not 0.5×.
3. Run the full test suite and report the count.

## B. Notes: `private/notes/part2_findings.md` (commit in the private submodule, then bump the pointer)
At most ~70 lines. Sections:
1. **Setup (3 lines):** the 5 methods and their settings (rsvd p=10 q=4; krylov p=10 q=2 half_qr), r from
   estimate_rank, projection without P, complex128 plus complex64 (hardware precision; state it plainly).
2. **Detection:** svd = evd = krylov q2 = rsvd q4 (dRes < 0.1 dB on every seed); rrqr fails. All the excess
   sits in the weakest kept direction. There is a ~9 dB BBP floor to U_true that no algorithm removes.
3. **Stability:** eta and angle slopes vs kappa_r (svd 0 / 1, evd 1 / 2): course principle 3, measured. complex128: no
   method loses GPS up to 140 dB. complex64: the table of where each method loses GPS. evd's complex64 rank is wrong from
   60 dB (89 instead of 11). Leftover jammer power, not the max angle, predicts loss.
4. **Cost:** theory vs measured slope table; the cache effect (K slope 1.28 for svd vs 0.77 for evd); the krylov/svd
   crossover N ≈ 126-130; the pipeline table (rank + U) at default, N=512 and K=1e5.
5. **Recommendation (2-3 lines):** float64 → evd pipeline (fastest, safe). float32 hardware → svd (TSQR)
   pipeline. Fast methods only pay off once the rank step is cheap, which is Part 3.
6. **Predictions that failed:** one line each (wideband not worse for rsvd; evd c128 never breaks since kappa_r stops at
   6e6; angle is the wrong break test; evd 5× → 3.4× after the fixes; the upcast bug).
7. **Limitations:** one seed for timing; a non-rebooted machine with controls varying 0.66-2×; tracemalloc misses
   LAPACK workspace; `_gaussian` cast; same simulator generates and grades.
8. **Part 3 leads:** estimate_rank via TSQR singular values; a cheap rank from Krylov Ritz values; faster matvecs
   (FFT on Hankel blocks, ACA/CUR) for krylov at large N.
9. **Slide candidates:** fig_p2_02a (accuracy vs passes), fig_p2_03a/b (evd vs svd slopes), fig_p2_04d
   (pipelines). One line each on what the slide says.

## C. Update `specs/part2/` README (5 lines): the step order and which summary JSON each step writes.

STOP after the report. Don't push; Leon decides.
