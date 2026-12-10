# p3_06: Part 3 findings for Alon (read p3_00 first)

Built ONLY from `analysis/results/p3_0*_summary.json` and the step reports in `private/notes/part3_reports/`.
No new experiments.

## `private/notes/part3_findings.md` (one page)
1. Question (Brick's Part 3) and the honest starting point (Part 2: rank was the bottleneck; evd 8 ms is the bar).
2. One numbered finding per step: claim, the number behind it, prediction vs measured.
3. The single Part 3 claim for the report: either a crossover/slope win with detection kept, or an honest
   negative with the reason (noise is full rank, so X has no low-rank block at the noise floor).
4. Course links: Krylov/Ritz interlacing (wk 13), FFT on structured matrices, ACA/CUR/skeletons (wk 10),
   BBP/column sampling, principle 3 for the Gram route.
5. Limitations.

## `private/notes/part3_for_alon.md`
- Figure list for the 30 Dec slides: path, what it shows, the one sentence to say.
- The Open decisions table from `private/notes/part3_plan.md`, each with the evidence the run produced next to it
  (do NOT write in Alon's column, do NOT edit part3_plan.md).
- Every prediction that failed, in one list: what to check first.

Commit + push in `private/`, commit the submodule pointer, push `part3-acceleration`. Print a final summary:
steps done/failed, test count, commit hashes. Then STOP.
