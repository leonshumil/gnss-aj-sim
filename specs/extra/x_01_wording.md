# x_01: wording fixes and closed decisions (read x_00 first). Docs only, no runs.

Files: `specs/part3/part3_plan.md`, `private/notes/part3_plan.md`, `private/notes/part3_findings.md`,
`private/notes/part3_for_alon.md`, `private/notes/part2_findings.md`, `private/notes/part1_findings.md`,
docstring of `analysis/part3_aca.py`. Do NOT edit step reports (`p3_XX_report.md`, `part3_reports/`): they are history.

## A. Rename
"column sampling (the C of CUR)" and similar -> "column subsampling (BBP-priced)". It is sketching along K, not
compression of a sub-block. ACA stays "ACA". Keep "ACA / CUR" only where it names what Brick asked for.

## B. Scaling claim: use this wording in findings and for_alon
"At realistic sizes (N = 128, K = 4000) the evd pipeline is fastest. Cheap-rank Krylov beats it only past
N ~ 390 (about 25 antennas at L = 16) or about 100 taps, both beyond typical GNSS arrays. Along K, the realistic
large axis, column subsampling gives at most 0.5x (K = 250k)."

## C. Rank metric caveat (Part 1 and 3 notes, wherever "exact rank" is reported)
Add: "Exact vs r_true is partly true by construction (r_true counts components with l > 1). Detection rate is the
primary metric."

## D. Closed decisions (11 Dec, Leon). In both part3_plan.md files fill the Leon column with "DECIDED 11 Dec";
Alon column stays open (his answer still wins).
- #1 float32: KEEP one panel, labelled "precision sweep: same algorithms with eps raised ~1e9; not hardware".
  In part2_findings add: "rsvd outlasting svd in complex64 is unexplained." No new runs.
- #5 rank-adaptive Krylov block size: DROPPED (fixed b = 32).
- #8 overlap-save FFT: DROPPED (the FFT is not the source of the win).
- Pivot from Brick's ACA/CUR plan: accepted; the plan was not fixed. State it once in findings: "ACA on sub-blocks
  was tested and is negative; the scaling gain comes from the cheap rank inside Krylov."

Report: list each file and each changed sentence (old -> new). Commit "x_01: wording fixes, decisions 1/5/8 closed".
