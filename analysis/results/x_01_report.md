# x_01 Wording fixes and closed decisions (step report)

Status: DONE. Docs only, no runs. 54 edits in 7 files; each old text was checked to occur exactly once before replacing.
Step reports (`analysis/results/p3_XX_report.md`, `private/notes/part3_reports/`) are untouched (history).

## 1. Built
- Wording edits in `specs/part3/part3_plan.md`, `private/notes/part3_plan.md`, `part3_findings.md`, `part3_for_alon.md`,
  `part2_findings.md`, `part1_findings.md`, and the docstring of `analysis/part3_aca.py` (docstring only, no logic).
- A: "column sampling (the C of CUR)" and the like -> "column subsampling" (with "BBP-priced" / "sketching along K, not
  compression of a sub-block" at the defining mention in each file). "ACA / CUR" kept where it names Brick's request.
- B: the scaling sentence in part3_findings section 3 and part3_for_alon's claim.
- C: the r_true caveat in part1_findings (rank-rule grid), part3_findings (p3_01), part3_for_alon (after the claim),
  both plans (caveat 6).
- D: decisions 1 / 5 / 8 marked "DECIDED 11 Dec" in the Leon column of both plans (Alon column untouched); the pivot
  sentence in part3_findings section 1; part2_findings: complex64 relabelled as a precision sweep, plus "rsvd outlasting
  svd in complex64 is unexplained."

## 2. Changes (old -> new), per file

### specs/part3/part3_plan.md

1. [A, rename] `| p3_04 | ACA / CUR | done | column sampling follows BBP; ACA tiles never pay |`  
   -> `| p3_04 | ACA / CUR | done | column subsampling (sketching along K) follows BBP; ACA tiles never pay |`
2. [A, rename] `sampling 0.50x at K=250k |`  
   -> `column subsampling 0.50x at K=250k |`
3. [A, rename] `- **Along K:** column sampling (the C of CUR) prices its loss in advance`  
   -> `- **Along K:** column subsampling (BBP-priced; sketching along K, not compression of a sub-block) prices its loss in advance`
4. [A, rename] `where only sampling helps.`  
   -> `where only column subsampling helps.`
5. [A, rename] `2. Column sampling at K_s=250`  
   -> `2. Column subsampling at K_s=250`
6. [A, rename] `| 6 | Column sampling: which K_s;`  
   -> `| 6 | Column subsampling: which K_s;`
7. [A, rename] `p3_04 BBP sampling with the predicted K_s*`  
   -> `p3_04 BBP-priced column subsampling with the predicted K_s*`
8. [C, rank caveat] `Say so on the slide if the figure is shown.`  
   -> `Say so on the slide if the figure is shown. Exact vs r_true is partly true by construction (r_true counts components with l > 1). Detection rate is the primary metric.`
9. [D, closed decision] `| drop (over-reach) |`  
   -> `| DECIDED 11 Dec: KEEP one panel, labelled "precision sweep: same algorithms with eps raised ~1e9; not hardware" |`
10. [D, closed decision] `| adaptive, only if time before Feb |`  
   -> `| DECIDED 11 Dec: DROPPED (fixed b = 32) |`
11. [D, closed decision] `| yes if time; small, textbook |`  
   -> `| DECIDED 11 Dec: DROPPED (the FFT is not the source of the win) |`
12. [D, closed decision] `K slope ~1 (decision 8).`  
   -> `K slope ~1 (decision 8: dropped 11 Dec).`

### private/notes/part3_plan.md

1. [A, rename] `| p3_04 | ACA / CUR | done | column sampling follows BBP; ACA tiles never pay |`  
   -> `| p3_04 | ACA / CUR | done | column subsampling (sketching along K) follows BBP; ACA tiles never pay |`
2. [A, rename] `sampling 0.50x at K=250k |`  
   -> `column subsampling 0.50x at K=250k |`
3. [A, rename] `- **Along K:** column sampling (the C of CUR) prices its loss in advance`  
   -> `- **Along K:** column subsampling (BBP-priced; sketching along K, not compression of a sub-block) prices its loss in advance`
4. [A, rename] `where only sampling helps.`  
   -> `where only column subsampling helps.`
5. [A, rename] `2. Column sampling at K_s=250`  
   -> `2. Column subsampling at K_s=250`
6. [A, rename] `| 6 | Column sampling: which K_s;`  
   -> `| 6 | Column subsampling: which K_s;`
7. [A, rename] `p3_04 BBP sampling with the predicted K_s*`  
   -> `p3_04 BBP-priced column subsampling with the predicted K_s*`
8. [C, rank caveat] `Say so on the slide if the figure is shown.`  
   -> `Say so on the slide if the figure is shown. Exact vs r_true is partly true by construction (r_true counts components with l > 1). Detection rate is the primary metric.`
9. [D, closed decision] `| drop (over-reach) |`  
   -> `| DECIDED 11 Dec: KEEP one panel, labelled "precision sweep: same algorithms with eps raised ~1e9; not hardware" |`
10. [D, closed decision] `| adaptive, only if time before Feb |`  
   -> `| DECIDED 11 Dec: DROPPED (fixed b = 32) |`
11. [D, closed decision] `| yes if time; small, textbook |`  
   -> `| DECIDED 11 Dec: DROPPED (the FFT is not the source of the win) |`
12. [D, closed decision] `K slope ~1 (decision 8).`  
   -> `K slope ~1 (decision 8: dropped 11 Dec).`
13. [A, rename] `column sampling never does (BBP-priced`  
   -> `column subsampling never does (BBP-priced`
14. [A, rename] `| 11 | Column sampling on slides`  
   -> `| 11 | Column subsampling on slides`

### private/notes/part3_findings.md

1. [D, closed decision] `Success is GPS detection after projection, not speed alone. ⏎ `  
   -> `Success is GPS detection after projection, not speed alone. ⏎  ⏎ Pivot from Brick's ACA/CUR plan (accepted 11 Dec, Leon; the plan was not fixed): ACA on sub-blocks was tested and is negative; the scaling gain comes from the cheap rank inside Krylov. ⏎ `
2. [C, rank caveat] `give the same rank as estimate_rank on 160/160 runs, and identical detection. ⏎ `  
   -> `give the same rank as estimate_rank on 160/160 runs, and identical detection. ⏎    - Exact vs r_true is partly true by construction (r_true counts components with l > 1). Detection rate is the primary metric. ⏎ `
3. [A, rename] `4. **p3_04: ACA/CUR compression.**`  
   -> `4. **p3_04: ACA tiles and column subsampling (Brick's ACA/CUR).**`
4. [A, rename] `   - Column sampling works exactly as BBP predicts`  
   -> `   - Column subsampling (BBP-priced; sketching along K, not compression of a sub-block) works exactly as BBP predicts`
5. [A, rename] `evd is still fastest; column sampling ties it`  
   -> `evd is still fastest; column subsampling ties it`
6. [A, rename] `column sampling (K_s = 2000) has slope 0.76`  
   -> `column subsampling (K_s = 2000) has slope 0.76`
7. [A, rename] `   - Column sampling keeps detection at no K_s`  
   -> `   - Column subsampling keeps detection at no K_s`
8. [B, scaling wording] `Removing the rank bottleneck buys better scaling, not a faster default. At N = 128, K = 4000 the Part 2 evd pipeline stays fastest.`  
   -> `At realistic sizes (N = 128, K = 4000) the evd pipeline is fastest. Cheap-rank Krylov beats it only past N ~ 390 (about 25 antennas at L = 16) or about 100 taps, both beyond typical GNSS arrays. Along K, the realistic large axis, column subsampling gives at most 0.5x (K = 250k).`
9. [A, rename] `3. **Column sampling is BBP-priced, not "detection kept".**`  
   -> `3. **Column subsampling is BBP-priced, not "detection kept".**`
10. [A, rename] `- **BBP / column sampling.** Sampling K_s columns`  
   -> `- **BBP / column subsampling.** Subsampling K_s columns`
11. [D, closed decision] `A rank-adaptive b is not tried.`  
   -> `A rank-adaptive b is not tried (decision 5: dropped 11 Dec).`
12. [D, closed decision] `- The FFT route was not tried with blocked (overlap-save) correlations;`  
   -> `- The FFT route was not tried with blocked (overlap-save) correlations (decision 8: dropped 11 Dec, the FFT is not the source of the win);`

### private/notes/part3_for_alon.md

1. [B, scaling wording] `Removing the rank bottleneck buys better scaling, not a faster default. At N = 128, K = 4000 the Part 2 evd pipeline stays fastest.`  
   -> `At realistic sizes (N = 128, K = 4000) the evd pipeline is fastest. Cheap-rank Krylov beats it only past N ~ 390 (about 25 antennas at L = 16) or about 100 taps, both beyond typical GNSS arrays. Along K, the realistic large axis, column subsampling gives at most 0.5x (K = 250k).`
2. [A, rename] `3. **Column sampling is BBP-priced, not "detection kept".**`  
   -> `3. **Column subsampling is BBP-priced, not "detection kept".**`
3. [C, rank caveat] `6. **svd residual floor ~-34.7 dB** from sub-BBP wideband components, independent of K. ⏎ `  
   -> `6. **svd residual floor ~-34.7 dB** from sub-BBP wideband components, independent of K. ⏎  ⏎ Rank metric: Exact vs r_true is partly true by construction (r_true counts components with l > 1). Detection rate is the primary metric. (Figure 8 compares krylov_ranked with estimate_rank; p3_01 also shows r_true.) ⏎ `
4. [A, rename] `"Column sampling grows sublinearly in K`  
   -> `"Column subsampling grows sublinearly in K`
5. [A, rename] `column sampling pays a predictable`  
   -> `column subsampling pays a predictable`
6. [A, rename] `| column sampling: angle vs BBP`  
   -> `| column subsampling (BBP-priced): angle vs BBP`
7. [A, rename] `"Sampling follows BBP:`  
   -> `"Subsampling follows BBP:`
8. [A, rename] `- Row 11 (column sampling as a`  
   -> `- Row 11 (column subsampling as a`
9. [A, rename] `so sampling can never meet it.`  
   -> `so subsampling can never meet it.`

### private/notes/part2_findings.md

1. [D, closed decision] `complex64 as real single-precision hardware`  
   -> `complex64 as a precision sweep: same algorithms with eps raised ~1e9; not hardware`
2. [D, closed decision] `- complex64, detection after 2 passes [9]:`  
   -> `- complex64 (precision sweep: same algorithms with eps raised ~1e9; not hardware), detection after 2 passes [9]:`
3. [D, closed decision] `| svd of rounded X (c128) | 140 dB | none: data rounding alone is harmless | ⏎ `  
   -> `| svd of rounded X (c128) | 140 dB | none: data rounding alone is harmless | ⏎  ⏎ - rsvd outlasting svd in complex64 is unexplained. ⏎ `
4. [D, closed decision] `float32 hardware: ⏎ the svd (TSQR) pipeline;`  
   -> `complex64 precision sweep (not a hardware claim): ⏎ the svd (TSQR) pipeline;`

### private/notes/part1_findings.md

1. [C, rank caveat] `- **Caveat on "exact":** it is partly by construction, because 'r_true' counts components with ℓ > 1, about ⏎   1.7 dB above the edge at K = 4000. The 20% "over" of the MP rules costs nothing in detection. Detection is ⏎   the primary metric.`  
   -> `- **Caveat on "exact":** exact vs r_true is partly true by construction ('r_true' counts components with ℓ > 1, ⏎   about 1.7 dB above the edge at K = 4000). Detection rate is the primary metric. The 20% "over" of the MP rules ⏎   costs nothing in detection.`

### analysis/part3_aca.py

1. [A, rename] `"""Part 3 (p3_04): ACA compression of per-antenna tiles of X and column sampling (the C of CUR).`  
   -> `"""Part 3 (p3_04): ACA compression of per-antenna tiles of X, and column subsampling (BBP-priced).`
2. [A, rename] `sample_columns(X, K_s, rule, rng): uniform or squared-column-norm sampling without replacement;`  
   -> `sample_columns(X, K_s, rule, rng): column subsampling, i.e. sketching along K, not compression of a sub-block. ⏎   Uniform or squared-column-norm sampling without replacement;`

## 3. Mismatches
None (no predictions in a docs-only step).

## 4. Decisions taken without asking
1. **"BBP-priced" is added once per file** (the defining mention, or where the text explains what subsampling is), not
   to every occurrence: repeating it in every table cell would make the notes harder to read. Other occurrences say
   "column subsampling".
2. **"ACA / CUR" kept** in: the p3_04 Status row of both plans (step name = Brick's request), part3_findings section 1
   (Brick's question), the p3_04 heading as "(Brick's ACA/CUR)", the course link "ACA / CUR / skeletons (wk 10)",
   part2_findings section 7 ("Part 3 leads", what was planned then). "Norm sampling" / "uniform sampling" (sampling
   RULES inside subsampling) are unchanged.
3. **Caveat C placement.** Part 3's "same rank" statements compare methods with each other (krylov_ranked vs
   estimate_rank, HankelOp vs dense), which is not by construction. The caveat is added where r_true enters: the Part 1
   grid, plan caveat 6 (estimate_rank != r_true at 40 dB), the p3_01 bullet (its figure shows r_true), and once after
   the claim in part3_for_alon.
4. **Decision 1 also changes part2_findings' framing.** The setup called complex64 "real single-precision hardware" and
   the recommendation said "float32 hardware". Both now say "precision sweep ... not hardware", in line with the
   decision. The numbers are unchanged.
5. **Decisions 5 and 8 also noted where the notes mention them** (part3_findings limitations; plan "(decision 8)").
6. **Not edited (not in the file list):** figure names `p3_04_colsample_bbp` and the labeled copy
   `P3-05__column-sampling__follows-BBP-theory` (analysis/label_figs.py, FIGURES.md), and the step reports. Renaming
   figure files would break the references in the reports.
7. **The B sentence's "about 100 taps"** is the spec's wording; p3_05 measured the dense crossover at N ~ 690 (L ~ 86 at
   M = 8). Kept as given.

## 5. Limitations
- Docs only; no numbers changed. The specs/part3 plan copy has no rows 10-11 (it never had them); only rows 1/5/8 changed there.

## 6. Tests
145 before, 145 after (docstring-only code change). All pass.

## 7. Takeaway
The notes now say "column subsampling (BBP-priced)", lead with "evd is fastest at realistic sizes", flag rank-vs-r_true
as partly by construction, and record decisions 1 / 5 / 8 as closed (11 Dec).
