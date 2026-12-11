# p2_04: cost vs M, L, K (criterion: COST)

Read `p2_00_context.md` first. Accuracy settings are fixed by p2_02 and p2_03. No new methods in this step.

## Question
How do time and memory grow with N = M·L, K and r for each method? Do the measured log-log slopes match the theory?
At what size does a fast method actually beat the exact SVD?

## Methods timed (complex128 unless stated)
svd, evd, rrqr, rsvd (p=10, q=4), krylov (p=10, q=2) default, krylov half_qr. Also time separately:
- `project` (one pass), and
- the rank step: `estimate_rank(X)`, which needs all singular values, so its cost is about N²K whatever method follows it.

## Script: `analysis/part2_cost.py`
- **Sweeps:** default scenario, seed 0. Timing uses repeats, not seeds.
  - **M** = 4, 8, 16, 32 at L = 16, K = 4000 (N = 64..512). r should stay constant here.
  - **L** = 8, 16, 32, 64 at M = 8, K = 4000 (N = 64..512). r grows with L (wideband Slepian count).
  - **K** = 1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5 at M = 8, L = 16.
  - Log r for every size. If krylov raises on b(q+1) > N, skip that cell and say so.
- **Timing:** single thread (p2_00). One warm-up call, then 5 repeats; report the median and the min.
  Generate X outside the timed region. Do not run pytest or anything else heavy during the sweep
  (p2_03 saw a timing test fail under load). Record `np.show_config()` BLAS info and the CPU model in the summary.
- **Memory:** `tracemalloc` peak during the call, minus the baseline, so X itself is not counted. Validate it on a
  known allocation first (see test 3).
- **complex64:** one extra point at the default size (M=8, L=16, K=4000) for every method: time and memory.
- **Summary** `analysis/results/p2_04_summary.json`: per sweep, method and size, the median time, min time,
  peak memory and r. Fitted slopes of log time and log memory against log N (M sweep and L sweep separately) and
  against log K. Theory slopes next to them. The crossover N where krylov becomes faster than svd.

## Theory (leading terms; put this table in the module docstring)
| Method | Flops | Extra memory |
|---|---|---|
| svd (TSQR) | ~N²K (QR of X^H) + N³ | ~NK (Q factor) |
| evd | ~N²K (forming XX^H) + N³ (eigh) | ~N² |
| rrqr (scipy, full) | ~N²K | ~NK |
| rsvd q=4 | (2q+2)·NK(r+p) + QRs of K×b, N×b | ~K(r+p) |
| krylov q=2 | (2q+2)·NKb + orthogonalization + final svd of B: K·(b(q+1))² | ~Nb(q+1) + K·b(q+1) |
| project | 2NKr | ~NK (output) |
| estimate_rank | ~N²K (singular values only) | ~NK |

b = r + p.

## Predictions
| Item | Prediction |
|---|---|
| Slope vs K | ~1 for every method (the N³ terms are small at N=128) |
| Slope vs N, M sweep (r fixed) | svd, evd, rrqr, estimate_rank ~2 (measured maybe 1.6-2: small sizes run below BLAS peak); rsvd, krylov, project ~1 |
| Slope vs N, L sweep (r grows) | rsvd, krylov steeper than in the M sweep (~1.5), because b grows with L |
| evd vs svd time | evd 2-3× faster at the same N²K: one GEMM (BLAS-3) against Householder QR |
| krylov vs svd at default N=128 | about equal (ratio ≈ N/(6b) ≈ 1). krylov wins only for N well above 6b ≈ 130: ~4× at N=512 |
| krylov final svd of B | not negligible: K·(b(q+1))² is the same order as the matvecs at default |
| half_qr overhead | +10-20% over default krylov (an extra K×b QR per half-step, about b/N) |
| estimate_rank | costs about as much as svd. So the speed-up of fast methods disappears unless the rank comes cheaply (a Part 3 topic) |
| complex64 | about 2× faster than complex128 and half the memory |

## Figures
- **fig_p2_04a** (the slide figure): time vs N, M sweep, log-log. One line per method, estimate_rank dashed.
  Theory guide lines for slopes 1 and 2. Mark the krylov/svd crossover.
- **fig_p2_04b:** time vs K, and time vs N for the L sweep.
- **fig_p2_04c:** peak memory vs N (M sweep) and vs K.

## Tests (`tests/analysis/test_part2_cost.py`)
1. The theory flops function scales correctly: doubling N gives 4× for svd and 2× for krylov at fixed r and K.
2. The timing harness returns positive times, and median ≥ min.
3. The memory harness, run on a known allocation of N×K complex128, reports 16·N·K bytes within 5%.

STOP after the report.
