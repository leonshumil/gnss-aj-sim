"""Copy every figure in analysis/figs/ to analysis/figs/labeled/ under a descriptive name, and write analysis/FIGURES.md.

Run from the repo root: python -m analysis.label_figs   (after the figure scripts). Only the labeled copies are tracked.
The original names are kept (scripts, notes and reports refer to them); the labeled copies are for choosing slides.
Name = <part>-<order>[-MAIN|-backup]__<what it shows>__<what it says>. Order within a part = slide priority
(Part 3: part3_for_alon.md figure list; Part 2: p2_06 slide candidates first).
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "analysis" / "figs"
OUT = FIGS / "labeled"
INDEX = ROOT / "analysis" / "FIGURES.md"

# (original, labeled name, what it shows, the one sentence)
FIGURES = [
    # ---- Part 3 (acceleration) ----
    ("p3_05_time_vs_M", "P3-01-MAIN__time-vs-antennas__cheap-rank-Krylov-beats-evd",
     "whole pipeline (rank + U + projection) vs N along M (L = 16, K = 4000), 7 pipelines",
     "Dense krylov_ranked crosses evd at N ~ 390 across antennas; the FFT operator never does along M."),
    ("p3_05_time_vs_L", "P3-02__time-vs-taps__dense-and-FFT-Krylov-cross-evd",
     "same, vs N along L (M = 8)",
     "Dense Krylov crosses evd at N ~ 690, the FFT operator at ~730; at L = 128 the FFT is only ~10% faster."),
    ("p3_05_time_vs_K", "P3-03__time-vs-snapshots-K__column-sampling-sublinear",
     "same, vs K at N = 128",
     "Column sampling grows sublinearly in K (0.50x evd at K = 250k); the FFT route gets worse (slope 1.32)."),
    ("p3_07_dres_paired", "P3-04__paired-100-seeds__Krylov-equals-svd_sampling-pays-dB",
     "paired residual difference vs svd per seed, every variant, rule verdict",
     "evd and both Krylov routes equal svd; column sampling pays a predictable +4..13 dB."),
    ("p3_04_colsample_bbp", "P3-05__column-sampling__follows-BBP-theory",
     "column sampling: angle vs BBP, residual vs 10 log10(r/K_s), detection",
     "Sampling follows BBP: the speed-up is priced in dB before running it."),
    ("p3_07_sigma2_vs_jnr", "P3-06__noise-estimate-vs-JNR__fro-cancels_residual-exact",
     "krylov_ranked noise-estimate error vs JNR, fro vs residual mode",
     "Subtracting energies cancels from ~120 dB; forming the residual is exact to 140 dB (+41..62% cost)."),
    ("p3_01_cost_vs_N", "P3-07__rank-step-cost-vs-N__Krylov-removes-rank-bottleneck",
     "rank-step costs and the Krylov pipeline vs N",
     "One Krylov run gives the rank; at N = 128 it is still 6x evd."),
    ("p3_01_rank_agreement", "P3-08__Krylov-rank-vs-estimate_rank__160-of-160-agree",
     "krylov_ranked rank vs estimate_rank on 160 runs",
     "Same rank on 160/160 runs."),
    ("p3_02_rank_vs_tol", "P3-09__block-rank-vs-tolerance__no-low-rank-below-noise",
     "rank of sub-blocks of X vs tolerance (dB re noise level), 3 scenarios",
     "No block of X is low rank below its noise level; per-antenna blocks compress only for narrowband."),
    ("p3_03_matvec_vs_L", "P3-10__FFT-vs-GEMM-matvec-vs-taps__FFT-wins-only-from-L80",
     "dense GEMM vs FFT (Hankel) matvec time vs L",
     "Exact structure, but the FFT beats BLAS only from L ~ 80."),
    ("p3_04_aca_tradeoff", "P3-11__ACA-tiles-detection-vs-time__negative",
     "detection vs time for every compression variant",
     "ACA tiles never pay: no compression of noise, and when they compress they lose the noise model."),
    ("p3_03_pipeline_vs_L", "P3-12-backup__rank-U-pipelines-vs-taps__FFT-Krylov-crosses-evd-N700",
     "rank + U pipelines vs L: dense vs HankelOp Krylov vs evd",
     "The structured Krylov route crosses evd near N ~ 700."),
    ("p3_03_gram_vs_L", "P3-13-backup__structured-Gram-vs-herk__never-wins",
     "herk vs structured (Hankel) Gram time vs L",
     "The O(L) structured Gram loses to BLAS3 herk up to L = 128."),
    ("p3_08_cliff", "P3-14-backup__sampling-cliff__BBP-vs-sigma-bias-vs-measured",
     "weakest kept singular value of X[:, S] above the MP edge vs K_s: BBP, BBP - sigma_hat bias, measured",
     "BBP puts the cliff at 1200 columns, the sigma_hat bias at ~1480, measured ~1670."),
    # ---- Part 2 (algorithms) ----
    ("fig_p2_02a", "P2-01__accuracy-vs-passes__Krylov-q2-matches-svd",
     "median residual difference vs svd vs passes over X, per method",
     "Block Krylov q = 2 matches svd (< 0.1 dB) in 6 passes; rSVD needs ~10."),
    ("fig_p2_03a", "P2-02__backward-error-vs-JNR__evd-vs-svd-float64-float32",
     "backward error eta vs JNR, complex128 and complex64 panels, eps and eps*kappa guides",
     "evd's error grows with kappa, svd's does not."),
    ("fig_p2_03b", "P2-03__subspace-angle-vs-JNR__evd-squares-kappa",
     "angle to the reference subspace vs JNR, guides eps*kappa and eps*kappa^2, BBP floor",
     "evd squares the condition number (slope 2 vs 1), seen directly."),
    ("fig_p2_04d", "P2-04__pipeline-time-rank-plus-U__one-exact-factorization-wins",
     "rank + U pipelines: time vs N (M sweep) and vs K",
     "Once the rank is included, one exact factorization (evd/svd) wins."),
    ("fig_p2_02b", "P2-05__detection-rate-per-method-and-scenario",
     "GPS detection rate per method, bar groups per scenario; svd and U_true as lines", ""),
    ("fig_p2_03c", "P2-06__detection-vs-JNR__per-method-and-dtype",
     "detection rate vs JNR, one line per method and dtype", ""),
    ("fig_p2_04a", "P2-07__time-vs-N-antenna-sweep__per-method",
     "time vs N (M sweep), log-log, theory slopes, krylov/svd crossover", ""),
    ("fig_p2_04b", "P2-08__time-vs-K-and-vs-taps__per-method",
     "time vs K, and vs N for the L sweep", ""),
    ("fig_p2_04c", "P2-09__peak-memory-vs-N-and-K",
     "peak memory vs N (M sweep) and vs K", ""),
    # ---- Part 1 (rank rule) ----
    ("fig1_spectrum", "P1-01__singular-value-spectrum__MP-edge-and-predicted-spikes",
     "normalized singular values vs index (3 cases), MP edge, predicted spikes, r_true", ""),
    ("fig2_rank_rule", "P1-02__rank-rule-comparison__rank-error-and-detection",
     "histogram of r_hat - r_true per rule; detection rate and residual per rule", ""),
    ("fig2b_db_margin", "P1-03__rank-rule-margin-curve",
     "mp_db_margin rule vs margin m", ""),
    ("fig3_cost", "P1-04__cost-of-wrong-rank__residual-GPS-loss-detection",
     "residual, GPS loss and detection vs rank offset d; GPS overlap of extra directions", ""),
    ("fig4_gaps", "P1-05__spectral-gaps__subspace-angle-and-rSVD-power-iterations",
     "consecutive gaps vs index; angle to U_true vs gap; rSVD - SVD residual vs q", ""),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():                        # labeled/ is generated: start clean
        if old.suffix in (".png", ".pdf"):
            old.unlink()
    missing, rows = [], []
    for orig, name, what, say in FIGURES:
        found = False
        for ext in (".png", ".pdf"):
            src = FIGS / f"{orig}{ext}"
            if src.exists():
                shutil.copy2(src, OUT / f"{name}{ext}")
                found = True
        if not found:
            missing.append(orig)
        rows.append(f"| {name} | {orig} | {what} | {say} |")
    known = {o for o, *_ in FIGURES}
    unlabeled = sorted({p.stem for p in FIGS.glob("*.png")} - known)
    text = ["# Figure index",
            "",
            "Labeled copies: `analysis/figs/labeled/<name>.{png,pdf}` (tracked; regenerate with `python -m analysis.label_figs`",
            "after the figure scripts). The original file (not tracked) is `analysis/figs/<original>.{png,pdf}`.",
            "Order within a part = slide priority. MAIN = the main slide figure; backup = only if asked.",
            "",
            "| labeled name | original | what it shows | the one sentence |",
            "|---|---|---|---|", *rows, ""]
    if unlabeled:
        text += ["Figures without a label (add them to analysis/label_figs.py): " + ", ".join(unlabeled), ""]
    INDEX.write_text("\n".join(text))
    print(f"{len(FIGURES) - len(missing)} figures labeled in {OUT}")
    if missing:
        print("missing (run their scripts first): " + ", ".join(missing))
    if unlabeled:
        print("unlabeled: " + ", ".join(unlabeled))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
