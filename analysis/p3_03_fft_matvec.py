"""p3_03: exact fast products with X (HankelOp, FFT) and the structured Gram (hankel_gram) vs dense BLAS.

Run from the repo root: python -m analysis.p3_03_fft_matvec [--seeds 20 | --quick] [--replot]
E1 exactness: seed 0 (default, wideband): relative errors of matmat / rmatmat / fro2 / Gram; 20 seeds each:
   krylov_ranked dense vs HankelOp (r_hat, max angle, detection) and evd herk vs evd hankel_gram (r, angle).
E2-E4 timing, seed 0, one block per size: L in {8, 16, 32, 64, 128} at M = 8, K = 4000; K in {2e3, 4e3, 1e4, 4e4,
   1e5} at L = 16. All 11 callables of a size are timed in ONE interleaved group (p3_01 time_interleaved: warm-up,
   then 5 rounds, start rotated), after the p3_00 load gate (wait while 1-min load > 1.0, <= 5 x 60 s):
   E2 dense_mat (X V), dense_rmat (X^H U as (U^H X)^H), fft_mat, fft_rmat (HankelOp built once outside), b = 32;
   E3 herk (methods._gram) vs hankel_gram; E4 pipelines: pipe_svd, pipe_evd (herk), evd_gram (hankel_gram + eigh +
   rank), kr_dense (krylov_ranked on X), kr_hankel (krylov_ranked on HankelOp(S, L), construction included).
   krylov_ranked uses b = min(32, N // 3) (N = 64 at L = 8 cannot hold 3 blocks of 32).
Single thread: OMP / MKL / OPENBLAS = 1 before numpy, scipy.fft workers = 1.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.common import RESULTS, cache, parse_args, run, savefig  # noqa: E402
from analysis.methods import _gram, find_U_ranked, project  # noqa: E402
from analysis.p3_01_cheap_rank import time_interleaved, wait_for_quiet  # noqa: E402
from analysis.part1_gaps import gap_scenarios  # noqa: E402
from analysis.part2_cost import crossover, environment  # noqa: E402
from analysis.part3_fast import HankelOp, evd_ranked_gram, hankel_gram  # noqa: E402
from analysis.part3_rank import DenseOp, fro2, krylov_ranked  # noqa: E402
from sim import default_config, metrics, simulate  # noqa: E402
from sim.provenance import stamp  # noqa: E402

B = 32
SWEEPS = {"L": [(8, L, 4000) for L in (8, 16, 32, 64, 128)],
          "K": [(8, 16, K) for K in (2000, 4000, 10_000, 40_000, 100_000)]}
MATVEC = ("dense_mat", "dense_rmat", "fft_mat", "fft_rmat")
GRAM = ("herk", "hankel_gram")
PIPES = ("pipe_svd", "pipe_evd", "evd_gram", "kr_dense", "kr_hankel")
TIMED = MATVEC + GRAM + PIPES
COLORS = {"dense_mat": "#222222", "dense_rmat": "#888780", "fft_mat": "#1D9E75", "fft_rmat": "#9FE1CB",
          "herk": "#222222", "hankel_gram": "#1D9E75",
          "pipe_svd": "#222222", "pipe_evd": "#888780", "evd_gram": "#7F77DD", "kr_dense": "#D4537E",
          "kr_hankel": "#1D9E75"}
LABELS = {"dense_mat": "dense X V (GEMM)", "dense_rmat": "dense X^H U (GEMM)", "fft_mat": "HankelOp X V (FFT)",
          "fft_rmat": "HankelOp X^H U (FFT)", "herk": "X X^H / K by herk (Part 2)",
          "hankel_gram": "X X^H / K by hankel_gram (lag prefix sums)", "pipe_svd": "svd pipeline (Part 2)",
          "pipe_evd": "evd pipeline, herk (Part 2)", "evd_gram": "evd pipeline, hankel_gram",
          "kr_dense": "krylov_ranked, dense X (p3_01)", "kr_hankel": "krylov_ranked, HankelOp"}


def scenarios() -> dict:
    return {"default": default_config(), "wideband": gap_scenarios()["wide"]}


def kr_b(N: int, q: int = 2) -> int:
    return min(B, N // (q + 1))


# ---------- E1: exactness ----------

def _rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def exact_seed0(cfg) -> dict:
    out = run(cfg, 0)
    X, S = out["X"], out["S"]
    op = HankelOp(S, cfg.L)
    rng = np.random.default_rng(0)
    V = rng.standard_normal((cfg.K, B)) + 1j * rng.standard_normal((cfg.K, B))
    U = rng.standard_normal((X.shape[0], B)) + 1j * rng.standard_normal((X.shape[0], B))
    C = _gram(X)
    return {"mat_err": _rel(op.matmat(V), X @ V), "rmat_err": _rel(op.rmatmat(U), X.conj().T @ U),
            "fro2_err": abs(op.fro2() / fro2(X) - 1),
            "gram_err": _rel(hankel_gram(S, cfg.L), np.triu(C) + np.triu(C, 1).conj().T)}


def exact_seeds(cfg, n_seeds: int) -> dict:
    rows = []
    g = cfg.gps[0]
    for seed in range(n_seeds):
        out = run(cfg, seed)
        X, S = out["X"], out["S"]
        cd = out["meta"]["code_delay"][g.prn]
        r_d, U_d, _ = krylov_ranked(X, seed=seed, cfg_like=cfg)
        r_h, U_h, _ = krylov_ranked(HankelOp(S, cfg.L), seed=seed, cfg_like=cfg)
        r_e, U_e, _ = find_U_ranked(X, "evd", cfg_like=cfg)
        r_g, U_g = evd_ranked_gram(hankel_gram(S, cfg.L), cfg.K, cfg_like=cfg)
        det = [metrics.detect(project(U, X)[0], g.prn, cfg.fs, g.doppler_hz, cd)["detected"] for U in (U_d, U_h)]
        rows.append([r_d, r_h, metrics.max_angle(U_h, U_d) if r_h == r_d else np.nan, det[0], det[1],
                     r_e, r_g, metrics.max_angle(U_g, U_e) if r_g == r_e else np.nan])
    return np.array(rows, dtype=float)


EXACT_COLS = ("r_kr_dense", "r_kr_hankel", "angle_kr", "det_kr_dense", "det_kr_hankel", "r_evd_herk", "r_evd_gram",
              "angle_evd")


# ---------- E2-E4: timing ----------

def make(M: int, L: int, K: int):
    cfg = replace(default_config(), M=M, L=L, K=K, seed=0)
    out = simulate(cfg, return_parts=False)
    return cfg, out["X"], out["S"]


def callables(cfg, X, S) -> dict:
    N, K = X.shape
    op, dop = HankelOp(S, cfg.L), DenseOp(X)
    rng = np.random.default_rng(1)
    V = rng.standard_normal((K, B)) + 1j * rng.standard_normal((K, B))
    U = np.linalg.qr(rng.standard_normal((N, B)) + 1j * rng.standard_normal((N, B)))[0]
    b = kr_b(N)
    return {"dense_mat": lambda: dop.matmat(V), "dense_rmat": lambda: dop.rmatmat(U),
            "fft_mat": lambda: op.matmat(V), "fft_rmat": lambda: op.rmatmat(U),
            "herk": lambda: _gram(X), "hankel_gram": lambda: hankel_gram(S, cfg.L),
            "pipe_svd": lambda: find_U_ranked(X, "svd", cfg_like=cfg),
            "pipe_evd": lambda: find_U_ranked(X, "evd", cfg_like=cfg),
            "evd_gram": lambda: evd_ranked_gram(hankel_gram(S, cfg.L), K, cfg_like=cfg),
            "kr_dense": lambda: krylov_ranked(X, b=b, cfg_like=cfg),
            "kr_hankel": lambda: krylov_ranked(HankelOp(S, cfg.L), b=b, cfg_like=cfg)}


def compute_cost() -> dict:
    data = {}
    for sweep, sizes in SWEEPS.items():
        for i, (M, L, K) in enumerate(sizes):
            cfg, X, S = make(M, L, K)
            fns = callables(cfg, X, S)
            r_d, _, info_d = fns["kr_dense"]()
            r_h, _, info_h = fns["kr_hankel"]()
            r_e = fns["pipe_evd"]()[0]
            r_g = fns["evd_gram"]()[0]
            row = {"N": M * L, "K": K, "L": L, "r_kr_dense": r_d, "r_kr_hankel": r_h, "r_evd": r_e, "r_evd_gram": r_g,
                   "kr_b": kr_b(M * L), "kr_saturated": float(info_d["saturated"]), "kr_b_final": info_d["b"]}
            gate = wait_for_quiet()
            row.update(gate)
            for lb, t in time_interleaved(fns).items():
                row[f"{lb}__t_median"], row[f"{lb}__t_min"] = t["median"], t["min"]
            for k, v in row.items():
                data.setdefault(f"{sweep}__{k}", np.full(len(sizes), np.nan))[i] = v
            print(f"  {sweep} L={L} K={K}: load {gate['load1_first']:.2f} -> {gate['load1']:.2f} "
                  f"({gate['load_waits']} waits{', FLAGGED' if gate['load_flagged'] else ''}); r {r_d}/{r_h}/{r_e}/{r_g}"
                  f"{' kr saturated' if info_d['saturated'] else ''}; "
                  + ", ".join(f"{lb} {1e3 * row[lb + '__t_median']:.1f}" for lb in TIMED) + " ms", flush=True)
            del X, S, fns
    return data


def compute(n_seeds: int) -> dict:
    data = {}
    print("E1 exactness:", flush=True)
    for name, cfg in scenarios().items():
        for k, v in exact_seed0(cfg).items():
            data[f"exact0_{name}__{k}"] = np.array(v)
        arr = exact_seeds(cfg, n_seeds)
        for j, c in enumerate(EXACT_COLS):
            data[f"exact_{name}__{c}"] = arr[:, j]
        print(f"  {name}: seed 0 errors " + ", ".join(f"{k} {float(data[f'exact0_{name}__{k}']):.1e}"
                                                  for k in ("mat_err", "rmat_err", "fro2_err", "gram_err"))
              + f"; r equal {int(np.sum(arr[:, 0] == arr[:, 1]))}/{n_seeds}, max angle {np.nanmax(arr[:, 2]):.1e}",
              flush=True)
    print("E2-E4 timing:", flush=True)
    data.update(compute_cost())
    return data


# ---------- summary ----------

def _fit(x, y) -> float | None:
    ok = np.isfinite(y) & (y > 0)
    return round(float(np.polyfit(np.log10(x[ok]), np.log10(y[ok]), 1)[0]), 3) if ok.sum() >= 2 else None


def summarize(data: dict, n_seeds: int) -> dict:
    out = {"exactness": {}, "sweeps": {}, "slopes": {}, "crossover_L": {}}
    for name in scenarios():
        e0 = {k: float(data[f"exact0_{name}__{k}"]) for k in ("mat_err", "rmat_err", "fro2_err", "gram_err")}
        a = {c: data[f"exact_{name}__{c}"] for c in EXACT_COLS}
        out["exactness"][name] = {
            "seed0_rel_errors": e0,
            "kr_r_equal": int(np.sum(a["r_kr_dense"] == a["r_kr_hankel"])), "n_seeds": n_seeds,
            "kr_max_angle_rad": float(np.nanmax(a["angle_kr"])),
            "detection_rate": {"kr_dense": float(a["det_kr_dense"].mean()), "kr_hankel": float(a["det_kr_hankel"].mean())},
            "detection_same_per_seed": int(np.sum(a["det_kr_dense"] == a["det_kr_hankel"])),
            "evd_r_equal": int(np.sum(a["r_evd_herk"] == a["r_evd_gram"])),
            "evd_max_angle_rad": float(np.nanmax(a["angle_evd"]))}
    for sweep, sizes in SWEEPS.items():
        x = data[f"{sweep}__{'L' if sweep == 'L' else 'K'}"]
        rows = []
        for i in range(len(sizes)):
            t = {lb: 1e3 * float(data[f"{sweep}__{lb}__t_median"][i]) for lb in TIMED}
            rows.append({"N": int(data[f"{sweep}__N"][i]), "K": int(data[f"{sweep}__K"][i]),
                         "L": int(data[f"{sweep}__L"][i]),
                         "ranks": {k: int(data[f"{sweep}__{k}"][i]) for k in ("r_kr_dense", "r_kr_hankel", "r_evd",
                                                                               "r_evd_gram")},
                         "kr_b": int(data[f"{sweep}__kr_b"][i]), "kr_saturated": bool(data[f"{sweep}__kr_saturated"][i]),
                         "load": {k: float(data[f"{sweep}__{k}"][i]) for k in ("load1_first", "load1", "load_waits",
                                                                              "load_flagged")},
                         "t_median_ms": t,
                         "ratios": {"dense_mat / fft_mat": t["dense_mat"] / t["fft_mat"],
                                    "dense_rmat / fft_rmat": t["dense_rmat"] / t["fft_rmat"],
                                    "herk / hankel_gram": t["herk"] / t["hankel_gram"],
                                    "kr_hankel / kr_dense": t["kr_hankel"] / t["kr_dense"],
                                    "kr_hankel / pipe_evd": t["kr_hankel"] / t["pipe_evd"],
                                    "kr_hankel / pipe_svd": t["kr_hankel"] / t["pipe_svd"],
                                    "evd_gram / pipe_evd": t["evd_gram"] / t["pipe_evd"]}})
        out["sweeps"][sweep] = rows
        out["slopes"][sweep] = {lb: _fit(x, data[f"{sweep}__{lb}__t_median"]) for lb in TIMED}
    L = data["L__L"]
    for fast, ref in (("fft_mat", "dense_mat"), ("fft_rmat", "dense_rmat"), ("hankel_gram", "herk"),
                      ("kr_hankel", "pipe_evd"), ("kr_hankel", "kr_dense"), ("kr_hankel", "pipe_svd"),
                      ("evd_gram", "pipe_evd")):
        out["crossover_L"][f"{fast}_vs_{ref}"] = crossover(L, data[f"L__{fast}__t_median"], data[f"L__{ref}__t_median"])
    return out


def predictions(s: dict) -> dict:
    Ls = {r["L"]: r for r in s["sweeps"]["L"]}
    ex = s["exactness"]
    return {
        "P1 exact; r_hat 20/20; detection identical": {
            n: {"max seed-0 rel error": max(e["seed0_rel_errors"].values()), "r equal": e["kr_r_equal"],
                "max angle": e["kr_max_angle_rad"], "detection same": e["detection_same_per_seed"]} for n, e in ex.items()},
        "P2 matvec dense/FFT: break-even L 16-32, 2-3x at 64, 5x at 128": {
            "dense_mat / fft_mat by L": {L: r["ratios"]["dense_mat / fft_mat"] for L, r in Ls.items()},
            "dense_rmat / fft_rmat by L": {L: r["ratios"]["dense_rmat / fft_rmat"] for L, r in Ls.items()},
            "break-even L (mat, rmat)": [s["crossover_L"]["fft_mat_vs_dense_mat"], s["crossover_L"]["fft_rmat_vs_dense_rmat"]],
            "ratio vs K": {r["K"]: r["ratios"]["dense_mat / fft_mat"] for r in s["sweeps"]["K"]}},
        "P3 hankel_gram slower at L = 16; break-even L 32-64": {
            "herk / hankel_gram by L": {L: r["ratios"]["herk / hankel_gram"] for L, r in Ls.items()},
            "break-even L": s["crossover_L"]["hankel_gram_vs_herk"]},
        "P4 kr_hankel beats evd only at L >= 64": {
            "kr_hankel / pipe_evd by L": {L: r["ratios"]["kr_hankel / pipe_evd"] for L, r in Ls.items()},
            "crossover L": s["crossover_L"]["kr_hankel_vs_pipe_evd"]},
        "P5 slopes in L (dense 1, FFT ~0, herk 2, hankel_gram 1)": s["slopes"]["L"],
    }


# ---------- figures ----------

def _style(ax, xlabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.minorticks_off()


def plot_group(data: dict, s: dict, labels, name: str, title: str) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for ax, sweep, xk, xlabel in ((axes[0], "L", "L", "L taps (M = 8, K = 4000; N = 8 L)"),
                                  (axes[1], "K", "K", "K (M = 8, L = 16)")):
        x = data[f"{sweep}__{xk}"]
        for lb in labels:
            ls = "-" if lb.startswith(("fft", "hankel", "kr_hankel", "evd_gram")) else "--"
            ax.plot(x, 1e3 * data[f"{sweep}__{lb}__t_median"], ls=ls, marker="o", ms=5,
                    lw=2.6 if lb in ("kr_hankel", "fft_mat", "hankel_gram") else 1.8, color=COLORS[lb], label=LABELS[lb])
        _style(ax, xlabel)
        ax.set_xticks(x, [f"{int(v)}" for v in x])
        ax.set_ylabel("time per call, ms (median of 5, 1 thread)")
        sl = s["slopes"][sweep]
        ax.set_title(f"vs {sweep}: slopes " + ", ".join(f"{lb} {sl[lb]:.2f}" for lb in labels if sl[lb] is not None),
                     fontsize=8.5, loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(labels), 3), fontsize=8.5, frameon=False)
    fig.suptitle(title, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    paths = savefig(fig, name)
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p3_03_fft_matvec", lambda: compute(args.seeds), args.replot)
    n_seeds = int(data["exact_default__r_kr_dense"].size)
    summary = summarize(data, n_seeds)
    summary["predictions_vs_measured"] = predictions(summary)
    summary["environment"] = environment()
    xc = summary["crossover_L"]
    paths = (plot_group(data, summary, MATVEC, "p3_03_matvec_vs_L",
                        f"p3_03: exact matvec, b = {B}: dense GEMM (dashed) vs FFT (solid). Break-even L: X V "
                        f"{xc['fft_mat_vs_dense_mat'] or 'none'}, X^H U {xc['fft_rmat_vs_dense_rmat'] or 'none'}")
             + plot_group(data, summary, GRAM, "p3_03_gram_vs_L",
                          f"p3_03: X X^H / K, herk vs hankel_gram (exact). Break-even L: {xc['hankel_gram_vs_herk'] or 'none ≤ 128'}")
             + plot_group(data, summary, PIPES, "p3_03_pipeline_vs_L",
                          "p3_03: rank + U pipelines. krylov_ranked HankelOp = evd pipeline at L ≈ "
                          f"{xc['kr_hankel_vs_pipe_evd'] or 'none ≤ 128'}"))
    summary["provenance"] = stamp()
    summary["provenance"]["timing_load1"] = {f"{sw} L={r['L']} K={r['K']}": r["load"]
                                             for sw in SWEEPS for r in summary["sweeps"][sw]}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p3_03_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
