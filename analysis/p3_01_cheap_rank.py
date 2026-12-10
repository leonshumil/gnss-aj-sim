"""p3_01: cheap rank. Rank (and U) without svdvals(X): existing spectrum sources (a) and one block Krylov run (b).

Run from the repo root: python -m analysis.p3_01_cheap_rank [--seeds 20 | --quick] [--replot]
(a) spectrum sources for estimate_rank(X, cfg, s=...): a1 svdvals(X) (= estimate_rank(X)), a2 TSQR R of X^H then
    svdvals(R), a3 eigvalsh(X X^H / K) (herk), s = sqrt(K max(lam, 0)), a4 find_U_ranked svd / evd (rank by-product).
(b) analysis.part3_rank.krylov_ranked(X, b=32, q=2, p=10, seed=seed): rank from Ritz values + ||X||_F^2 fixed point.
E1: default and wideband (p1_04 gap_scenarios()["wide"]) at K = 4000 and 20000; E2: default with the strongest
jammer at 40 / 60 / 80 / 100 dB (part2_stability.config_at); 20 seeds each, complex128, one X per seed shared by
every source. Graded against the svd pipeline (find_U_ranked svd): detection, residual_jnr_db, gps_loss_db.
E3: timing, seed 0, K = 4000 at N = 128 / 256 / 512 (M = 8, L = 16 / 32 / 64) and N = 256 as M = 16, L = 16; K = 1e4 and
4e4 at N = 128. Single thread (env set before numpy; no scipy.fft in this step). Each size waits for a 1-min load
average <= 1.0 (60 s waits, <= 5, then runs and flags; recorded in the JSON provenance). One warm-up call each, then 5 repeats, median; the repeats are
INTERLEAVED (each repeat calls all 7 callables, start rotated) so that background load hits every method alike and
the ratios survive it (part2_cost.time_call times one callable back-to-back).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                   # single thread, before numpy is imported

import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter, sleep  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.linalg as sl  # noqa: E402

from analysis.common import RESULTS, cache, mp_edge, parse_args, run, savefig, sigma_hat, svals  # noqa: E402
from analysis.methods import _gram, _r_factor, find_U, find_U_ranked, project  # noqa: E402
from analysis.part1_gaps import gap_scenarios  # noqa: E402
from analysis.part1_rank_rule import db_margin, estimate_rank, gps_margin_db  # noqa: E402
from analysis.part2_cost import crossover, environment, make_X  # noqa: E402
from analysis.part2_stability import config_at  # noqa: E402
from analysis.part3_rank import krylov_ranked  # noqa: E402
from sim import default_config, metrics  # noqa: E402
from sim.provenance import stamp  # noqa: E402

B, Q, P = 32, 2, 10
REPEATS = 5
LOAD_MAX, LOAD_WAIT_S, LOAD_RETRIES = 1.0, 60, 5          # p3_00: gate every timing block on the 1-min load average
_F = {"check_finite": False}
E1 = ("default_K4000", "default_K20000", "wide_K4000", "wide_K20000")
E2 = ("jnr40", "jnr60", "jnr80", "jnr100")
CASES = E1 + E2
SOURCES = ("a2", "a3", "svd_pipe", "evd_pipe", "kr")              # compared with a1 = estimate_rank(X)
SOURCE_LABELS = {"a2": "(a)2 TSQR svdvals(R)", "a3": "(a)3 eigvalsh(XX^H)", "svd_pipe": "(a)4 svd pipeline",
                 "evd_pipe": "(a)4 evd pipeline", "kr": "(b) krylov_ranked"}
FIELDS = ("r_true", "r_a1", "r_a2", "r_a3", "r_svd_pipe", "r_evd_pipe", "r_kr", "sigma_hat", "sigma2_kr",
          "saturated", "n_runs", "b_final", "iterations", "orth_loss", "interlace", "theta_err_r", "s_r_db", "s_r1_db",
          "det_svd", "det_kr", "peak_svd", "peak_kr", "res_svd", "res_kr", "gl_svd", "gl_kr")
TIMED = ("estimate_rank", "rank_tsqr", "rank_eigvalsh", "pipe_evd", "pipe_svd", "krylov_ranked", "pipe_er_krylov")
SIZES = {"L": [(8, 16, 4000), (8, 32, 4000), (8, 64, 4000)], "M": [(16, 16, 4000)],
         "K": [(8, 16, 4000), (8, 16, 10_000), (8, 16, 40_000)]}
COLORS = {"estimate_rank": "#D4537E", "rank_tsqr": "#7F77DD", "rank_eigvalsh": "#378ADD", "pipe_evd": "#888780",
          "pipe_svd": "#222222", "krylov_ranked": "#1D9E75", "pipe_er_krylov": "#BA7517"}
STYLE = {"estimate_rank": "--", "rank_tsqr": "--", "rank_eigvalsh": "--", "pipe_er_krylov": ":"}
TIME_LABELS = {"estimate_rank": "estimate_rank(X) (a1, rank only)", "rank_tsqr": "(a)2 TSQR svdvals(R) (rank only)",
               "rank_eigvalsh": "(a)3 eigvalsh(XX^H) (rank only)", "pipe_evd": "evd pipeline (rank + U)",
               "pipe_svd": "svd pipeline (rank + U)", "krylov_ranked": "krylov_ranked (rank + U)",
               "pipe_er_krylov": "estimate_rank + krylov q=2 (Part 2)"}


def case_config(name: str):
    if name.startswith("jnr"):
        return config_at(float(name[3:]))
    scen, k = name.split("_K")
    base = default_config() if scen == "default" else gap_scenarios()["wide"]
    return replace(base, K=int(k))


# ---------- spectrum sources ----------

def s_tsqr(X: np.ndarray) -> np.ndarray:
    """(a)2: singular values of the N x N R of X^H (the conjugate copy is QR'd in place)."""
    return np.asarray(sl.svdvals(_r_factor(X.conj().T), **_F), np.float64)


def s_eig(X: np.ndarray) -> np.ndarray:
    """(a)3: s = sqrt(K max(lambda, 0)) from eigvalsh(X X^H / K) (herk upper triangle), descending."""
    w = sl.eigvalsh(_gram(X), lower=False, **_F)[::-1]
    return np.sqrt(X.shape[1] * np.clip(np.asarray(w, np.float64), 0, None))


# ---------- E1 / E2: agreement ----------

def run_seed(cfg, seed: int) -> dict:
    out = run(cfg, seed)
    X, XJ, XG = out["X"], out["XJ"], out["XG"]
    N, K = X.shape
    g = cfg.gps[0]
    cd = out["meta"]["code_delay"][g.prn]
    s = svals(X)
    r1 = estimate_rank(X, cfg, s=s)
    r_svd, U_svd, _ = find_U_ranked(X, "svd", cfg_like=cfg)
    r_kr, U_kr, info = krylov_ranked(X, b=B, q=Q, p=P, seed=seed, check=True, cfg_like=cfg)
    sh = sigma_hat(s, N, K, min(r1, N // 2))              # rule_mp_iter's sigma at its fixed point
    thr = (1 + db_margin(gps_margin_db(cfg))) * sh * np.sqrt(K) * mp_edge(N / K)
    th = info["theta"]
    res = {"r_true": int(out["meta"]["r_true"]), "r_a1": r1, "r_a2": estimate_rank(X, cfg, s=s_tsqr(X)),
           "r_a3": estimate_rank(X, cfg, s=s_eig(X)), "r_svd_pipe": r_svd,
           "r_evd_pipe": find_U_ranked(X, "evd", cfg_like=cfg)[0], "r_kr": r_kr, "sigma_hat": sh,
           "sigma2_kr": info["sigma2"], "saturated": float(info["saturated"]), "n_runs": info["n_runs"],
           "b_final": info["b"], "iterations": info["iterations"], "orth_loss": info["orth_loss"],
           "interlace": float(np.max(th - s[:len(th)]) / s[0]),
           "theta_err_r": float((s[r1 - 1] - th[r1 - 1]) / s[r1 - 1]) if r1 else np.nan,
           "s_r_db": float(20 * np.log10(s[r1 - 1] / thr)) if r1 else np.nan,   # weakest counted, dB over threshold
           "s_r1_db": float(20 * np.log10(s[r1] / thr))}                          # strongest uncounted
    for tag, U in (("svd", U_svd), ("kr", U_kr)):
        d = metrics.detect(project(U, X)[0], g.prn, cfg.fs, g.doppler_hz, cd)
        res.update({f"det_{tag}": float(d["detected"]), f"peak_{tag}": d["peak_ratio"],
                    f"res_{tag}": metrics.residual_jnr_db(XJ, U), f"gl_{tag}": metrics.gps_loss_db(XG, U)})
    return res


def compute_agreement(n_seeds: int) -> dict:
    data = {}
    for case in CASES:
        cfg = case_config(case)
        rows = [run_seed(cfg, seed) for seed in range(n_seeds)]
        for f in FIELDS:
            data[f"{case}__{f}"] = np.array([r[f] for r in rows], dtype=float)
        d = {f: data[f"{case}__{f}"] for f in ("r_a1", "r_kr", "r_true", "saturated")}
        print(f"  {case}: r_kr = a1 on {int(np.sum(d['r_kr'] == d['r_a1']))}/{n_seeds}, a1 = r_true on "
              f"{int(np.sum(d['r_a1'] == d['r_true']))}/{n_seeds}, saturated {int(d['saturated'].sum())}", flush=True)
    return data


# ---------- E3: cost ----------

def callables(X, cfg) -> dict:
    return {"estimate_rank": lambda: estimate_rank(X, cfg),
            "rank_tsqr": lambda: estimate_rank(X, cfg, s=s_tsqr(X)),
            "rank_eigvalsh": lambda: estimate_rank(X, cfg, s=s_eig(X)),
            "pipe_evd": lambda: find_U_ranked(X, "evd", cfg_like=cfg),
            "pipe_svd": lambda: find_U_ranked(X, "svd", cfg_like=cfg),
            "krylov_ranked": lambda: krylov_ranked(X, b=B, q=Q, p=P, cfg_like=cfg),
            "pipe_er_krylov": lambda: find_U(X, estimate_rank(X, cfg), "krylov", p=P, q=Q, half_qr=True)}


def time_interleaved(fns: dict, repeats: int = REPEATS) -> dict:
    """One warm-up call each, then `repeats` rounds; round i calls every fn once, starting at a rotated position."""
    labels = list(fns)
    for lb in labels:
        fns[lb]()
    ts = {lb: [] for lb in labels}
    for i in range(repeats):
        for lb in labels[i % len(labels):] + labels[:i % len(labels)]:
            t0 = perf_counter()
            fns[lb]()
            ts[lb].append(perf_counter() - t0)
    return {lb: {"median": float(np.median(v)), "min": float(np.min(v))} for lb, v in ts.items()}


def load_average() -> list[float]:
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]] if Path("/proc/loadavg").exists() else []


def wait_for_quiet() -> dict:
    """p3_00: if the 1-min load average is > LOAD_MAX, wait LOAD_WAIT_S and retry (<= LOAD_RETRIES times); then run
    anyway and flag. Our own process is idle while it waits."""
    first = load = load_average()[0]
    waits = 0
    while load > LOAD_MAX and waits < LOAD_RETRIES:
        sleep(LOAD_WAIT_S)
        waits += 1
        load = load_average()[0]
    return {"load1_first": first, "load1": load, "load_waits": waits, "load_flagged": float(load > LOAD_MAX)}


def compute_cost() -> dict:
    data = {}
    for sweep, sizes in SIZES.items():
        for i, (M, L, K) in enumerate(sizes):
            cfg, X = make_X(M, L, K)
            fns = callables(X, cfg)
            r1 = fns["estimate_rank"]()
            r_kr, _, info = fns["krylov_ranked"]()
            row = {"N": M * L, "K": K, "M": M, "L": L, "r": r1, "r_kr": r_kr, "r_tsqr": fns["rank_tsqr"](),
                   "r_eig": fns["rank_eigvalsh"](), "saturated": float(info["saturated"]), "b_final": info["b"],
                   "n_runs": info["n_runs"], "kr_first_run_s": info["runs"][0]["time_s"]}
            gate = wait_for_quiet()
            row.update(gate)
            for label, t in time_interleaved(fns).items():
                row[f"{label}__t_median"], row[f"{label}__t_min"] = t["median"], t["min"]
            for k, v in row.items():
                data.setdefault(f"{sweep}__{k}", np.full(len(sizes), np.nan))[i] = v
            print(f"  {sweep} N={M * L} (M={M}, L={L}) K={K}: load {gate['load1_first']:.2f} -> {gate['load1']:.2f} "
                  f"after {gate['load_waits']} waits{' FLAGGED' if gate['load_flagged'] else ''}; r = {r1}, r_kr = {r_kr}"
                  f"{' SATURATED b->' + str(info['b']) if info['saturated'] else ''}; "
                  + ", ".join(f"{lb} {1e3 * row[lb + '__t_median']:.1f}" for lb in TIMED) + " ms", flush=True)
            del X
    return data


def compute(n_seeds: int) -> dict:
    print("E1 + E2 (agreement):", flush=True)
    data = compute_agreement(n_seeds)
    print("E3 (cost):", flush=True)
    data.update(compute_cost())
    return data


# ---------- summary ----------

def _st(v) -> dict:
    v = np.asarray(v, float)
    return {"median": float(np.nanmedian(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}


def summarize_agreement(data: dict) -> dict:
    out = {}
    for case in CASES:
        d = {f: data[f"{case}__{f}"] for f in FIELDS}
        n = len(d["r_a1"])
        agree = {}
        for src in SOURCES:
            diff = d[f"r_{src}"] - d["r_a1"]
            agree[src] = {"equal": int(np.sum(diff == 0)), "under": int(np.sum(diff < 0)), "over": int(np.sum(diff > 0)),
                          "diffs": sorted({int(x) for x in diff if x != 0})}
        rel = 100 * (d["sigma2_kr"] / d["sigma_hat"] ** 2 - 1)
        same = d["r_kr"] == d["r_a1"]
        out[case] = {
            "n_seeds": n, "r_true": sorted({int(x) for x in d["r_true"]}), "r_a1": sorted({int(x) for x in d["r_a1"]}),
            "a1_vs_r_true": {"equal": int(np.sum(d["r_a1"] == d["r_true"])),
                             "under": int(np.sum(d["r_a1"] < d["r_true"])), "over": int(np.sum(d["r_a1"] > d["r_true"]))},
            "agreement_vs_a1": agree,
            "sigma2_over_sigma_hat2_minus_1_pct": _st(rel),
            "sigma2_minus_1_pct_vs_true_unit_noise": _st(100 * (d["sigma2_kr"] - 1)),
            "sigma_hat2_minus_1_pct_vs_true_unit_noise": _st(100 * (d["sigma_hat"] ** 2 - 1)),
            "saturations": int(d["saturated"].sum()), "iterations": _st(d["iterations"]),
            "orth_loss_max": float(np.max(d["orth_loss"])), "interlace_max": float(np.max(d["interlace"])),
            "theta_rel_err_at_r": _st(d["theta_err_r"]),
            "weakest_counted_db_over_threshold": _st(d["s_r_db"]),
            "strongest_uncounted_db_over_threshold": _st(d["s_r1_db"]),
            "detection_rate": {"svd_pipe": float(d["det_svd"].mean()), "kr": float(d["det_kr"].mean())},
            "detection_same_per_seed": int(np.sum(d["det_svd"] == d["det_kr"])),
            "residual_db": {"svd_pipe": _st(d["res_svd"]), "kr": _st(d["res_kr"]),
                            "abs_diff_max_rank_equal": float(np.max(np.abs(d["res_kr"] - d["res_svd"])[same]))
                            if same.any() else None},
            "gps_loss_db": {"svd_pipe": _st(d["gl_svd"]), "kr": _st(d["gl_kr"]),
                            "abs_diff_max_rank_equal": float(np.max(np.abs(d["gl_kr"] - d["gl_svd"])[same]))
                            if same.any() else None},
        }
    return out


def summarize_cost(data: dict) -> dict:
    out = {"sizes": {}, "ratios": {}, "crossover_N": {}}
    for sweep, sizes in SIZES.items():
        rows = []
        for i in range(len(sizes)):
            row = {k: float(data[f"{sweep}__{k}"][i]) for k in ("N", "K", "M", "L", "r", "r_kr", "r_tsqr", "r_eig",
                                                               "saturated", "b_final", "n_runs", "load1_first", "load1",
                                                               "load_waits", "load_flagged")}
            row["kr_first_run_ms"] = 1e3 * float(data[f"{sweep}__kr_first_run_s"][i])
            row["t_median_ms"] = {lb: 1e3 * float(data[f"{sweep}__{lb}__t_median"][i]) for lb in TIMED}
            t = row["t_median_ms"]
            row["ratios"] = {"rank_tsqr / estimate_rank": t["rank_tsqr"] / t["estimate_rank"],
                             "rank_eigvalsh / estimate_rank": t["rank_eigvalsh"] / t["estimate_rank"],
                             "krylov_ranked / pipe_svd": t["krylov_ranked"] / t["pipe_svd"],
                             "krylov_ranked / pipe_evd": t["krylov_ranked"] / t["pipe_evd"],
                             "krylov_ranked / pipe_er_krylov": t["krylov_ranked"] / t["pipe_er_krylov"],
                             "krylov_ranked / estimate_rank": t["krylov_ranked"] / t["estimate_rank"],
                             "pipe_svd / estimate_rank": t["pipe_svd"] / t["estimate_rank"]}
            rows.append(row)
        out["sizes"][sweep] = rows
    out["ratios"]["default_N128_K4000"] = out["sizes"]["L"][0]["ratios"]
    N = data["L__N"]
    kr = data["L__krylov_ranked__t_median"]
    for ref in ("pipe_svd", "pipe_evd"):
        out["crossover_N"][f"krylov_ranked_vs_{ref}"] = crossover(N, kr, data[f"L__{ref}__t_median"])
    m, l = out["sizes"]["M"][0]["t_median_ms"], out["sizes"]["L"][1]["t_median_ms"]
    out["N256_M16L16_over_M8L32"] = {lb: m[lb] / l[lb] for lb in TIMED}
    return out


def predictions(agr: dict, cost: dict) -> dict:
    d = cost["sizes"]["L"][0]
    t, rt = d["t_median_ms"], d["ratios"]
    worst = {c: agr[c]["agreement_vs_a1"]["kr"] for c in CASES}
    rel = [agr[c]["sigma2_over_sigma_hat2_minus_1_pct"] for c in CASES]
    det = {c: agr[c]["detection_rate"] for c in E1}
    res = [agr[c]["residual_db"]["abs_diff_max_rank_equal"] for c in E1]
    ranks_a = {c: {s: agr[c]["agreement_vs_a1"][s]["equal"] for s in ("a2", "a3", "svd_pipe", "evd_pipe")} for c in CASES}
    return {
        "A1 tsqr ~0.55x of svdvals(X)": f"{rt['rank_tsqr / estimate_rank']:.2f}x at default",
        "A2 eigvalsh ~0.2x of svdvals(X)": f"{rt['rank_eigvalsh / estimate_rank']:.2f}x at default",
        "A3 ranks (a)1-4 identical": ranks_a,
        "P1 r_hat = estimate_rank >= 19/20, misses undercount by 1": {c: worst[c] for c in CASES},
        "P2 sigma2 within 1% of sigma_hat": {"sigma2/sigma_hat^2 - 1 (%) min": min(x["min"] for x in rel),
                                             "max": max(x["max"] for x in rel)},
        "P3 detection and residual within 0.1 dB of svd pipeline": {"detection": det, "max |dRes| dB (rank equal)": max(res)},
        "P4 0 saturations": {"E1+E2": sum(agr[c]["saturations"] for c in CASES),
                             "E3 sizes saturated": [f"{s} N={int(r['N'])} K={int(r['K'])}" for s in SIZES
                                                    for r in cost["sizes"][s] if r["saturated"]]},
        "P5 krylov_ranked ~30 ms, ~0.4x of estimate_rank+krylov, ~1x svd pipeline":
            {"krylov_ranked_ms": t["krylov_ranked"], "x pipe_er_krylov": rt["krylov_ranked / pipe_er_krylov"],
             "x pipe_svd": rt["krylov_ranked / pipe_svd"], "x pipe_evd": rt["krylov_ranked / pipe_evd"]},
        "P6 crossover vs svd from N >= 256; vs evd N ~ 256-512 or none": cost["crossover_N"],
        "P7 undercounts concentrate at K = 20000": {c: worst[c]["under"] for c in CASES},
    }


# ---------- figures ----------

def _style(ax):
    ax.grid(alpha=0.25, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_cost(data: dict, cost: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, sweep, xkey, xlabel in ((axes[0], "L", "N", "N = M L   (K = 4000, M = 8, L = 16 / 32 / 64)"),
                                    (axes[1], "K", "K", "K   (N = 128)")):
        x = data[f"{sweep}__{xkey}"]
        for lb in TIMED:
            ax.plot(x, 1e3 * data[f"{sweep}__{lb}__t_median"], ls=STYLE.get(lb, "-"), marker="o", ms=5,
                    lw=2.6 if lb == "krylov_ranked" else 1.8, color=COLORS[lb], label=TIME_LABELS[lb])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(x, [f"{int(v)}" for v in x])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_ylabel("time per call, ms (median of 5, 1 thread)")
        _style(ax)
        for i in np.flatnonzero(data[f"{sweep}__saturated"] > 0):
            ax.annotate(f"saturated: r = {int(data[f'{sweep}__r'][i])} ≥ b - p = {B - P},\nrerun at b = "
                        f"{int(data[f'{sweep}__b_final'][i])}", (x[i], 1e3 * data[f"{sweep}__krylov_ranked__t_median"][i]),
                        textcoords="axes fraction", xytext=(0.58, 0.06), fontsize=8, color="#5f5e5a",
                        arrowprops={"arrowstyle": "-", "color": "#b4b2a9", "lw": 0.8})
    for lb in TIMED:                                       # N = 256 as M = 16, L = 16: hollow markers
        axes[0].plot(data["M__N"], 1e3 * data[f"M__{lb}__t_median"], ls="none", marker="s", ms=9, mfc="none",
                     mec=COLORS[lb], mew=1.2)
    axes[0].plot([], [], ls="none", marker="s", ms=9, mfc="none", mec="#5f5e5a", label="N = 256 as M = 16, L = 16")
    xc = cost["crossover_N"]

    def _xc(v):
        return "none in 128-512" if v is None else ("already at 128" if v <= 128 else f"N ≈ {v:.0f}")

    axes[0].set_title(f"Cost vs N. krylov_ranked = svd pipeline: {_xc(xc['krylov_ranked_vs_pipe_svd'])}; "
                      f"= evd pipeline: {_xc(xc['krylov_ranked_vs_pipe_evd'])}", fontsize=9.5, loc="left")
    axes[1].set_title("Cost vs K at N = 128", fontsize=9.5, loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, frameon=False, loc="lower center", ncol=4)
    fig.suptitle("p3_01: rank from one block Krylov run (b = 32, q = 2) vs spectrum-based rank. Absolute ms depend on "
                 "machine load; read ratios (same run, interleaved repeats)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.11, 1, 0.97))
    paths = savefig(fig, "p3_01_cost_vs_N")
    plt.close(fig)
    return paths


def plot_agreement(data: dict, agr: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    cols = ["a1_vs_r_true"] + list(SOURCES)
    M = np.zeros((len(CASES), len(cols)))
    txt = [[""] * len(cols) for _ in CASES]
    for i, c in enumerate(CASES):
        n = agr[c]["n_seeds"]
        for j, col in enumerate(cols):
            e = agr[c]["a1_vs_r_true"] if col == "a1_vs_r_true" else agr[c]["agreement_vs_a1"][col]
            M[i, j] = e["equal"] / n
            txt[i][j] = f"{e['equal']}/{n}" + (f"\n-{e['under']}" if e["under"] else "") + (f" +{e['over']}" if e["over"] else "")
    ax.imshow(M, cmap="Greens", vmin=0, vmax=2.2, aspect="auto")         # 1.0 = a light green: dark text stays legible
    for i in range(len(CASES)):
        for j in range(len(cols)):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=8, color="#1a1a1a")
    ax.set_xticks(range(len(cols)), ["estimate_rank\n= r_true"] + [SOURCE_LABELS[s].replace(" ", "\n", 1) for s in SOURCES],
                  fontsize=7.5)
    ax.set_yticks(range(len(CASES)), [c.replace("_", " ").replace("jnr", "default, JNR ") + (" dB" if c.startswith("jnr") else "")
                                      for c in CASES], fontsize=8)
    ax.axhline(len(E1) - 0.5, color="white", lw=3)
    ax.set_title("Seeds with rank equal to estimate_rank(X) (first column: equal to r_true)\n"
                 "-n / +n: under / overcounts", fontsize=9.5, loc="left")
    ax = axes[1]
    for i, c in enumerate(CASES):
        rel = 100 * (data[f"{c}__sigma2_kr"] / data[f"{c}__sigma_hat"] ** 2 - 1)
        tru = 100 * (data[f"{c}__sigma2_kr"] - 1)
        n = len(rel)
        jit = np.linspace(-0.15, 0.15, len(rel))
        ax.plot(rel, i + jit, "o", ms=4.5, color="#1D9E75", label="sigma2 vs sigma_hat² (Part 1)" if i == 0 else None)
        ax.plot(tru, i + jit, "o", ms=4.5, mfc="none", mec="#5f5e5a", label="sigma2 vs true noise power 1" if i == 0 else None)
    ax.axvspan(-1, 1, color="#e8e6dc", zorder=0, label="±1 % (P2)")
    ax.axvline(0, color="#b4b2a9", lw=0.8)
    ax.set_yticks(range(len(CASES)), [""] * len(CASES))
    ax.set_ylim(len(CASES) - 0.5, -0.5)
    ax.set_xlabel("relative error of the Krylov noise power sigma2, %")
    ax.set_title(f"Noise power sigma2 = (||X||_F² - Σ θ²) / ((N - k) K), {n} seeds per row", fontsize=9.5, loc="left")
    _style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.suptitle("p3_01: rank agreement and noise estimate, krylov_ranked (b = 32, q = 2, p = 10)", fontsize=11, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    paths = savefig(fig, "p3_01_rank_agreement")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p3_01_cheap_rank", lambda: compute(args.seeds), args.replot)
    agr = summarize_agreement(data)
    cost = summarize_cost(data)
    summary = {"settings": {"b": B, "q": Q, "p": P, "seeds": int(data[f"{CASES[0]}__r_a1"].size), "repeats": 5,
                            "dtype": "complex128"},
               "agreement": agr, "cost": cost, "predictions_vs_measured": predictions(agr, cost),
               "environment": environment()}
    paths = plot_cost(data, cost) + plot_agreement(data, agr)
    summary["provenance"] = stamp()                        # after the figures: their footer stamps a clean tree
    summary["provenance"]["timing_load1"] = {f"{s} N={int(r['N'])} K={int(r['K'])}": {k: r[k] for k in (
        "load1_first", "load1", "load_waits", "load_flagged")} for s in SIZES for r in cost["sizes"][s]}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p3_01_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
