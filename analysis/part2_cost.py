"""p2_04: time and memory of the find_U methods vs N = M L, K and r (criterion: COST).

Run from the repo root: python -m analysis.part2_cost [--replot]     (seed 0 only; timing uses repeats, not seeds)

Theory (leading terms, complex multiply-adds; b = r + p, m = b (q + 1)):
| Method             | Flops                                                        | Extra memory          |
|--------------------|--------------------------------------------------------------|-----------------------|
| svd (TSQR)         | ~N^2 K (R of X^H, no Q since p2_04b) + N^3                   | ~N K (conj. copy of X)|
| evd                | ~N^2 K (forming X X^H) + N^3 (eigh)                          | ~N^2                  |
| rrqr (scipy, full) | ~N^2 K                                                       | ~N K                  |
| rsvd q=4           | (2q+2) N K b + QRs of K x b, N x b + Ritz: K b^2 + b^3       | ~K b                  |
| krylov q=2         | (2q+2) N K b + orthogonalization + Ritz: R of B^H K m^2 + m^3| ~N m + K m            |
| project            | 2 N K r                                                      | ~N K (output)         |
| estimate_rank      | ~N^2 K (singular values only)                                | ~N K                  |
| evd: X X^H is formed by the numpy GEMM on a conjugate copy of X: extra memory ~N K, not N^2 (see methods.py). |
Pipelines (rank + U, p2_04b): find_U_ranked(svd), find_U_ranked(evd) = one factorization each;
estimate_rank + rsvd q=4 and estimate_rank + krylov q=2 half_qr = the singular values (~N^2 K) plus the method.
theory_flops() below spells out the terms actually coded in analysis/methods.py.

Sweeps (default scenario, seed 0): M = 4..32 at L = 16; L = 8..64 at M = 8 (both K = 4000, N = 64..512);
K = 1e3..1e5 at M = 8, L = 16. r = estimate_rank(X, cfg) per size. Plus one complex64 point at the default size.
Timing: single thread (env set before numpy is imported), one warm-up call, then 5 repeats: median and min.
Memory: tracemalloc peak during the call minus the baseline (X itself is not counted), and, as a cross-check,
the process RSS high-water mark (VmHWM reset through /proc/self/clear_refs) minus RSS before the call.
X is built with simulate(return_parts=False), outside every measured region.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                   # single thread, before numpy is imported

import gc  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import tracemalloc  # noqa: E402
from contextlib import redirect_stdout  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.common import RESULTS, cache, parse_args, savefig  # noqa: E402
from analysis.methods import _r_factor, _ritz, find_U, find_U_ranked, project  # noqa: E402
import scipy.linalg as sl  # noqa: E402
from analysis.part1_rank_rule import estimate_rank  # noqa: E402
from sim import default_config, simulate  # noqa: E402
from sim.provenance import stamp  # noqa: E402

P = 10
CELLS = (("svd", "svd", {}), ("evd", "evd", {}), ("rrqr", "rrqr", {}), ("rsvd_q4", "rsvd", {"p": P, "q": 4}),
         ("krylov_q2", "krylov", {"p": P, "q": 2}), ("krylov_q2_hqr", "krylov", {"p": P, "q": 2, "half_qr": True}))
METHOD_LABELS = [c[0] for c in CELLS] + ["project", "estimate_rank"]
PIPES = ("pipe_svd", "pipe_evd", "pipe_rsvd_q4", "pipe_krylov_q2_hqr")   # rank + U, total (p2_04b)
LABELS = METHOD_LABELS + list(PIPES)
SWEEPS = {"M": [(M, 16, 4000) for M in (4, 8, 16, 32)],
          "L": [(8, L, 4000) for L in (8, 16, 32, 64)],
          "K": [(8, 16, K) for K in (1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000)]}
DEFAULT = (8, 16, 4000)
REPEATS = 5
COLORS = {"svd": "#222222", "evd": "#888780", "rrqr": "#D85A30", "rsvd_q4": "#378ADD", "krylov_q2": "#1D9E75",
          "krylov_q2_hqr": "#BA7517", "project": "#7F77DD", "estimate_rank": "#D4537E",
          "pipe_svd": "#222222", "pipe_evd": "#888780", "pipe_rsvd_q4": "#378ADD", "pipe_krylov_q2_hqr": "#BA7517"}
NOMINAL = {"svd": (2, 1), "evd": (2, 1), "rrqr": (2, 1), "rsvd_q4": (1, 1), "krylov_q2": (1, 1),
           "krylov_q2_hqr": (1, 1), "project": (1, 1), "estimate_rank": (2, 1),
           **{pl: (2, 1) for pl in PIPES}}   # leading (N, K) exponents


# ---------- theory ----------

def theory_terms(label: str, N: int, K: int, r: int, p: int = P, q: int | None = None) -> dict:
    """Leading flop terms (complex multiply-adds) of each timed operation, as coded in analysis/methods.py."""
    b = r + p
    if label == "svd":
        return {"qr_XH": N * N * K, "svd_R": N ** 3}
    if label == "evd":
        return {"gram": N * N * K, "eigh": N ** 3}
    if label == "rrqr":
        return {"pivoted_qr": N * N * K}
    if label == "rsvd_q4":
        q = 4 if q is None else q
        return {"matvecs": (2 * q + 1) * N * K * b, "qr_Kb": q * K * b * b, "qr_Nb": (q + 1) * N * b * b,
                "B": N * K * b, "ritz_qr_BH": K * b * b, "ritz_svd_R": b ** 3}
    if label.startswith("krylov"):
        q = 2 if q is None else q
        m = b * (q + 1)
        t = {"matvecs": (2 * q + 1) * N * K * b, "gram_schmidt": 2 * q * (q + 1) * N * b * b, "qr_Nb": (q + 1) * N * b * b,
             "B": N * K * m, "ritz_qr_BH": K * m * m, "ritz_svd_R": m ** 3}
        if label.endswith("hqr"):
            t["qr_Kb"] = q * K * b * b
        return t
    if label == "project":
        return {"UhX_and_update": 2 * N * K * r}
    if label == "estimate_rank":
        return {"svdvals": N * N * K}
    if label in ("pipe_svd", "pipe_evd"):
        return theory_terms(label[5:], N, K, r, p, q)
    if label in ("pipe_rsvd_q4", "pipe_krylov_q2_hqr"):
        return {**{f"rank_{k}": v for k, v in theory_terms("estimate_rank", N, K, r).items()},
                **theory_terms(label[5:], N, K, r, p, q)}
    raise ValueError(label)


def theory_flops(label: str, N: int, K: int, r: int, **kw) -> int:
    return int(sum(theory_terms(label, N, K, r, **kw).values()))


# ---------- harnesses ----------

def time_call(fn, repeats: int = REPEATS) -> dict:
    """One warm-up call, then `repeats` timed calls (perf_counter)."""
    fn()
    ts = []
    for _ in range(repeats):
        t0 = perf_counter()
        fn()
        ts.append(perf_counter() - t0)
    return {"median": float(np.median(ts)), "min": float(np.min(ts)), "all": ts}


def mem_call(fn) -> int:
    """tracemalloc peak during fn() minus the traced memory just before it, in bytes (includes fn's output)."""
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    out = fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    del out
    return int(peak - base)


def _status_kb(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise KeyError(field)


def _libc():
    try:
        import ctypes
        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


_LIBC = _libc()
_M_MMAP_THRESHOLD = -3


def rss_call(fn) -> int | None:
    """Process RSS high-water mark during fn() minus RSS before it, in bytes (Linux/glibc; None elsewhere).
    Sees every allocation, also LAPACK workspace from plain malloc. glibc would serve repeat calls from heap pages
    it kept resident (RSS delta 0), so the mmap threshold is pinned at 128 kB and the heap trimmed first: every
    large block is then a fresh mapping. Changes allocator behaviour, so it runs after the timing of each size."""
    if _LIBC is None:
        return None
    try:
        gc.collect()
        _LIBC.mallopt(_M_MMAP_THRESHOLD, 128 * 1024)
        _LIBC.malloc_trim(0)
        Path("/proc/self/clear_refs").write_text("5")      # reset VmHWM to the current RSS
        base = _status_kb("VmRSS")
        out = fn()
        hwm = _status_kb("VmHWM")
        del out
        return int((hwm - base) * 1024)
    except OSError:
        return None


# ---------- measurement ----------

def make_X(M: int, L: int, K: int, dtype=np.complex128):
    cfg = replace(default_config(), M=M, L=L, K=K, seed=0)
    X = simulate(cfg, return_parts=False)["X"]
    return cfg, X.astype(dtype, copy=False)


def callables(X, cfg, r: int, U_svd) -> dict:
    fns = {label: (lambda m=method, o=opts: find_U(X, r, m, **o)) for label, method, opts in CELLS}
    fns["project"] = lambda: project(U_svd, X)
    fns["estimate_rank"] = lambda: estimate_rank(X, cfg)
    fns["pipe_svd"] = lambda: find_U_ranked(X, "svd", cfg_like=cfg)
    fns["pipe_evd"] = lambda: find_U_ranked(X, "evd", cfg_like=cfg)
    fns["pipe_rsvd_q4"] = lambda: find_U(X, estimate_rank(X, cfg), "rsvd", p=P, q=4)
    fns["pipe_krylov_q2_hqr"] = lambda: find_U(X, estimate_rank(X, cfg), "krylov", p=P, q=2, half_qr=True)
    return fns


def measure_size(M: int, L: int, K: int, dtype=np.complex128) -> dict:
    cfg, X = make_X(M, L, K, dtype)
    r = estimate_rank(X.astype(np.complex128, copy=False), cfg)
    U_svd = find_U(X, r, "svd")[0]
    out = {"r": r, "N": M * L, "K": K}
    for label, fn in callables(X, cfg, r, U_svd).items():
        try:
            t = time_call(fn)
        except ValueError as e:                            # krylov b (q+1) > N
            out[label] = {"skipped": str(e)}
            continue
        out[label] = {"t_median": t["median"], "t_min": t["min"], "mem_tm": mem_call(fn), "mem_rss": rss_call(fn)}
    del X
    gc.collect()
    return out


def krylov_breakdown(M: int = 8, L: int = 16, K: int = 4000, q: int = 2) -> dict:
    """Default size: time of the pieces of krylov q=2 (matvecs, B = Q^H X, Rayleigh-Ritz) and of the extra half_qr
    QRs. svd_B_full is the pre-p2_04b final step (full svd of B), for comparison."""
    cfg, X = make_X(M, L, K)
    r = estimate_rank(X, cfg)
    b = r + P
    m = b * (q + 1)
    rng = np.random.default_rng(0)
    Y = np.linalg.qr(rng.standard_normal((M * L, b)) + 1j * rng.standard_normal((M * L, b)))[0]
    Q = np.linalg.qr(rng.standard_normal((M * L, m)) + 1j * rng.standard_normal((M * L, m)))[0]
    Z = (Y.conj().T @ X).conj().T
    B = Q.conj().T @ X
    parts = {"one_XXH_apply": time_call(lambda: X @ (Y.conj().T @ X).conj().T)["median"],
             "X_Omega": time_call(lambda: X @ (rng.standard_normal((K, b)) + 1j * rng.standard_normal((K, b))))["median"],
             "B_QhX": time_call(lambda: Q.conj().T @ X)["median"],
             "ritz_total": time_call(lambda: _ritz(Q, X, r))["median"],
             "ritz_qr_svd": time_call(lambda: sl.svd(_r_factor(B.conj().T), check_finite=False))["median"],
             "svd_B_full": time_call(lambda: sl.svd(B, full_matrices=False, check_finite=False))["median"],
             "qr_Kb": time_call(lambda: sl.qr(Z, mode="economic", check_finite=False))["median"]}
    parts["matvecs_total"] = parts["X_Omega"] + q * parts["one_XXH_apply"]
    parts["half_qr_extra"] = q * parts["qr_Kb"]
    parts.update({"r": r, "b": b, "m": m})
    return parts


def compute() -> dict:
    data = {}
    for sweep, sizes in SWEEPS.items():
        for i, (M, L, K) in enumerate(sizes):
            res = measure_size(M, L, K)
            for key in ("r", "N", "K"):
                data.setdefault(f"{sweep}__{key}", np.zeros(len(sizes)))[i] = res[key]
            for label in LABELS:
                for f in ("t_median", "t_min", "mem_tm", "mem_rss"):
                    v = res[label].get(f, np.nan) if "skipped" not in res[label] else np.nan
                    data.setdefault(f"{sweep}__{label}__{f}", np.full(len(sizes), np.nan))[i] = np.nan if v is None else v
            print(f"  {sweep} sweep M={M} L={L} K={K}: r = {res['r']}, svd {res['svd']['t_median']:.3g} s, "
                  f"krylov {res['krylov_q2'].get('t_median', float('nan')):.3g} s"
                  + "".join(f"; {lb} skipped" for lb in LABELS if "skipped" in res[lb]), flush=True)
    for dt, dtype in (("c128", np.complex128), ("c64", np.complex64)):
        res = measure_size(*DEFAULT, dtype=dtype)
        for label in LABELS:
            for f in ("t_median", "t_min", "mem_tm", "mem_rss"):
                v = res[label].get(f, np.nan)
                data[f"default_{dt}__{label}__{f}"] = np.array(np.nan if v is None else v)
        print(f"  default {dt}: svd {res['svd']['t_median']:.3g} s", flush=True)
    for k, v in krylov_breakdown().items():
        data[f"breakdown__{k}"] = np.array(v)
    return data


# ---------- summary ----------

def _fit(x, y) -> float | None:
    ok = ~np.isnan(y) & (y > 0)
    if ok.sum() < 2:
        return None
    return round(float(np.polyfit(np.log10(x[ok]), np.log10(y[ok]), 1)[0]), 3)


def crossover(N: np.ndarray, t_fast: np.ndarray, t_ref: np.ndarray) -> float | None:
    """N where t_fast / t_ref first drops below 1 (log-log interpolation); None if it never does in range."""
    ratio = np.log10(t_fast / t_ref)
    for i in range(len(N) - 1):
        if np.isnan(ratio[i]) or np.isnan(ratio[i + 1]):
            continue
        if ratio[i] >= 0 > ratio[i + 1]:
            x0, x1 = np.log10(N[i]), np.log10(N[i + 1])
            return round(float(10 ** (x0 + (0 - ratio[i]) * (x1 - x0) / (ratio[i + 1] - ratio[i]))), 1)
    return round(float(N[0]), 1) if ratio[0] < 0 else None


def environment() -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                if ln.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: d.get(k) for k in ("internal_api", "num_threads", "version", "filepath")}
                 for d in threadpool_info()]
    except ImportError:
        pools = None
    return {"cpu": cpu, "blas": {k: blas.get(k) for k in ("name", "version", "openblas configuration")},
            "numpy": np.__version__, "threadpools": pools,
            "env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}


def summarize(data: dict) -> dict:
    out = {"repeats": REPEATS, "sweeps": {}, "slopes": {}, "default": {}}
    for sweep in SWEEPS:
        N, K, r = data[f"{sweep}__N"], data[f"{sweep}__K"], data[f"{sweep}__r"]
        x = K if sweep == "K" else N
        rows = []
        for i in range(len(N)):
            row = {"N": int(N[i]), "K": int(K[i]), "r": int(r[i]), "methods": {}}
            for label in LABELS:
                p = f"{sweep}__{label}__"
                if np.isnan(data[p + "t_median"][i]):
                    row["methods"][label] = "skipped"
                    continue
                row["methods"][label] = {"t_median_s": float(data[p + "t_median"][i]), "t_min_s": float(data[p + "t_min"][i]),
                                         "mem_tracemalloc_MB": float(data[p + "mem_tm"][i]) / 2 ** 20,
                                         "mem_rss_MB": float(data[p + "mem_rss"][i]) / 2 ** 20,
                                         "theory_Mflop": theory_flops(label, int(N[i]), int(K[i]), int(r[i])) / 1e6}
            rows.append(row)
        out["sweeps"][sweep] = rows
        out["slopes"][sweep] = {}
        for label in LABELS:
            p = f"{sweep}__{label}__"
            th = np.array([theory_flops(label, int(N[i]), int(K[i]), int(r[i])) for i in range(len(N))], float)
            out["slopes"][sweep][label] = {
                "time": _fit(x, data[p + "t_median"]), "mem_tracemalloc": _fit(x, data[p + "mem_tm"]),
                "mem_rss": _fit(x, data[p + "mem_rss"]),
                "theory_flops_at_these_sizes": _fit(x, th),
                "theory_leading": NOMINAL[label][1 if sweep == "K" else 0]}
        for ref in ("svd", "evd"):
            out["sweeps"][f"{sweep}_crossover_N_krylov_vs_{ref}"] = None if sweep == "K" else crossover(
                N, data[f"{sweep}__krylov_q2__t_median"], data[f"{sweep}__{ref}__t_median"])
        out["sweeps"][f"{sweep}_crossover_N_pipe_krylov_hqr_vs_pipe_svd"] = None if sweep == "K" else crossover(
            N, data[f"{sweep}__pipe_krylov_q2_hqr__t_median"], data[f"{sweep}__pipe_svd__t_median"])
    for dt in ("c128", "c64"):
        out["default"][dt] = {label: {"t_median_s": float(data[f"default_{dt}__{label}__t_median"]),
                                      "t_min_s": float(data[f"default_{dt}__{label}__t_min"]),
                                      "mem_tracemalloc_MB": float(data[f"default_{dt}__{label}__mem_tm"]) / 2 ** 20,
                                      "mem_rss_MB": float(data[f"default_{dt}__{label}__mem_rss"]) / 2 ** 20}
                              for label in LABELS}
    d = out["default"]
    out["ratios_default"] = {
        "evd_over_svd": d["c128"]["evd"]["t_median_s"] / d["c128"]["svd"]["t_median_s"],
        "krylov_over_svd": d["c128"]["krylov_q2"]["t_median_s"] / d["c128"]["svd"]["t_median_s"],
        "hqr_over_krylov": d["c128"]["krylov_q2_hqr"]["t_median_s"] / d["c128"]["krylov_q2"]["t_median_s"],
        "estimate_rank_over_svd": d["c128"]["estimate_rank"]["t_median_s"] / d["c128"]["svd"]["t_median_s"],
        "pipelines_ms": {pl: 1e3 * d["c128"][pl]["t_median_s"] for pl in PIPES},
        "pipe_krylov_hqr_over_pipe_svd": d["c128"]["pipe_krylov_q2_hqr"]["t_median_s"] / d["c128"]["pipe_svd"]["t_median_s"],
        "c64_over_c128_time": {lb: d["c64"][lb]["t_median_s"] / d["c128"][lb]["t_median_s"] for lb in LABELS},
        "c64_over_c128_mem_tracemalloc": {lb: (d["c64"][lb]["mem_tracemalloc_MB"] / d["c128"][lb]["mem_tracemalloc_MB"]
                                               if d["c128"][lb]["mem_tracemalloc_MB"] else None) for lb in LABELS},
    }
    out["krylov_breakdown_default_s"] = {k[len("breakdown__"):]: float(v) for k, v in data.items()
                                         if k.startswith("breakdown__")}
    return out


# ---------- figures ----------

def _style(ax, xlabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(xlabel)


def _lines(ax, data, sweep, field, x, scale=1.0, labels=METHOD_LABELS):
    for label in labels:
        y = data[f"{sweep}__{label}__{field}"] * scale
        ls = "--" if label == "estimate_rank" else "-"
        ax.plot(x, y, color=COLORS[label], ls=ls, marker="o", ms=4, lw=2, label=label.replace("_", " "))


def _guides(ax, x, y0, slopes=(1, 2)):
    for s, ls in zip(slopes, (":", "-.")):
        ax.plot(x, y0 * (x / x[0]) ** s, color="#b4b2a9", ls=ls, lw=1.2)
        ax.annotate(f"slope {s}", (x[-1], y0 * (x[-1] / x[0]) ** s), textcoords="offset points", xytext=(3, 0),
                    fontsize=8, color="#5f5e5a", va="center")


def plot_a(data, summary):
    N = data["M__N"]
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    _lines(ax, data, "M", "t_median", N)
    _guides(ax, N, np.nanmin([data[f"M__{lb}__t_median"][0] for lb in METHOD_LABELS]) * 0.5)
    xc = summary["sweeps"]["M_crossover_N_krylov_vs_svd"]
    if xc:
        ax.axvline(xc, color=COLORS["krylov_q2"], ls=":", lw=1)
        ax.text(xc * 1.03, 0.04, f"krylov = svd\nat N ≈ {xc:.0f}", fontsize=8, color="#5f5e5a",
                transform=ax.get_xaxis_transform())
    ax.set_xticks(N, [f"{int(n)}\n(M={int(n) // 16})" for n in N])
    ax.minorticks_off()
    ax.set_ylabel("time per call [s] (median of 5, single thread)")
    ax.set_title(f"Time vs N = M·L (L = 16, K = 4000, r = {int(data['M__r'][0])}); estimate_rank dashed", fontsize=10)
    _style(ax, "N")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    paths = savefig(fig, "fig_p2_04a")
    plt.close(fig)
    return paths


def plot_b(data, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    K = data["K__K"]
    _lines(axes[0], data, "K", "t_median", K)
    _guides(axes[0], K, np.nanmin([data[f"K__{lb}__t_median"][0] for lb in METHOD_LABELS]) * 0.5, slopes=(1,))
    axes[0].set_ylabel("time per call [s]")
    axes[0].set_title("Time vs K (M = 8, L = 16, N = 128)", fontsize=10)
    _style(axes[0], "K")
    N = data["L__N"]
    _lines(axes[1], data, "L", "t_median", N)
    _guides(axes[1], N, np.nanmin([data[f"L__{lb}__t_median"][0] for lb in METHOD_LABELS]) * 0.5)
    axes[1].set_xticks(N, [f"{int(n)}\n(L={int(n) // 8}, r={int(r)})" for n, r in zip(N, data["L__r"])])
    axes[1].minorticks_off()
    axes[1].set_title("Time vs N = M·L, L sweep (M = 8, K = 4000; r grows)", fontsize=10)
    _style(axes[1], "N")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    paths = savefig(fig, "fig_p2_04b")
    plt.close(fig)
    return paths


def plot_c(data, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for ax, sweep, xl in ((axes[0], "M", "N (M sweep, L = 16, K = 4000)"), (axes[1], "K", "K (N = 128)")):
        x = data[f"{sweep}__N"] if sweep == "M" else data["K__K"]
        _lines(ax, data, sweep, "mem_tm", x, 1 / 2 ** 20)
        X_mb = 16 * data[f"{sweep}__N"] * data[f"{sweep}__K"] / 2 ** 20
        ax.plot(x, X_mb, color="#b4b2a9", ls=":", lw=1.4)
        ax.annotate("size of X", (x[-1], X_mb[-1]), textcoords="offset points", xytext=(3, 0), fontsize=8,
                    color="#5f5e5a", va="center")
        _style(ax, xl)
    axes[0].set_ylabel("peak extra memory, tracemalloc [MB]")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right", ncol=2)
    fig.suptitle("Peak memory per call beyond X (tracemalloc; RSS cross-check in the summary)", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    paths = savefig(fig, "fig_p2_04c")
    plt.close(fig)
    return paths


def plot_d(data, summary):
    """Rank + U pipelines: time vs N (M sweep) and vs K."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), sharey=False)
    for ax, sweep, xl in ((axes[0], "M", "N (M sweep, L = 16, K = 4000)"), (axes[1], "K", "K (N = 128)")):
        x = data[f"{sweep}__N"] if sweep == "M" else data["K__K"]
        _lines(ax, data, sweep, "t_median", x, labels=PIPES)
        _style(ax, xl)
    axes[0].set_ylabel("rank + U, time per call [s]")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Pipelines: find_U_ranked(svd / evd) vs estimate_rank + rsvd / krylov half_qr", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    paths = savefig(fig, "fig_p2_04d")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p2_04_cost", compute, args.replot)
    summary = summarize(data)
    summary["environment"] = environment()
    paths = plot_a(data, summary) + plot_b(data, summary) + plot_c(data, summary) + plot_d(data, summary)
    summary["provenance"] = stamp()                    # after the figures: their footer stamps a clean tree
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p2_04_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
