"""p3_08: cliff provenance for column sampling (A) and the cost of krylov_ranked sigma2_mode="residual" (B).

Run from the repo root: python -m analysis.p3_08_wrapup [--replot]
A (commits p3_07's ad hoc side check): wideband, 20 seeds, uniform column sampling X[:, S] with rng [seed, K_s] (as
  p3_07 P6), K_s in {1250, 1500, 1750, 2000}. Per seed: r = svd pipeline rank on the full X; s_r = r-th singular value of
  X[:, S]; its height above the MP edge in dB, 20 log10(s_r / (sigma sqrt(K_s) (1 + sqrt(N / K_s)))), with sigma =
  Part 1 sigma_hat of X[:, S] at estimate_rank's fixed point ("measured") and with the realized noise sigma of
  XW[:, S] ("true sigma"). Predictions: (a) asymptotic BBP with the weakest kept predicted spike l_r and the true sigma;
  (b) = (a) - the measured sigma_hat bias 20 log10(sigma_hat / sigma). Crossings of the rule margin (3.42 dB) are
  interpolated linearly in log K_s; (a) is solved exactly (p3_07 ks_star).
B: krylov_ranked (rank + U only), sigma2_mode "fro" vs "residual", on X (dense) and on HankelOp(S, L) (built inside the
  call, as p3_05 P4), b = kr_b(N), q = 2, p = 10, at (M, L, K) = (8, 16, 4000) and (8, 128, 4000), default scenario,
  seeds 0-2. evd and svd pipelines (find_U_ranked) in the same group as baselines. Per seed: p3_00 load gate, warm-up
  + 5 interleaved repeats (p3_01 time_interleaved), median; then the median over seeds. Single thread.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from analysis.common import RESULTS, cache, mp_edge, parse_args, run, savefig, sigma_hat, svals  # noqa: E402
from analysis.methods import find_U_ranked  # noqa: E402
from analysis.p3_01_cheap_rank import time_interleaved, wait_for_quiet  # noqa: E402
from analysis.p3_04_aca_cur import scenario_config  # noqa: E402
from analysis.p3_05_scaling import kr_b, make  # noqa: E402
from analysis.p3_07_paired_check import ks_star  # noqa: E402
from analysis.part1_rank_rule import estimate_rank  # noqa: E402
from analysis.part2_cost import environment  # noqa: E402
from analysis.part3_aca import sample_columns  # noqa: E402
from analysis.part3_fast import HankelOp  # noqa: E402
from analysis.part3_rank import krylov_ranked, rule_margin  # noqa: E402
from sim.provenance import stamp  # noqa: E402

A_KS = (1250, 1500, 1750, 2000)
A_SEEDS = 20
B_SIZES = {"default": (8, 16, 4000), "L128": (8, 128, 4000)}
B_SEEDS = (0, 1, 2)
B_FNS = ("evd", "svd", "kr_fro_dense", "kr_res_dense", "kr_fro_hankel", "kr_res_hankel")


# ---------- A: cliff ----------

def bbp_db(l, beta) -> float:
    """Asymptotic height of a spike l above the MP edge (eigenvalue dB): (1 + l)(1 + beta / l) / (1 + sqrt beta)^2."""
    return float(10 * np.log10((1 + l) * (1 + beta / l) / mp_edge(beta) ** 2))


def compute_A(data) -> None:
    cfg = scenario_config("wideband")
    N = cfg.M * cfg.L
    rows = {k: np.full((A_SEEDS, len(A_KS)), np.nan) for k in ("h_hat", "h_true", "sh", "st", "r_s")}
    r0s = []
    for seed in range(A_SEEDS):
        out = run(cfg, seed)
        X, XW = out["X"], out["XW"]
        r0 = int(find_U_ranked(X, "svd", cfg_like=cfg)[0])
        r0s.append(r0)
        for j, K_s in enumerate(A_KS):
            Xs, S = sample_columns(X, K_s, "uniform", np.random.default_rng([seed, K_s]))
            s = svals(Xs)
            r_s = estimate_rank(Xs, cfg, s=s)
            sh = sigma_hat(s, N, K_s, min(r_s, N // 2))
            st = float(np.sqrt(np.vdot(XW[:, S], XW[:, S]).real / (N * K_s)))
            edge = np.sqrt(K_s) * mp_edge(N / K_s)
            rows["h_hat"][seed, j] = 20 * np.log10(s[r0 - 1] / (sh * edge))
            rows["h_true"][seed, j] = 20 * np.log10(s[r0 - 1] / (st * edge))
            rows["sh"][seed, j], rows["st"][seed, j], rows["r_s"][seed, j] = sh, st, r_s
        del out, X, XW
    for k, a in rows.items():
        data[f"A__{k}"] = a
    data["A__r0"] = np.array(r0s, float)
    print("  A: median dB above edge (sigma_hat) " + ", ".join(
        f"{k} {np.median(rows['h_hat'][:, j]):.2f}" for j, k in enumerate(A_KS)), flush=True)


def crossing(ks, y, thr):
    """K_s where y (on the grid ks) crosses thr upward, linear in log K_s; None if no crossing inside the grid."""
    lk = np.log(np.asarray(ks, float))
    d = np.asarray(y) - thr
    if d[0] >= 0:
        return {"Ks": None, "note": f"above threshold already at K_s = {ks[0]}"}
    if d[-1] < 0:
        return {"Ks": None, "note": f"below threshold up to K_s = {ks[-1]}"}
    i = int(np.argmax(d >= 0))
    t = -d[i - 1] / (d[i] - d[i - 1])
    return {"Ks": float(np.exp(lk[i - 1] + t * (lk[i] - lk[i - 1]))), "note": "interpolated (log K_s)"}


def summarize_A(data) -> dict:
    cfg = scenario_config("wideband")
    N = cfg.M * cfg.L
    m_db, _ = rule_margin(N, cfg)
    star = ks_star()["wideband"]
    lr = star["l_r"]
    r0 = data["A__r0"][:, None]
    bias = 20 * np.log10(data["A__sh"] / data["A__st"])
    by = {}
    for j, K_s in enumerate(A_KS):
        a = bbp_db(lr, N / K_s)
        b_ = a - float(np.median(bias[:, j]))
        by[K_s] = {"pred_a_db": a, "sigma_hat_bias_amp_db": float(np.median(bias[:, j])),
                   "sigma_hat_bias_amp_pct": float(100 * (np.median(data["A__sh"][:, j] / data["A__st"][:, j]) - 1)),
                   "pred_b_db": b_,
                   "meas_hat_db": float(np.median(data["A__h_hat"][:, j])),
                   "meas_hat_q25_q75_db": [float(np.percentile(data["A__h_hat"][:, j], q)) for q in (25, 75)],
                   "meas_true_db": float(np.median(data["A__h_true"][:, j])),
                   "finite_N_shortfall_db": float(a - np.median(data["A__h_true"][:, j])),
                   "total_shortfall_db": float(a - np.median(data["A__h_hat"][:, j])),
                   "frac_rank_below_svd": float(np.mean(data["A__r_s"][:, j] < r0[:, 0])),
                   "frac_below_margin": float(np.mean(data["A__h_hat"][:, j] < m_db))}
    col = lambda k: [by[K_s][k] for K_s in A_KS]        # noqa: E731
    frac = np.array(col("frac_rank_below_svd"))
    return {"m_db": m_db, "l_r": lr, "n_seeds": A_SEEDS, "svd_rank_median": float(np.median(data["A__r0"])),
            "by_Ks": {str(k): v for k, v in by.items()},
            "Ks_star_a": star["Ks_star"],
            "Ks_star_b": crossing(A_KS, col("pred_b_db"), m_db),
            "Ks_cross_measured_median": crossing(A_KS, col("meas_hat_db"), m_db),
            "Ks_cross_true_sigma_median": crossing(A_KS, col("meas_true_db"), m_db),
            "Ks_rank_drop_half": crossing(A_KS, -frac, -0.5),
            "p3_07_cliff_between": [1500, 2000]}


def plot_A(sA) -> list[Path]:
    ks = np.array(A_KS)
    by = sA["by_Ks"]
    col = lambda k: [by[str(K)][k] for K in A_KS]        # noqa: E731
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    kk = np.linspace(1150, 2050, 200)
    N = 128
    ax.plot(kk, [bbp_db(sA["l_r"], N / k) for k in kk], color="#888780", lw=2, label="(a) asymptotic BBP, true σ")
    ax.plot(ks, col("pred_b_db"), color="#378ADD", lw=2, marker="s", ms=8, label="(b) BBP minus measured σ̂ bias")
    ax.plot(ks, col("meas_true_db"), color="#1D9E75", lw=2, marker="o", ms=8, label="measured, true σ")
    lo, hi = zip(*col("meas_hat_q25_q75_db"))
    ax.fill_between(ks, lo, hi, color="#D4537E", alpha=0.18, lw=0)
    ax.plot(ks, col("meas_hat_db"), color="#D4537E", lw=2, marker="D", ms=8, label="measured, σ̂ (median, IQR)")
    ax.axhline(sA["m_db"], color="black", lw=1, ls="--")
    ax.text(1160, sA["m_db"] + 0.02, f"rule margin {sA['m_db']:.2f} dB", fontsize=9, va="bottom")
    ax.set_xlabel("sampled columns K_s (of K = 4000)")
    ax.set_ylabel("weakest kept singular value above MP edge (dB)")
    ax.set_title(f"Column-sampling cliff, wideband, {sA['n_seeds']} seeds", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    fig.tight_layout()
    paths = savefig(fig, "p3_08_cliff")
    plt.close(fig)
    return paths


# ---------- B: cost of the residual mode ----------

def b_fns(cfg, X, S) -> dict:
    b = kr_b(X.shape[0])
    return {"evd": lambda: find_U_ranked(X, "evd", cfg_like=cfg),
            "svd": lambda: find_U_ranked(X, "svd", cfg_like=cfg),
            "kr_fro_dense": lambda: krylov_ranked(X, b=b, cfg_like=cfg, sigma2_mode="fro"),
            "kr_res_dense": lambda: krylov_ranked(X, b=b, cfg_like=cfg, sigma2_mode="residual"),
            "kr_fro_hankel": lambda: krylov_ranked(HankelOp(S, cfg.L), b=b, cfg_like=cfg, sigma2_mode="fro"),
            "kr_res_hankel": lambda: krylov_ranked(HankelOp(S, cfg.L), b=b, cfg_like=cfg, sigma2_mode="residual")}


def compute_B(data) -> None:
    for name, (M, L, K) in B_SIZES.items():
        t = {f: [] for f in B_FNS}
        info = {k: [] for k in ("load1_first", "load1", "load_waits", "load_flagged")}
        for seed in B_SEEDS:
            cfg, X, S, _ = make(M, L, K, seed)
            fns = b_fns(cfg, X, S)
            ranks = {f: (fns[f]()[0]) for f in B_FNS[2:]}
            runs = {f: fns[f]()[2]["n_runs"] for f in B_FNS[2:]}
            data[f"B_{name}__seed{seed}__ranks"] = np.array([ranks[f] for f in B_FNS[2:]], float)
            data[f"B_{name}__seed{seed}__n_runs"] = np.array([runs[f] for f in B_FNS[2:]], float)
            gate = wait_for_quiet()
            for k in info:
                info[k].append(gate[k])
            for f, v in time_interleaved(fns).items():
                t[f].append(v["median"])
            del X, S, fns
        for f in B_FNS:
            data[f"B_{name}__{f}"] = np.array(t[f])
        for k, v in info.items():
            data[f"B_{name}__{k}"] = np.array(v, float)
        print(f"  B {name}: " + ", ".join(f"{f} {1e3 * np.median(t[f]):.1f}" for f in B_FNS)
              + f" ms (load max {max(info['load1']):.2f}, waits {sum(info['load_waits'])})", flush=True)


def summarize_B(data) -> dict:
    out = {}
    for name, (M, L, K) in B_SIZES.items():
        t = {f: data[f"B_{name}__{f}"] for f in B_FNS}
        ratio = lambda a, b: {"median": float(np.median(t[a] / t[b])), "per_seed": (t[a] / t[b]).tolist()}  # noqa: E731
        out[name] = {"M": M, "L": L, "K": K, "N": M * L, "b": kr_b(M * L),
                     "times_ms": {f: float(1e3 * np.median(t[f])) for f in B_FNS},
                     "residual_over_fro_dense": ratio("kr_res_dense", "kr_fro_dense"),
                     "residual_over_fro_hankel": ratio("kr_res_hankel", "kr_fro_hankel"),
                     "over_evd": {f: float(np.median(t[f] / t["evd"])) for f in B_FNS},
                     "ranks_by_seed": {f"seed{s}": dict(zip(B_FNS[2:], data[f"B_{name}__seed{s}__ranks"].tolist()))
                                       for s in B_SEEDS},
                     "n_runs_by_seed": {f"seed{s}": dict(zip(B_FNS[2:], data[f"B_{name}__seed{s}__n_runs"].tolist()))
                                        for s in B_SEEDS},
                     "load": {k: data[f"B_{name}__{k}"].tolist()
                              for k in ("load1_first", "load1", "load_waits", "load_flagged")}}
    return out


def compute() -> dict:
    data = {}
    print("A (cliff):", flush=True)
    compute_A(data)
    print("B (residual-mode cost):", flush=True)
    compute_B(data)
    return data


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p3_08_wrapup", compute, args.replot)
    summary = {"A": summarize_A(data), "B": summarize_B(data)}
    paths = plot_A(summary["A"])
    summary["environment"] = environment()
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p3_08_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
