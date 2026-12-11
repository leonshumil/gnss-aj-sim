"""p3_07: paired check of the Part 3 claims with a pre-registered rule, sigma2 cancellation, sigma_hat discrepancy.

Run from the repo root: python -m analysis.p3_07_paired_check [--replot]   (seed counts are fixed by the spec)
Rule (analysis.part3_paired.keeps_detection, report section A): per seed, paired with svd (P0) on the same X,
dRes = residual_jnr_db(variant) - residual_jnr_db(svd); keeps detection if mean dRes <= 0.5 dB and p95 <= 1.5 dB,
residual <= -16 dB on >= 95 % of seeds, and exact McNemar p > 0.05.
B1: P1 evd, P3 krylov_ranked dense, P4 krylov_ranked HankelOp, P6 column sampling (uniform, rng [seed, K_s]) + evd at
    K_s in {250, 500, 1000, 1250, 1500, 2000}; default size, scenarios default / wideband / narrowband; 100 seeds.
B2: P1, P4 at L = 128 (M = 8, K = 4000), wideband; 100 seeds.
B3: P1, P6 at the K_s selected from B1 (all 3 conditions in all scenarios; else conditions 2 + 3; else 2000),
    K = 1e5 (N = 128), wideband; 100 seeds if the first seed costs <= 9 s, else 50.
C:  krylov_ranked sigma2_mode "fro" vs "residual", config_at(JNR), JNR 60-140 dB, 20 seeds: rank vs the svd pipeline,
    sigma2 vs the svd-tail value at the same k (exact-arithmetic reference) and vs the true noise.
D:  Part 1 sigma_hat (at estimate_rank's fixed point) and krylov sigma2 vs the true noise: noise only K = 4000,
    default / wideband at K = 4000 and K = 20000; 100 seeds.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from analysis.common import RESULTS, cache, parse_args, predicted_spikes, run, savefig, sigma_hat, svals  # noqa: E402
from analysis.methods import find_U_ranked, project  # noqa: E402
from analysis.p3_04_aca_cur import scenario_config  # noqa: E402
from analysis.part1_rank_rule import estimate_rank  # noqa: E402
from analysis.part2_cost import environment  # noqa: E402
from analysis.part2_stability import config_at  # noqa: E402
from analysis.part3_aca import sample_columns  # noqa: E402
from analysis.part3_fast import HankelOp  # noqa: E402
from analysis.part3_paired import keeps_detection, wilson_ci  # noqa: E402
from analysis.part3_rank import krylov_ranked, rule_margin  # noqa: E402
from sim import default_config, metrics  # noqa: E402
from sim.provenance import stamp  # noqa: E402

SCEN = ("default", "wideband", "narrowband")
KS = (250, 500, 1000, 1250, 1500, 2000)
B1_VARIANTS = ("P1", "P3", "P4") + tuple(f"P6_{k}" for k in KS)
N_B = 100
C_JNRS = (60, 80, 100, 120, 140)
C_SEEDS = 20
D_CASES = {"noise_only_K4000": ("noise_only", 4000), "default_K4000": ("default", 4000),
           "wideband_K4000": ("wideband", 4000), "default_K20000": ("default", 20000),
           "wideband_K20000": ("wideband", 20000)}
B3_SEC_PER_SEED_MAX = 9.0
COLORS = {"P1": "#888780", "P3": "#D4537E", "P4": "#1D9E75", "P6": "#378ADD"}


def _detect(U, X, cfg, cd) -> bool:
    g = cfg.gps[0]
    return bool(metrics.detect(project(U, X)[0], g.prn, cfg.fs, g.doppler_hz, cd[g.prn])["detected"])


def variant_U(name, cfg, X, S, seed):
    if name == "P1":
        return find_U_ranked(X, "evd", cfg_like=cfg)[1]
    if name == "P3":
        return krylov_ranked(X, cfg_like=cfg)[1]
    if name == "P4":
        return krylov_ranked(HankelOp(S, cfg.L), cfg_like=cfg)[1]
    if name.startswith("P6_"):
        K_s = int(name.split("_")[1])
        Xs = sample_columns(X, K_s, "uniform", np.random.default_rng([seed, K_s]))[0]
        return find_U_ranked(Xs, "evd", cfg_like=cfg)[1]
    raise ValueError(name)


def paired_set(tag, cfg, variants, n_seeds, data) -> None:
    """Per seed: svd and every variant on the same X; residual, detection, rank."""
    rows = {v: {"res": [], "det": [], "rank": []} for v in ("P0",) + tuple(variants)}
    t0 = perf_counter()
    for seed in range(n_seeds):
        out = run(cfg, seed)
        X, XJ, S, cd = out["X"], out["XJ"], out["S"], out["meta"]["code_delay"]
        for v in rows:
            U = find_U_ranked(X, "svd", cfg_like=cfg)[1] if v == "P0" else variant_U(v, cfg, X, S, seed)
            rows[v]["res"].append(metrics.residual_jnr_db(XJ, U))
            rows[v]["det"].append(_detect(U, X, cfg, cd))
            rows[v]["rank"].append(U.shape[1])
        del out, X, XJ, S
    for v, d in rows.items():
        for k, a in d.items():
            data[f"{tag}__{v}__{k}"] = np.array(a, float)
    print(f"  {tag}: {n_seeds} seeds, {perf_counter() - t0:.0f} s; " + ", ".join(
        f"{v} r {np.median(d['rank']):.0f} res {np.median(d['res']):.1f} det {np.mean(d['det']):.2f}"
        for v, d in rows.items()), flush=True)


def rule_of(data, tag, v) -> dict:
    r0, rv = data[f"{tag}__P0__res"], data[f"{tag}__{v}__res"]
    return keeps_detection(rv - r0, rv, data[f"{tag}__{v}__det"] > 0, data[f"{tag}__P0__det"] > 0)


def select_ks(data) -> tuple[int, str]:
    """Pre-registered: all 3 conditions in all scenarios; else conditions 2 + 3; else 2000."""
    full = [k for k in KS if all(rule_of(data, f"B1_{n}", f"P6_{k}")["keeps"] for n in SCEN)]
    if full:
        return min(full), "all three conditions in all scenarios (detection kept)"
    c23 = [k for k in KS if all((lambda o: o["cond2_res"] and o["cond3_mcnemar"])(rule_of(data, f"B1_{n}", f"P6_{k}"))
                                for n in SCEN)]
    if c23:
        return min(c23), "fallback: conditions 2 and 3 only (BBP-priced, NOT detection kept)"
    return 2000, "fallback: no K_s passes conditions 2 and 3; K_s = 2000"


def b3_config():
    return replace(scenario_config("wideband"), K=100_000)


def compute_B(data) -> None:
    for n in SCEN:
        paired_set(f"B1_{n}", scenario_config(n), B1_VARIANTS, N_B, data)
    paired_set("B2", replace(scenario_config("wideband"), L=128), ("P1", "P4"), N_B, data)
    ks, why = select_ks(data)
    cfg = b3_config()
    t = perf_counter()                                    # time one seed (svd + P1 + P6 + sim) to fix the seed count
    out = run(cfg, 0)
    X = out["X"]
    find_U_ranked(X, "svd", cfg_like=cfg)
    find_U_ranked(X, "evd", cfg_like=cfg)
    variant_U(f"P6_{ks}", cfg, X, out["S"], 0)
    sec = perf_counter() - t
    del out, X
    n3 = N_B if sec <= B3_SEC_PER_SEED_MAX else 50
    print(f"  B3: K_s = {ks} ({why}); one seed {sec:.1f} s -> {n3} seeds", flush=True)
    data["B3_ks"], data["B3_ks_why"], data["B3_sec_per_seed"] = np.array(ks), np.array(why), np.array(sec)
    paired_set("B3", cfg, ("P1", f"P6_{ks}"), n3, data)


def compute_C(data) -> None:
    for jnr in C_JNRS:
        cfg = config_at(jnr)
        rows = {k: [] for k in ("r_svd", "r_fro", "r_res", "s2_fro", "s2_res", "s2_ref_fro", "s2_ref_res", "s2_true")}
        for seed in range(C_SEEDS):
            out = run(cfg, seed)
            X, XW = out["X"], out["XW"]
            N, K = X.shape
            s = svals(X)
            rows["r_svd"].append(find_U_ranked(X, "svd", cfg_like=cfg)[0])
            for mode, key in (("fro", "fro"), ("residual", "res")):
                try:
                    k, _, info = krylov_ranked(X, cfg_like=cfg, sigma2_mode=mode)
                    s2 = info["sigma2"]
                except FloatingPointError:
                    k, s2 = -1, np.nan
                rows[f"r_{key}"].append(k)
                rows[f"s2_{key}"].append(s2)
                kk = k if k >= 0 else 0
                rows[f"s2_ref_{key}"].append(np.sum(s[kk:] ** 2) / ((N - kk) * K))   # svd tail at the same k
            rows["s2_true"].append(np.vdot(XW, XW).real / XW.size)
            del out, X, XW
        for k, a in rows.items():
            data[f"C_{jnr}__{k}"] = np.array(a, float)
        print(f"  C {jnr} dB: rank = svd fro {np.mean(np.array(rows['r_fro']) == rows['r_svd']):.2f} "
              f"res {np.mean(np.array(rows['r_res']) == rows['r_svd']):.2f}; "
              f"|s2/ref-1| fro {np.nanmedian(np.abs(np.array(rows['s2_fro']) / rows['s2_ref_fro'] - 1)):.1e} "
              f"res {np.nanmedian(np.abs(np.array(rows['s2_res']) / rows['s2_ref_res'] - 1)):.1e}", flush=True)


def d_config(scen, K):
    if scen == "noise_only":
        return replace(default_config(), jammers=[], K=K)
    return replace(scenario_config(scen), K=K)


def compute_D(data) -> None:
    for case, (scen, K) in D_CASES.items():
        cfg = d_config(scen, K)
        rows = {k: [] for k in ("r_er", "sigma_hat", "s2_kr", "r_kr", "s2_true_real")}
        for seed in range(N_B):
            out = run(cfg, seed)
            X, XW = out["X"], out["XW"]
            N = X.shape[0]
            s = svals(X)
            r = estimate_rank(X, cfg, s=s)
            rows["r_er"].append(r)
            rows["sigma_hat"].append(sigma_hat(s, N, K, min(r, N // 2)))
            k, _, info = krylov_ranked(X, cfg_like=cfg)
            rows["r_kr"].append(k)
            rows["s2_kr"].append(info["sigma2"])
            rows["s2_true_real"].append(np.vdot(XW, XW).real / XW.size)
            del out, X, XW
        for k, a in rows.items():
            data[f"D_{case}__{k}"] = np.array(a, float)
        sh, s2 = np.array(rows["sigma_hat"]), np.array(rows["s2_kr"])
        print(f"  D {case}: sigma_hat amp {100 * (np.median(sh) - 1):+.2f} %, power {100 * (np.median(sh ** 2) - 1):+.2f} %;"
              f" krylov power {100 * (np.median(s2) - 1):+.2f} %", flush=True)


def compute() -> dict:
    data = {}
    print("B (paired rule):", flush=True)
    compute_B(data)
    print("C (sigma2 cancellation):", flush=True)
    compute_C(data)
    print("D (sigma_hat):", flush=True)
    compute_D(data)
    return data


# ---------- summary ----------

def ks_star() -> dict:
    """Pre-run prediction: smallest K_s with (1 + l_r)(1 + beta/l_r) >= (1 + sqrt beta)^2 10^(m/10), beta = N / K_s."""
    out = {}
    for n in SCEN:
        cfg = scenario_config(n)
        N = cfg.M * cfg.L
        m_db, _ = rule_margin(N, cfg)
        ells = np.array(predicted_spikes(cfg, include_gps=False))
        thr = 10 ** (m_db / 10)

        def ok(lv, b):
            return lv > np.sqrt(b) and (1 + lv) * (1 + b / lv) >= (1 + np.sqrt(b)) ** 2 * thr
        kept = ells[[ok(lv, N / cfg.K) for lv in ells]]
        lr = float(kept.min())
        f = lambda b: (1 + lr) * (1 + b / lr) - (1 + np.sqrt(b)) ** 2 * thr        # noqa: E731
        hi = lr ** 2 * 0.999
        bstar = brentq(f, 1e-6, hi) if f(1e-6) > 0 and f(hi) < 0 else None
        out[n] = {"m_db": m_db, "spikes_kept_K4000": int(kept.size), "l_r": lr,
                  "beta_star": bstar, "Ks_star": (N / bstar) if bstar else None}
    return out


def _st(a) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {"median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a))} if a.size else None


def measured_cliff(data, n) -> dict:
    """K_s where the median P6 rank first equals the svd median rank, scanning up from 250."""
    r0 = np.median(data[f"B1_{n}__P0__rank"])
    by = {k: {"median_rank": float(np.median(data[f"B1_{n}__P6_{k}__rank"])),
              "frac_rank_below_svd": float(np.mean(data[f"B1_{n}__P6_{k}__rank"] < data[f"B1_{n}__P0__rank"]))}
          for k in KS}
    low = [k for k in KS if by[k]["median_rank"] < r0]
    first_ok = next((k for k in KS if by[k]["median_rank"] >= r0 and all(by[j]["median_rank"] >= r0 for j in KS if j > k)), None)
    return {"svd_median_rank": float(r0), "by_Ks": by,
            "cliff_between": [max(low) if low else None, first_ok]}


def summarize(data) -> dict:
    out = {"rule": {"mean_dres_max_db": 0.5, "p95_dres_max_db": 1.5, "res_max_db": -16, "res_fraction_min": 0.95,
                    "mcnemar_alpha": 0.05},
           "B1": {}, "B2": {}, "B3": {}, "Ks_star_predicted": ks_star(), "cliff_measured": {}, "C": {}, "D": {}}
    for n in SCEN:
        tag = f"B1_{n}"
        out["B1"][n] = {"svd": {"det": float(np.mean(data[f"{tag}__P0__det"])),
                                "det_ci": wilson_ci(int(np.sum(data[f"{tag}__P0__det"])), N_B),
                                "res_db": _st(data[f"{tag}__P0__res"]), "rank": _st(data[f"{tag}__P0__rank"])},
                        **{v: {**rule_of(data, tag, v), "rank": _st(data[f"{tag}__{v}__rank"]),
                               "frac_rank_eq_svd": float(np.mean(data[f"{tag}__{v}__rank"] == data[f"{tag}__P0__rank"]))}
                           for v in B1_VARIANTS}}
        out["cliff_measured"][n] = measured_cliff(data, n)
    for tag, vs in (("B2", ("P1", "P4")), ("B3", ("P1", f"P6_{int(data['B3_ks'])}"))):
        n0 = data[f"{tag}__P0__det"].size
        out[tag] = {"seeds": int(n0), "svd": {"det": float(np.mean(data[f"{tag}__P0__det"])),
                                              "det_ci": wilson_ci(int(np.sum(data[f"{tag}__P0__det"])), n0),
                                              "res_db": _st(data[f"{tag}__P0__res"]), "rank": _st(data[f"{tag}__P0__rank"])},
                    **{v: {**rule_of(data, tag, v), "rank": _st(data[f"{tag}__{v}__rank"]),
                           "frac_rank_eq_svd": float(np.mean(data[f"{tag}__{v}__rank"] == data[f"{tag}__P0__rank"]))}
                       for v in vs}}
    out["B3"].update({"Ks": int(data["B3_ks"]), "Ks_selection": str(data["B3_ks_why"]),
                      "sec_per_seed": float(data["B3_sec_per_seed"])})
    for jnr in C_JNRS:
        d = {k.split("__")[1]: data[k] for k in data if k.startswith(f"C_{jnr}__")}
        out["C"][jnr] = {mode: {"rank_eq_svd": int(np.sum(d[f"r_{key}"] == d["r_svd"])), "raised": int(np.sum(d[f"r_{key}"] < 0)),
                                "rel_err_vs_svd_tail": _st(np.abs(d[f"s2_{key}"] / d[f"s2_ref_{key}"] - 1)),
                                "sigma2_minus_true_pct": _st(100 * (d[f"s2_{key}"] - 1)),
                                "sigma2_minus_realized_pct": _st(100 * (d[f"s2_{key}"] / d["s2_true"] - 1))}
                         for mode, key in (("fro", "fro"), ("residual", "res"))}
        out["C"][jnr]["svd_tail_ref_minus_true_pct"] = _st(100 * (d["s2_ref_res"] - 1))
        out["C"][jnr]["svd_rank"] = _st(d["r_svd"])
    for case in D_CASES:
        d = {k.split("__")[1]: data[k] for k in data if k.startswith(f"D_{case}__")}
        sh, s2, tr = d["sigma_hat"], d["s2_kr"], d["s2_true_real"]
        out["D"][case] = {"seeds": int(sh.size), "rank_estimate_rank": _st(d["r_er"]), "rank_krylov": _st(d["r_kr"]),
                          "sigma_hat_amp_pct_vs_nominal": _st(100 * (sh - 1)),
                          "sigma_hat_power_pct_vs_nominal": _st(100 * (sh ** 2 - 1)),
                          "sigma_hat_power_pct_vs_realized": _st(100 * (sh ** 2 / tr - 1)),
                          "krylov_power_pct_vs_nominal": _st(100 * (s2 - 1)),
                          "krylov_amp_pct_vs_nominal": _st(100 * (np.sqrt(s2) - 1)),
                          "krylov_power_pct_vs_realized": _st(100 * (s2 / tr - 1)),
                          "realized_noise_power_pct_vs_nominal": _st(100 * (tr - 1))}
    return out


# ---------- figures ----------

def plot_dres(data, s) -> list[Path]:
    panels = [(f"B1_{n}", f"B1: {n}\nN = 128, K = 4000", B1_VARIANTS) for n in SCEN]
    panels += [("B2", "B2: wideband\nL = 128, N = 1024", ("P1", "P4")),
               ("B3", f"B3: wideband\nK = 1e5 ({data['B3__P0__det'].size} seeds)", ("P1", f"P6_{int(data['B3_ks'])}"))]
    fig, axes = plt.subplots(1, 5, figsize=(19, 5.6), sharey=True,
                             gridspec_kw={"width_ratios": [len(p[2]) + 1 for p in panels]})
    rng = np.random.default_rng(0)
    for ax, (tag, title, vs) in zip(axes, panels):
        r0 = data[f"{tag}__P0__res"]
        for i, v in enumerate(vs):
            d = data[f"{tag}__{v}__res"] - r0
            col = COLORS[v.split("_")[0]]
            ax.plot(i + rng.uniform(-0.18, 0.18, d.size), d, "o", ms=3, color=col, alpha=0.45, mec="none")
            ax.plot([i - 0.3, i + 0.3], [d.mean()] * 2, color="#222222", lw=2)
            o = s["B1"][tag[3:]][v] if tag.startswith("B1_") else s[tag][v]
            fails = [c for c, key in (("1", "cond1_dres"), ("2", "cond2_res"), ("3", "cond3_mcnemar")) if not o[key]]
            ax.text(i, -1.55, "keeps" if o["keeps"] else "fails " + ",".join(fails), ha="center", fontsize=7.5,
                    color="#1D9E75" if o["keeps"] else "#A32D2D", rotation=0)
        for y, ls, lab in ((0.5, "--", "mean limit 0.5 dB"), (1.5, ":", "p95 limit 1.5 dB")):
            ax.axhline(y, color="#5f5e5a", ls=ls, lw=1)
        ax.axhline(0, color="#b4b2a9", lw=0.8)
        ax.set_xticks(range(len(vs)), [v.replace("P6_", "P6\n") for v in vs], fontsize=8)
        ax.set_xlim(-0.6, len(vs) - 0.4)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("dRes = residual(variant) - residual(svd), dB, per seed (bar: mean)")
    axes[0].set_ylim(-2, max(2.5, 1.1 * max(np.max(data[f"{t}__{v}__res"] - data[f"{t}__P0__res"])
                                          for t, _, vs in panels for v in vs)))
    axes[0].text(0.02, 0.97, "dashed: mean dRes limit 0.5 dB\ndotted: p95 limit 1.5 dB\nP6 ticks: K_s sampled columns",
                 transform=axes[0].transAxes, fontsize=7.5, color="#5f5e5a", va="top")
    fig.suptitle("p3_07: paired dRes vs svd on the same X (100 seeds per panel unless stated); verdict of the "
                 "pre-registered rule under each variant (failed conditions: 1 dRes, 2 residual <= -16 dB, 3 McNemar)",
                 fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    paths = savefig(fig, "p3_07_dres_paired")
    plt.close(fig)
    return paths


def plot_sigma2(data, s) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.array(C_JNRS)
    for mode, key, col, mk in (("fro", "fro", "#D85A30", "o"), ("residual", "res", "#1D9E75", "s")):
        e = [np.abs(data[f"C_{j}__s2_{key}"] / data[f"C_{j}__s2_ref_{key}"] - 1) for j in C_JNRS]
        med = np.array([np.nanmedian(v) for v in e])
        lo, hi = np.array([np.nanmin(v) for v in e]), np.array([np.nanmax(v) for v in e])
        axes[0].plot(x, np.maximum(med, 1e-17), marker=mk, color=col, lw=2,
                     label=f'sigma2_mode="{mode}" (median, band = min-max of 20 seeds)')
        axes[0].fill_between(x, np.maximum(lo, 1e-17), np.maximum(hi, 1e-17), color=col, alpha=0.15)
        pct = np.array([np.nanmedian(100 * (data[f"C_{j}__s2_{key}"] - 1)) for j in C_JNRS])
        axes[1].plot(x, pct, marker=mk, color=col, lw=2, label=f'krylov_ranked, "{mode}"')
        for j, xv in zip(C_JNRS, x):
            ok = s["C"][j][mode]["rank_eq_svd"]
            nseed = int(data[f"C_{j}__r_svd"].size)
            axes[0].annotate(f"{ok}/{nseed}", (xv, np.maximum(med[list(C_JNRS).index(j)], 1e-17)), textcoords="offset points",
                             xytext=(5, 6 if key == "fro" else -12), fontsize=7.5, color=col)
    ref = np.array([np.nanmedian(100 * (data[f"C_{j}__s2_ref_res"] - 1)) for j in C_JNRS])
    axes[1].plot(x, ref, color="#222222", ls="--", lw=1.4, label="svd tail at the same k (exact-arithmetic value)")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("|sigma2 / svd-tail value - 1|")
    axes[0].set_title("A. rounding error of sigma2 (labels: seeds with rank = svd pipeline rank)", fontsize=9.5, loc="left")
    axes[1].set_ylabel("sigma2 - 1 (true noise power), %, median over seeds")
    axes[1].set_title("B. bias vs the true noise power", fontsize=9.5, loc="left")
    for ax in axes:
        ax.set_xlabel("JNR of the strongest jammer, dB (default scenario, config_at)")
        ax.set_xticks(x)
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(fontsize=7.5, frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    paths = savefig(fig, "p3_07_sigma2_vs_jnr")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p3_07_paired_check", compute, args.replot)
    summary = summarize(data)
    paths = plot_dres(data, summary) + plot_sigma2(data, summary)
    summary["environment"] = environment()
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p3_07_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
