"""p3_04: compression inside the pipeline, graded by rank agreement and DETECTION (not speed alone).

Run from the repo root: python -m analysis.p3_04_aca_cur [--seeds 20 | --quick] [--replot]
Scenarios: default, wideband (gap_scenarios()["wide"]), narrowband (["narrow"]); K = 4000; 20 seeds.
A  column sampling: K_s in {250, 500, 1000, 2000, 4000}, uniform / squared-norm (reweighted) sampling; rank + U by
   krylov_ranked on X[:, S] (and, as an extra, the evd pipeline on X[:, S]); the FULL X is projected and graded.
   Angle: max principal angle between the top-r_true left singular vectors of X[:, S] and U_true, vs the Part 1
   BBP prediction (part1_gaps.bbp_angle with K = K_s).
B  ACA on per-antenna tiles (analysis.part3_aca.TileACAOp), K_b in {1024, 4000 (= B1, whole antenna block)},
   tau in {-3, 0, +3, +10} dB of the tile noise level:
   B1 rank AND U from X_tilde (krylov_ranked on the operator; check=True for orth_loss);
   B2 rank r from the exact cheap rank (krylov_ranked on HankelOp, p3_03), U = top-r left singular vectors of
      X_tilde (computed exactly, by TSQR of X_tilde, for grading: a Krylov run on the exactly low-rank X_tilde can
      break down, p3_01; the timed B2 pipeline uses krylov_ritz on the operator).
C  ACA vs truncated SVD at the same rank on XJ (jammer-only) tiles, every tau (of the X tile noise level).
Timing (seed 0, per scenario): one interleaved group after the p3_00 load gate (p3_01 helpers): baselines (svd,
   evd, krylov_ranked dense and HankelOp), column sampling + krylov_ranked / + evd at K_s = 250 / 1000, and per
   (K_b, tau in TIMED_TAUS = {+3, +10}: where ACA compresses at all): ACA build, X_tilde matvec (b = 32), B1 total (build + krylov_ranked), B2 total
   (HankelOp rank + build + Krylov-Ritz on X_tilde); plus dense / FFT matvec for reference.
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
import scipy.linalg as sl  # noqa: E402

from analysis.common import RESULTS, cache, parse_args, run, savefig  # noqa: E402
from analysis.methods import find_U, find_U_ranked, project  # noqa: E402
from analysis.p3_01_cheap_rank import time_interleaved, wait_for_quiet  # noqa: E402
from analysis.part1_gaps import bbp_angle, gap_scenarios  # noqa: E402
from analysis.part2_cost import environment  # noqa: E402
from analysis.part3_aca import TileACAOp, aca, sample_columns, tile_slices  # noqa: E402
from analysis.part3_fast import HankelOp  # noqa: E402
from analysis.part3_rank import DenseOp, krylov_ranked, krylov_ritz  # noqa: E402
from analysis.part3_structure import mp_level  # noqa: E402
from sim import default_config, metrics  # noqa: E402
from sim.provenance import stamp  # noqa: E402

SCENARIOS = ("default", "wideband", "narrowband")
K_S = (250, 500, 1000, 2000, 4000)
RULES = ("uniform", "norm")
KBS = (1024, 4000)
TAUS = (-3.0, 0.0, 3.0, 10.0)
TIMED_TAUS = (3.0, 10.0)   # ACA term norms on noise are ~1.2-3x the MP tile level: compression starts above +3 dB
B, Q = 32, 2
A_FIELDS = ("r_kr", "r_evd", "angle", "det_kr", "det_evd", "res_kr", "res_evd", "gl_kr")
B_FIELDS = ("ratio", "rank_med", "b1_r", "b1_err", "b1_sat", "b1_orth", "b1_det", "b1_res", "b2_det", "b2_res", "b2_gl",
            "c_ratio", "c_rank")
COLORS = {"default": "#222222", "wideband": "#1D9E75", "narrowband": "#D85A30"}


def scenario_config(name: str):
    sc = gap_scenarios()
    return {"default": default_config(), "wideband": sc["wide"], "narrowband": sc["narrow"]}[name]


def _grade(U, X, XJ, XG, g, fs, cd) -> tuple[float, float, float]:
    if U is None or U.shape[1] == 0:
        U = np.zeros((X.shape[0], 0), X.dtype)
    d = metrics.detect(project(U, X)[0], g.prn, fs, g.doppler_hz, cd)["detected"]
    return float(d), metrics.residual_jnr_db(XJ, U), metrics.gps_loss_db(XG, U)


def aca_vs_svd(XJ: np.ndarray, M: int, L: int, Kb: int, tau: float) -> tuple[float, float]:
    """Median over tiles of err_ACA / err_SVD at the ACA rank (tiles with err_SVD > 0), and median ACA rank."""
    ratios, ranks = [], []
    for m in range(M):
        for c in tile_slices(XJ.shape[1], Kb):
            A = XJ[m * L:(m + 1) * L, c]
            Uf, Vf = aca(A, mp_level(L, A.shape[1]) * 10 ** (tau / 20))
            k = Uf.shape[1]
            s = sl.svdvals(A)
            e_svd = np.sqrt(np.sum(s[k:] ** 2))
            if e_svd > 1e-12 * s[0]:
                ratios.append(np.linalg.norm(A - Uf @ Vf) / e_svd)
            ranks.append(k)
    return float(np.median(ratios)) if ratios else np.nan, float(np.median(ranks))


def run_seed(cfg, seed: int) -> dict:
    out = run(cfg, seed)
    X, XJ, XG, S = out["X"], out["XJ"], out["XG"], out["S"]
    g = cfg.gps[0]
    cd = out["meta"]["code_delay"][g.prn]
    r_true, U_true = int(out["meta"]["r_true"]), out["meta"]["U_true"]
    res = {"r_true": r_true}
    r_s, U_s, _ = find_U_ranked(X, "svd", cfg_like=cfg)
    res["svd"] = (r_s, *_grade(U_s, X, XJ, XG, g, cfg.fs, cd))
    r_h, _, _ = krylov_ranked(HankelOp(S, cfg.L), seed=seed, cfg_like=cfg)
    res["r_exact"] = r_h
    for K_s in K_S:
        for j, rule in enumerate(RULES):
            rng = np.random.default_rng(10_000 * seed + 10 * K_s + j)
            Xs, _ = sample_columns(X, K_s, rule, rng)
            r_k, U_k, _ = krylov_ranked(Xs, seed=seed, cfg_like=cfg)
            r_e, U_e, _ = find_U_ranked(Xs, "evd", cfg_like=cfg)
            Us = sl.svd(Xs, full_matrices=False)[0][:, :r_true]
            dk, rk, gk = _grade(U_k, X, XJ, XG, g, cfg.fs, cd)
            de, re_, _ = _grade(U_e, X, XJ, XG, g, cfg.fs, cd)
            res[("A", K_s, rule)] = (r_k, r_e, metrics.max_angle(Us, U_true), dk, de, rk, re_, gk)
    for Kb in KBS:
        for tau in TAUS:
            op = TileACAOp(X, cfg.M, cfg.L, Kb, tau)
            try:
                r1, U1, info1 = krylov_ranked(op, seed=seed, check=True, cfg_like=cfg)
                b1 = (r1, 0.0, float(info1["saturated"] and not info1["saturation_resolved"]), info1["orth_loss"],
                      *_grade(U1, X, XJ, XG, g, cfg.fs, cd)[:2])
            except FloatingPointError:
                b1 = (np.nan, 1.0, np.nan, np.nan, np.nan, np.nan)
            U2 = find_U(op.dense(), r_h, "svd")[0]
            d2, r2, g2 = _grade(U2, X, XJ, XG, g, cfg.fs, cd)
            c_ratio, c_rank = aca_vs_svd(XJ, cfg.M, cfg.L, Kb, tau)
            res[("B", Kb, tau)] = (op.storage_ratio(), float(np.median(op.ranks)), *b1, d2, r2, g2, c_ratio, c_rank)
    return res


def compute_accuracy(n_seeds: int) -> dict:
    data = {}
    for name in SCENARIOS:
        cfg = scenario_config(name)
        rows = [run_seed(cfg, seed) for seed in range(n_seeds)]
        data[f"{name}__r_true"] = np.array([r["r_true"] for r in rows], float)
        data[f"{name}__r_exact"] = np.array([r["r_exact"] for r in rows], float)
        data[f"{name}__svd"] = np.array([r["svd"] for r in rows], float)            # r, det, res, gl
        for K_s in K_S:
            for rule in RULES:
                data[f"{name}__A__{K_s}__{rule}"] = np.array([r[("A", K_s, rule)] for r in rows], float)
            pred = bbp_angle(replace(cfg, K=K_s), int(np.median(data[f"{name}__r_true"])))
            data[f"{name}__A__{K_s}__bbp_deg"] = np.array(pred["bbp_angle_weakest_deg"])
        for Kb in KBS:
            for tau in TAUS:
                data[f"{name}__B__{Kb}__{tau:g}"] = np.array([r[("B", Kb, tau)] for r in rows], float)
        a = data[f"{name}__A__250__uniform"]
        b = data[f"{name}__B__4000__3"]
        print(f"  {name}: svd det {data[f'{name}__svd'][:, 1].mean():.2f}; A K_s=250 uniform: r {np.median(a[:, 0]):.0f}, "
              f"det {a[:, 3].mean():.2f}, res {np.median(a[:, 5]):.1f} dB; B K_b=4000 tau=+3: ratio {np.median(b[:, 0]):.2f}, "
              f"B1 r {np.nanmedian(b[:, 2]):.0f}, B2 det {b[:, 8].mean():.2f}", flush=True)
    return data


# ---------- timing ----------

def callables(cfg, X, S) -> tuple[dict, dict]:
    fns, ops = {}, {}
    rng = np.random.default_rng(5)
    V = rng.standard_normal((X.shape[1], B)) + 1j * rng.standard_normal((X.shape[1], B))
    hop = HankelOp(S, cfg.L)
    fns["pipe_svd"] = lambda: find_U_ranked(X, "svd", cfg_like=cfg)
    fns["pipe_evd"] = lambda: find_U_ranked(X, "evd", cfg_like=cfg)
    fns["kr_dense"] = lambda: krylov_ranked(X, cfg_like=cfg)
    fns["kr_hankel"] = lambda: krylov_ranked(HankelOp(S, cfg.L), cfg_like=cfg)
    fns["dense_mat"] = lambda: DenseOp(X).matmat(V)
    fns["fft_mat"] = lambda: hop.matmat(V)
    for K_s in (250, 1000):
        def samp(K_s=K_s):
            return sample_columns(X, K_s, "uniform", np.random.default_rng(K_s))[0]
        fns[f"A_kr_{K_s}"] = lambda samp=samp: krylov_ranked(samp(), cfg_like=cfg)
        fns[f"A_evd_{K_s}"] = lambda samp=samp: find_U_ranked(samp(), "evd", cfg_like=cfg)
    for Kb in KBS:
        for tau in TIMED_TAUS:
            tag = f"{Kb}_{tau:g}"
            ops[tag] = TileACAOp(X, cfg.M, cfg.L, Kb, tau)

            def b1(Kb=Kb, tau=tau):
                try:
                    return krylov_ranked(TileACAOp(X, cfg.M, cfg.L, Kb, tau), cfg_like=cfg)
                except FloatingPointError:
                    return None

            def b2(Kb=Kb, tau=tau):
                r = krylov_ranked(HankelOp(S, cfg.L), cfg_like=cfg)[0]
                theta, Qb, Ub = krylov_ritz(TileACAOp(X, cfg.M, cfg.L, Kb, tau), B, Q)
                return Qb @ Ub[:, :r]

            fns[f"B_build_{tag}"] = lambda Kb=Kb, tau=tau: TileACAOp(X, cfg.M, cfg.L, Kb, tau)
            fns[f"B_matvec_{tag}"] = lambda op=ops[tag]: op.matmat(V)
            fns[f"B1_total_{tag}"] = b1
            fns[f"B2_total_{tag}"] = b2
    return fns, ops


def compute_timing() -> dict:
    data = {}
    for name in SCENARIOS:
        cfg = scenario_config(name)
        out = run(cfg, 0)
        fns, ops = callables(cfg, out["X"], out["S"])
        gate = wait_for_quiet()
        t = time_interleaved(fns)
        for lb, v in t.items():
            data[f"T_{name}__{lb}"] = np.array(v["median"])
        for tag, op in ops.items():
            data[f"T_{name}__ratio_{tag}"] = np.array(op.storage_ratio())
        for k, v in gate.items():
            data[f"T_{name}__gate_{k}"] = np.array(v)
        print(f"  timing {name}: load {gate['load1_first']:.2f} -> {gate['load1']:.2f} ({gate['load_waits']} waits); "
              + ", ".join(f"{lb} {1e3 * v['median']:.1f}" for lb, v in t.items()) + " ms", flush=True)
    return data


def compute(n_seeds: int) -> dict:
    print("Accuracy (A, B, C):", flush=True)
    data = compute_accuracy(n_seeds)
    print("Timing:", flush=True)
    data.update(compute_timing())
    return data


# ---------- summary ----------

def _st(v) -> dict | None:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))} if v.size else None


def summarize(data: dict) -> dict:
    out = {"A_column_sampling": {}, "B_aca": {}, "C_aca_vs_svd": {}, "timing_ms": {}, "baseline": {}}
    for name in SCENARIOS:
        sv = data[f"{name}__svd"]
        out["baseline"][name] = {"svd_det": float(sv[:, 1].mean()), "svd_res_db": _st(sv[:, 2]),
                                 "svd_gl_db": _st(sv[:, 3]), "r_true": _st(data[f"{name}__r_true"]),
                                 "r_exact": _st(data[f"{name}__r_exact"])}
        r_svd = sv[:, 0]
        A = {}
        for K_s in K_S:
            for rule in RULES:
                a = data[f"{name}__A__{K_s}__{rule}"]
                f = dict(zip(A_FIELDS, a.T))
                A[f"{K_s}_{rule}"] = {
                    "r_kr": _st(f["r_kr"]), "r_kr_minus_r_svd": _st(f["r_kr"] - r_svd), "r_evd": _st(f["r_evd"]),
                    "angle_deg": _st(np.degrees(f["angle"])), "bbp_pred_deg": float(data[f"{name}__A__{K_s}__bbp_deg"]),
                    "det_kr": float(f["det_kr"].mean()), "det_evd": float(f["det_evd"].mean()),
                    "res_kr_db": _st(f["res_kr"]), "res_evd_db": _st(f["res_evd"]), "gl_kr_db": _st(f["gl_kr"]),
                    "res_pred_db": float(10 * np.log10(np.median(r_svd) / K_s))}
        out["A_column_sampling"][name] = A
        Bd, Cd = {}, {}
        for Kb in KBS:
            for tau in TAUS:
                b = data[f"{name}__B__{Kb}__{tau:g}"]
                f = dict(zip(B_FIELDS, b.T))
                n = len(b)
                Bd[f"{Kb}_{tau:g}"] = {
                    "storage_ratio": _st(f["ratio"]), "tile_rank": _st(f["rank_med"]),
                    "B1": {"r": _st(f["b1_r"]), "errors_sigma2_nonpositive": int(np.nansum(f["b1_err"])),
                           "saturated_unresolved": int(np.nansum(f["b1_sat"])), "orth_loss_max": float(np.nanmax(f["b1_orth"]))
                           if np.isfinite(f["b1_orth"]).any() else None,
                           "r_equal_exact": int(np.sum(f["b1_r"] == data[f"{name}__r_exact"])),
                           "det": float(np.nanmean(f["b1_det"])) if np.isfinite(f["b1_det"]).any() else None,
                           "res_db": _st(f["b1_res"])},
                    "B2": {"det": float(f["b2_det"].mean()), "res_db": _st(f["b2_res"]), "gl_db": _st(f["b2_gl"]),
                           "d_res_vs_svd_db": _st(f["b2_res"] - sv[:, 2])}, "n_seeds": n}
                Cd[f"{Kb}_{tau:g}"] = {"err_ratio_aca_over_svd": _st(f["c_ratio"]), "xj_tile_rank": _st(f["c_rank"])}
        out["B_aca"][name] = Bd
        out["C_aca_vs_svd"][name] = Cd
        out["timing_ms"][name] = {k.split("__", 1)[1]: 1e3 * float(v) for k, v in data.items()
                                  if k.startswith(f"T_{name}__") and "__ratio_" not in k and "__gate_" not in k}
        out["timing_ms"][name]["load"] = {k.split("gate_")[1]: float(v) for k, v in data.items()
                                          if k.startswith(f"T_{name}__gate_")}
    out["best_variant"] = best_variant(out)
    return out


def best_variant(s: dict) -> dict:
    """p3_05 P6: fastest variant (default-scenario time) with detection within 0.01 of the svd pipeline in every
    scenario; candidates: column sampling (+ krylov_ranked / + evd) at timed K_s, B2 at timed (K_b, tau)."""
    cands = []
    for K_s in (250, 1000):
        for kind in ("kr", "evd"):
            ok = all(s["A_column_sampling"][n][f"{K_s}_uniform"][f"det_{kind}"] >= s["baseline"][n]["svd_det"] - 0.01
                     for n in SCENARIOS)
            cands.append({"variant": f"A_{kind}_{K_s}", "ok": ok, "t_default_ms": s["timing_ms"]["default"][f"A_{kind}_{K_s}"]})
    for Kb in KBS:
        for tau in (3, 10):
            ok = all(s["B_aca"][n][f"{Kb}_{tau}"]["B2"]["det"] >= s["baseline"][n]["svd_det"] - 0.01 for n in SCENARIOS)
            cands.append({"variant": f"B2_{Kb}_{tau}", "ok": ok,
                          "t_default_ms": s["timing_ms"]["default"][f"B2_total_{Kb}_{tau}"]})
    good = [c for c in cands if c["ok"]]
    best = min(good, key=lambda c: c["t_default_ms"]) if good else None
    if best is None:                                      # spec fallback: column sampling at the smallest safe K_s
        safe = [K for K in K_S if all(s["A_column_sampling"][n][f"{K}_uniform"]["det_kr"] >= s["baseline"][n]["svd_det"] - 0.01
                                      for n in SCENARIOS)]
        best = {"variant": f"A_kr_{min(safe)}" if safe else None, "ok": bool(safe), "fallback": True}
    return {"chosen": best, "candidates": cands}


def predictions(s: dict) -> dict:
    A, Bd, C, T = s["A_column_sampling"], s["B_aca"], s["C_aca_vs_svd"], s["timing_ms"]
    out = {
        "P1 A angle = BBP within ~1 deg; detection holds until BBP crossing; uniform = norm": {
            n: {K: {"angle_med": A[n][f"{K}_uniform"]["angle_deg"]["median"], "bbp": A[n][f"{K}_uniform"]["bbp_pred_deg"],
                    "det_uniform": A[n][f"{K}_uniform"]["det_kr"], "det_norm": A[n][f"{K}_norm"]["det_kr"],
                    "svd_det": s["baseline"][n]["svd_det"]} for K in K_S} for n in SCENARIOS},
        "A1' residual ~ 10 log10(r / K_s)": {n: {K: [A[n][f"{K}_uniform"]["res_kr_db"]["median"], A[n][f"{K}_uniform"]["res_pred_db"]]
                                               for K in K_S} for n in SCENARIOS},
        "P2 A time ~ K_s / K of the full pipeline": {
            n: {"A_kr_250 / kr_dense": T[n]["A_kr_250"] / T[n]["kr_dense"], "A_kr_1000 / kr_dense": T[n]["A_kr_1000"] / T[n]["kr_dense"],
                "A_evd_250 / pipe_evd": T[n]["A_evd_250"] / T[n]["pipe_evd"],
                "A_evd_1000 / pipe_evd": T[n]["A_evd_1000"] / T[n]["pipe_evd"]} for n in SCENARIOS},
        "P3 B1 rank nonsense at tau >= 0": {n: {k: {"r": v["B1"]["r"], "r_equal_exact": v["B1"]["r_equal_exact"],
                                                    "sigma2<=0 errors": v["B1"]["errors_sigma2_nonpositive"]}
                                                for k, v in Bd[n].items()} for n in SCENARIOS},
        "P4 B2 detection / compression": {n: {k: {"ratio": v["storage_ratio"]["median"], "det": v["B2"]["det"],
                                                  "svd_det": s["baseline"][n]["svd_det"],
                                                  "d_res_med_db": v["B2"]["d_res_vs_svd_db"]["median"]}
                                              for k, v in Bd[n].items()} for n in SCENARIOS},
        "P5 no net speed-up over HankelOp at L = 16": {
            n: {"kr_hankel": T[n]["kr_hankel"], **{f"B2_total_{t}": T[n][f"B2_total_{t}"] for t in ("1024_3", "1024_10", "4000_3", "4000_10")},
                **{f"B_build_{t}": T[n][f"B_build_{t}"] for t in ("1024_10", "4000_10")},
                **{f"B_matvec_{t}": T[n][f"B_matvec_{t}"] for t in ("1024_10", "4000_10")}, "dense_mat": T[n]["dense_mat"],
                "fft_mat": T[n]["fft_mat"]} for n in SCENARIOS},
        "P6 C ACA within 10x of truncated SVD": C,
    }
    return out


# ---------- figures ----------

def plot_colsample(data: dict, s: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for name in SCENARIOS:
        A = s["A_column_sampling"][name]
        for rule, mk, ls in (("uniform", "o", "-"), ("norm", "s", ":")):
            ang = [A[f"{K}_{rule}"]["angle_deg"] for K in K_S]
            axes[0].plot(K_S, [a["median"] for a in ang], ls=ls, marker=mk, ms=5, color=COLORS[name], mfc="white" if rule == "norm" else COLORS[name])
            res = [A[f"{K}_{rule}"]["res_kr_db"]["median"] for K in K_S]
            axes[1].plot(K_S, res, ls=ls, marker=mk, ms=5, color=COLORS[name], mfc="white" if rule == "norm" else COLORS[name])
            axes[2].plot(K_S, [A[f"{K}_{rule}"]["det_kr"] for K in K_S], ls=ls, marker=mk, ms=5, color=COLORS[name],
                         mfc="white" if rule == "norm" else COLORS[name])
        axes[0].plot(K_S, [A[f"{K}_uniform"]["bbp_pred_deg"] for K in K_S], ls="--", lw=1, color=COLORS[name])
        axes[1].plot(K_S, [A[f"{K}_uniform"]["res_pred_db"] for K in K_S], ls="--", lw=1, color=COLORS[name])
        axes[1].axhline(s["baseline"][name]["svd_res_db"]["median"], color=COLORS[name], lw=0.8, alpha=0.5)
        axes[2].axhline(s["baseline"][name]["svd_det"], color=COLORS[name], lw=0.8, alpha=0.5)
    for ax, yl, tt in ((axes[0], "max angle to U_true, deg (median)", "Subspace angle vs BBP (dashed)"),
                       (axes[1], "residual jammer, dB re noise (median)", "Residual after projecting the full X; dashed: 10 log10(r / K_s)"),
                       (axes[2], "detection rate (20 seeds)", "Detection; thin line: svd pipeline on full X")):
        ax.set_xscale("log")
        ax.set_xticks(K_S, [str(k) for k in K_S])
        ax.minorticks_off()
        ax.set_xlabel("K_s sampled columns (of K = 4000)")
        ax.set_ylabel(yl)
        ax.set_title(tt, fontsize=9, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[2].set_ylim(-0.03, 1.05)
    handles = [plt.Line2D([], [], color=COLORS[n], lw=2, label=n) for n in SCENARIOS]
    handles += [plt.Line2D([], [], color="#5f5e5a", marker="o", label="uniform sampling"),
                plt.Line2D([], [], color="#5f5e5a", marker="s", mfc="white", ls=":", label="squared-norm sampling"),
                plt.Line2D([], [], color="#5f5e5a", ls="--", lw=1, label="prediction (BBP / 10 log10(r/K_s))")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, frameon=False)
    fig.suptitle("p3_04 A: U from K_s sampled columns (krylov_ranked), full X projected", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    paths = savefig(fig, "p3_04_colsample_bbp")
    plt.close(fig)
    return paths


def plot_tradeoff(s: dict) -> list[Path]:
    """Detection vs time per scenario; one legend entry per variant (no per-point labels: the points overlap)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    style = {}
    for ax, name in zip(axes, SCENARIOS):
        T, A, Bd = s["timing_ms"][name], s["A_column_sampling"][name], s["B_aca"][name]
        base = s["baseline"][name]
        pts = [("svd pipeline", T["pipe_svd"], base["svd_det"], "#222222", "D", True),
               ("evd pipeline", T["pipe_evd"], base["svd_det"], "#888780", "D", True),
               ("krylov_ranked HankelOp", T["kr_hankel"], base["svd_det"], "#1D9E75", "D", True)]
        for K, fill in ((250, False), (1000, True)):
            pts.append((f"A: {K} cols + krylov_ranked", T[f"A_kr_{K}"], A[f"{K}_uniform"]["det_kr"], "#378ADD", "o", fill))
            pts.append((f"A: {K} cols + evd", T[f"A_evd_{K}"], A[f"{K}_uniform"]["det_evd"], "#7F77DD", "o", fill))
        for Kb, fill in ((1024, False), (4000, True)):
            for tau, c2, c1 in ((3, "#D85A30", "#D4537E"), (10, "#993C1D", "#72243E")):
                b = Bd[f"{Kb}_{tau}"]
                pts.append((f"B2 (exact rank): K_b {Kb}, tau {tau:+d} dB", T[f"B2_total_{Kb}_{tau}"], b["B2"]["det"], c2, "s", fill))
                if b["B1"]["det"] is not None:
                    pts.append((f"B1 (rank from X_tilde): K_b {Kb}, tau {tau:+d} dB", T[f"B1_total_{Kb}_{tau}"],
                                b["B1"]["det"], c1, "^", fill))
        for lab, t, d, c, mk, fill in pts:
            ax.plot(t, d, marker=mk, ms=8, color=c, mfc=c if fill else "white", mew=1.6, ls="none")
            style.setdefault(lab, (c, mk, fill))
        ax.axhline(base["svd_det"], color="#b4b2a9", lw=0.8, zorder=0)
        ax.set_xscale("log")
        ax.set_xlabel("time per call (seed 0), ms")
        ax.set_title(f"{name} (grey line: svd pipeline detection)", fontsize=9.5, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("detection rate (20 seeds)")
    axes[0].set_ylim(-0.05, 1.08)
    handles = [plt.Line2D([], [], marker=mk, ms=7, color=c, mfc=c if fill else "white", mew=1.6, ls="none", label=lab)
               for lab, (c, mk, fill) in style.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle("p3_04: detection rate vs time per variant (diamonds: exact baselines; circles: column sampling; "
                 "squares / triangles: ACA tiles)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    paths = savefig(fig, "p3_04_aca_tradeoff")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p3_04_aca_cur", lambda: compute(args.seeds), args.replot)
    summary = summarize(data)
    summary["predictions_vs_measured"] = predictions(summary)
    summary["settings"] = {"seeds": int(data["default__r_true"].size), "K_s": list(K_S), "K_b": list(KBS),
                           "taus_db": list(TAUS), "b": B, "q": Q}
    summary["environment"] = environment()
    paths = plot_colsample(data, summary) + plot_tradeoff(summary)
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p3_04_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
