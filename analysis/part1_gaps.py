"""P1-04 gaps: how well U is estimated, and how fast rSVD converges, depends on the singular-value gaps.

Run from the repo root: python -m analysis.part1_spectrum gap [--seeds 20 | --quick] [--replot]
(this module holds the `gap` subcommand of part1_spectrum).

A: per run at r = r_true: gap_dB = 20 log10(s_r / s_{r+1}), consecutive gaps for k <= r, largest principal angle
   between the SVD U_r of X and meta U_true, and the Davis-Kahan (Wedin) bound ||E|| / (s_r - s_{r+1}),
   E = X - XJ (noise + GPS).
B: rSVD (common.rsvd) with p in {5, 10}, q in {0, 1, 2}, k = r_true: max relative error of s_1..s_r, largest angle
   to the SVD U_r, and residual_jnr_db(rSVD U) - residual_jnr_db(SVD U).
"""
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import subspace_angles  # noqa: E402

from analysis.common import RESULTS, cache, predicted_spikes, rsvd, run, savefig  # noqa: E402
from sim import default_config  # noqa: E402
from sim.metrics import residual_jnr_db  # noqa: E402
from sim.provenance import stamp  # noqa: E402
from sim.sketch import COLORS  # noqa: E402
from sim.truth import qr_svd  # noqa: E402

WIDE_JNRS = (30.0, 45.0, 60.0, 75.0)
RSVD_SCEN = ("narrow", "wide", "default")
P_GRID = (5, 10)
Q_GRID = (0, 1, 2)
MATCH_DB = 1.0          # rSVD "matches" SVD if the 90th percentile of |residual difference| is within this
N_GAPS = 20             # consecutive gaps stored per run


def gap_scenarios() -> dict:
    """narrow only (J1), wide only (J2), default (J1 + J2), and J2 alone at JNR 30/45/60/75 dB (wide = J2 at 60)."""
    base = default_config()
    j1 = next(j for j in base.jammers if j.kind == "narrow")
    j2 = next(j for j in base.jammers if j.kind != "narrow")
    sc = {"narrow": replace(base, jammers=[j1]), "wide": replace(base, jammers=[j2]), "default": base}
    for jnr in WIDE_JNRS:
        sc[f"wide_jnr{jnr:g}"] = replace(base, jammers=[replace(j2, jnr_db=jnr)])
    return sc


def _max_angle(A: np.ndarray, B: np.ndarray) -> float:
    """Largest principal angle (rad) between span(A) and span(B)."""
    return float(np.max(subspace_angles(A, B)))


def compute(n_seeds: int) -> dict:
    data = {}
    for name, cfg in gap_scenarios().items():
        rows = {k: [] for k in ("s", "r", "angle", "norm_e", "serr", "rangle", "dres", "pred")}
        for seed in range(n_seeds):
            out = run(cfg, seed)
            X, XJ = out["X"], out["XJ"]
            U, s = qr_svd(X)
            r = int(out["meta"]["r_true"])
            rows["s"].append(s)
            rows["r"].append(r)
            rows["angle"].append(_max_angle(U[:, :r], out["meta"]["U_true"]))
            rows["norm_e"].append(qr_svd(X - XJ)[1][0])
            if name in RSVD_SCEN:
                serr, rang, dres, pred = (np.zeros((len(P_GRID), len(Q_GRID))) for _ in range(4))
                res_svd = residual_jnr_db(XJ, U[:, :r])
                for i, p in enumerate(P_GRID):
                    for j, q in enumerate(Q_GRID):
                        Ur, sr = rsvd(X, r, p, q, np.random.default_rng([seed, p, q]))
                        serr[i, j] = np.max(np.abs(sr - s[:r]) / s[:r])
                        rang[i, j] = _max_angle(Ur, U[:, :r])
                        dres[i, j] = residual_jnr_db(XJ, Ur) - res_svd
                        pred[i, j] = (s[r + p] / s[r - 1]) ** (2 * q + 1)
                for k, v in (("serr", serr), ("rangle", rang), ("dres", dres), ("pred", pred)):
                    rows[k].append(v)
        data.update({f"{name}__{k}": np.array(v) for k, v in rows.items() if v})
    return data


def _consecutive_gaps(s: np.ndarray) -> np.ndarray:
    """20 log10(s_k / s_{k+1}) for k = 1..N_GAPS (rows: runs)."""
    return 20 * np.log10(s[:, :N_GAPS] / s[:, 1:N_GAPS + 1])


def bbp_angle(cfg, r: int) -> dict:
    """BBP prediction of the largest angle: the r-th (weakest kept) jammer spike ell_r has
    cos^2 = (1 - beta/ell^2) / (1 + beta/ell) between its SVD vector and its true direction."""
    beta = cfg.M * cfg.L / cfg.K
    ell = predicted_spikes(cfg, include_gps=False)[r - 1]
    c2 = max((1 - beta / ell ** 2) / (1 + beta / ell), 0.0)
    return {"ell_weakest_kept": round(float(ell), 3), "bbp_angle_weakest_deg": float(np.degrees(np.arccos(np.sqrt(c2))))}


def summarize(data: dict) -> dict:
    out = {"scenarios": {}, "rsvd": {}, "match_db": MATCH_DB}
    for name in gap_scenarios():
        S, r = data[f"{name}__s"], data[f"{name}__r"]
        idx = np.arange(len(r))
        gap_r = 20 * np.log10(S[idx, r - 1] / S[idx, r])
        dk = np.minimum(data[f"{name}__norm_e"] / (S[idx, r - 1] - S[idx, r]), 1.0)
        sin_a = np.sin(data[f"{name}__angle"])
        g = _consecutive_gaps(S)
        out["scenarios"][name] = {
            "r_true": sorted({int(x) for x in r}),
            "gap_db_at_r_mean": float(gap_r.mean()),
            "gap_db_at_r_p10_p90": [float(x) for x in np.percentile(gap_r, [10, 90])],
            "consecutive_gaps_db_mean_k_le_r": [round(float(x), 2) for x in g[:, :int(r.min())].mean(axis=0)],
            "smallest_gap_k_le_r_db_mean": float(np.mean([g[i, :r[i]].min() for i in idx])),
            "max_angle_deg_mean": float(np.degrees(data[f"{name}__angle"]).mean()),
            "max_angle_deg_p90": float(np.percentile(np.degrees(data[f"{name}__angle"]), 90)),
            "sin_angle_mean": float(sin_a.mean()),
            "davis_kahan_bound_mean": float(dk.mean()),
            "davis_kahan_ratio_unclipped_mean": float(np.mean(data[f"{name}__norm_e"] / (S[idx, r - 1] - S[idx, r]))),
            **bbp_angle(gap_scenarios()[name], int(np.median(r))),
            "davis_kahan_holds_fraction": float(np.mean(sin_a <= dk + 1e-12)),
            "n_seeds": int(len(r)),
        }
    needs_q = []
    for name in RSVD_SCEN:
        out["rsvd"][name] = {}
        for i, p in enumerate(P_GRID):
            rows = []
            for j, q in enumerate(Q_GRID):
                d = data[f"{name}__dres"][:, i, j]
                rows.append({"q": q, "dres_db_mean": float(d.mean()), "dres_db_p90_abs": float(np.percentile(np.abs(d), 90)),
                             "serr_max_rel_mean": float(data[f"{name}__serr"][:, i, j].mean()),
                             "angle_deg_mean": float(np.degrees(data[f"{name}__rangle"][:, i, j]).mean()),
                             "pred_err_weakest_mean": float(data[f"{name}__pred"][:, i, j].mean()),
                             "matches": bool(np.percentile(np.abs(d), 90) <= MATCH_DB)})
            q_min = next((row["q"] for row in rows if row["matches"]), None)
            out["rsvd"][name][f"p{p}"] = {"by_q": rows, "min_q_to_match": q_min}
            if q_min is None or q_min >= 1:
                needs_q.append(f"{name} (p={p}): q_min = {q_min}")
    out["needs_q_ge_1"] = needs_q
    return out


SCEN_COLORS = {"narrow": COLORS["jammer"], "default": "#222222",
               # J2 JNR sweep: one hue, light -> dark with JNR (wide = J2 at 60 dB, drawn as wide_jnr60)
               "wide_jnr30": "#9CC3EE", "wide_jnr45": "#5FA0E4", "wide_jnr60": COLORS["after"], "wide_jnr75": "#1D5FA8",
               "wide": COLORS["after"]}


def plot(data: dict, summary: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    for name in RSVD_SCEN:
        g = _consecutive_gaps(data[f"{name}__s"])
        k = np.arange(1, N_GAPS + 1)
        lo, hi = np.percentile(g, [10, 90], axis=0)
        ax.fill_between(k, lo, hi, color=SCEN_COLORS[name], alpha=0.2, lw=0)
        ax.plot(k, g.mean(axis=0), color=SCEN_COLORS[name], lw=2, marker="o", ms=3, label=name)
        r = summary["scenarios"][name]["r_true"][0]
        ax.plot(r, g[:, r - 1].mean(), "s", ms=9, mfc="none", mec=SCEN_COLORS[name], mew=1.6)
    ax.plot([], [], "s", ms=9, mfc="none", mec="gray", label="k = r_true")
    ax.set_xlabel("k")
    ax.set_ylabel("gap 20 log10(s_k / s_{k+1}) [dB]")
    ax.set_title("Consecutive gaps (mean, 10-90% band)", fontsize=10)
    ax.set_xticks(range(1, N_GAPS + 1, 2))

    ax = axes[1]
    for name in [n for n in gap_scenarios() if n not in ("wide", "narrow")]:
        S, r = data[f"{name}__s"], data[f"{name}__r"]
        idx = np.arange(len(r))
        gap_r = 20 * np.log10(S[idx, r - 1] / S[idx, r])
        dk = np.minimum(data[f"{name}__norm_e"] / (S[idx, r - 1] - S[idx, r]), 1.0)
        ax.scatter(gap_r, np.sin(data[f"{name}__angle"]), s=16, color=SCEN_COLORS[name],
                   label=name.replace("wide_jnr", "wide, JNR ").replace("60", "60 (= wide)"))
        ax.scatter(gap_r, dk, s=30, marker="_", color=SCEN_COLORS[name], alpha=0.8)
        sc = summary["scenarios"][name]
        ax.plot(sc["gap_db_at_r_mean"], np.sin(np.radians(sc["bbp_angle_weakest_deg"])), "D", ms=9, mfc="none",
                mec=SCEN_COLORS[name], mew=1.5)
    ax.scatter([], [], marker="_", s=30, color="gray", label="Davis-Kahan bound (clipped at 1)")
    ax.plot([], [], "D", ms=8, mfc="none", mec="gray", label="BBP, weakest kept spike")
    nw = summary["scenarios"]["narrow"]
    ax.text(0.98, 0.03, f"narrow (off-scale): gap {nw['gap_db_at_r_mean']:.0f} dB,\n"
            f"sin {np.sin(np.radians(nw['max_angle_deg_mean'])):.1e}, DK {nw['davis_kahan_bound_mean']:.1e}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=SCEN_COLORS["narrow"])
    ax.set_xlim(0, 8)
    ax.set_ylim(0.03, 1.5)
    ax.set_yscale("log")
    ax.set_xlabel("gap at r_true: 20 log10(s_r / s_{r+1}) [dB]")
    ax.set_ylabel("sin(largest angle to U_true)")
    ax.set_title("Subspace error vs gap (all runs)", fontsize=10)

    ax = axes[2]
    q = np.array(Q_GRID)
    for name in RSVD_SCEN:
        for i, (p, ls) in enumerate(zip(P_GRID, ("-", "--"))):
            d = data[f"{name}__dres"][:, i, :]
            lo, hi = np.percentile(d, [10, 90], axis=0)
            x = q + (0.04 * (i - 0.5))
            ax.errorbar(x, d.mean(axis=0), yerr=[d.mean(axis=0) - lo, hi - d.mean(axis=0)], color=SCEN_COLORS[name],
                        ls=ls, lw=1.8, marker="o", ms=4, capsize=3, label=f"{name}, p = {p}")
    ax.axhspan(-MATCH_DB, MATCH_DB, color="gray", alpha=0.12, lw=0)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(-0.5, None)
    ax.set_xticks(Q_GRID)
    ax.set_xlabel("q (power iterations)")
    ax.set_ylabel("residual JNR: rSVD - SVD [dB]")
    ax.set_title(f"rSVD vs SVD, k = r_true (gray: within {MATCH_DB:g} dB)", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    n = summary["scenarios"]["default"]["n_seeds"]
    fig.suptitle(f"Gaps, subspace accuracy and rSVD convergence (K = 4000, {n} seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    paths = savefig(fig, "fig4_gaps")
    plt.close(fig)
    return paths


def main(args) -> None:
    data = cache("gaps", lambda: compute(args.seeds), args.replot)
    summary = summarize(data)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "gap_summary.json"
    out.write_text(json.dumps({**summary, "provenance": stamp()}, indent=2) + "\n")
    for p in plot(data, summary) + [out]:
        print(p)
