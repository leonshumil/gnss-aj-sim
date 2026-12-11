"""p2_02: accuracy and detection of the five find_U methods, 20 seeds (criterion: DETECTION).

Run from the repo root: python -m analysis.part2_accuracy [--seeds 20 | --quick] [--replot]
Scenarios: `default` (Part 1 default_config) and `wideband` (p1_04 gap_scenarios()["wide"]: J2 alone).
Per seed one X is shared by every method; r = estimate_rank(X, cfg). dRes = residual(method) - residual(svd), paired.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                   # single thread, before numpy is imported

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.common import RESULTS, cache, parse_args, run, svals, savefig  # noqa: E402
from analysis.methods import find_U, project  # noqa: E402
from analysis.part1_gaps import gap_scenarios  # noqa: E402
from analysis.part1_rank_rule import estimate_rank  # noqa: E402
from sim import default_config, metrics  # noqa: E402
from sim.provenance import stamp  # noqa: E402

P = 10
CELLS = ([("svd", "svd", {}), ("evd", "evd", {}), ("rrqr", "rrqr", {})]
         + [(f"rsvd_q{q}", "rsvd", {"p": P, "q": q}) for q in range(5)]
         + [(f"krylov_q{q}", "krylov", {"p": P, "q": q}) for q in (1, 2, 3)])
FIELDS = ("detected", "peak", "residual_db", "gps_loss_db", "angle_rad", "passes", "matvecs", "time_s")
FLOOR_DB = 1e-3
COLORS = {"svd": "#222222", "evd": "#888780", "rrqr": "#D85A30", "rsvd": "#378ADD", "krylov": "#1D9E75",
          "U_true": "#7F77DD"}


def scenarios() -> dict:
    return {"default": default_config(), "wideband": gap_scenarios()["wide"]}


def run_seed(cfg, seed: int) -> dict:
    """All cells (and U_true) on one X. Returns {cell: {field: value}} plus r, r_true, skipped cells."""
    out = run(cfg, seed)
    X, XJ, XG = out["X"], out["XJ"], out["XG"]
    r = estimate_rank(X, cfg)
    g = cfg.gps[0]
    cd = out["meta"]["code_delay"][g.prn]
    U_svd = find_U(X, r, "svd")[0]
    res = {"r": r, "r_true": int(out["meta"]["r_true"]), "skipped": []}

    def grade(U, info):
        d = metrics.detect(project(U, X)[0], g.prn, cfg.fs, g.doppler_hz, cd)
        return {"detected": d["detected"], "peak": d["peak_ratio"], "residual_db": metrics.residual_jnr_db(XJ, U),
                "gps_loss_db": metrics.gps_loss_db(XG, U),
                "angle_rad": metrics.max_angle(U, U_svd) if U.shape[1] == r else np.nan,
                "passes": info.get("passes", np.nan), "matvecs": np.nan if info.get("matvecs") is None else info["matvecs"],
                "time_s": info.get("time_s", np.nan)}

    for label, method, opts in CELLS:
        o = {**opts, "seed": seed} if method in ("rsvd", "krylov") else opts
        try:
            res[label] = grade(*find_U(X, r, method, **o))
        except ValueError:
            res["skipped"].append(label)
    res["U_true"] = grade(out["meta"]["U_true"], {})
    return res


def compute(n_seeds: int, names: tuple[str, ...] | None = None) -> dict:
    data = {}
    for name, cfg in scenarios().items():
        if names and name not in names:
            continue
        rows = [run_seed(cfg, seed) for seed in range(n_seeds)]
        data[f"{name}__r"] = np.array([x["r"] for x in rows])
        data[f"{name}__r_true"] = np.array([x["r_true"] for x in rows])
        for label in [c[0] for c in CELLS] + ["U_true"]:
            for f in FIELDS:
                data[f"{name}__{label}__{f}"] = np.array([x[label][f] if label in x else np.nan for x in rows], float)
        print(f"  {name}: {n_seeds} seeds", flush=True)
    return data


def per_direction(seed: int = 0, q: int = 2) -> dict:
    """rsvd (p = 10, q) on default seed: angle of each svd direction u_i to span(U_rsvd), against s_i, and the jammer
    energy that this angle leaks, s_i^2 sin^2 / (N K), in dB per entry."""
    cfg = default_config()
    out = run(cfg, seed)
    X = out["X"]
    r = estimate_rank(X, cfg)
    U_svd = find_U(X, r, "svd")[0]
    U_r = find_U(X, r, "rsvd", p=P, q=q, seed=seed)[0]
    s = svals(X)
    sin = np.linalg.norm(U_svd - U_r @ (U_r.conj().T @ U_svd), axis=0)
    N, K = X.shape
    return {"s_db": [round(float(x), 2) for x in 20 * np.log10(s[:r] / np.sqrt(K))],
            "angle_deg": [round(float(x), 3) for x in np.degrees(np.arcsin(np.clip(sin, 0, 1)))],
            "leak_db_per_entry": [round(float(x), 2) for x in 10 * np.log10(s[:r] ** 2 * sin ** 2 / (N * K))],
            "residual_svd_db": metrics.residual_jnr_db(out["XJ"], U_svd),
            "residual_rsvd_db": metrics.residual_jnr_db(out["XJ"], U_r)}


def _stats(v: np.ndarray) -> dict:
    v = v[~np.isnan(v)]
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())} if len(v) else None


def summarize(data: dict) -> dict:
    out = {"scenarios": {}, "cells": {c[0]: {"method": c[1], "opts": c[2]} for c in CELLS}}
    for name in scenarios():
        if f"{name}__r" not in data:
            continue
        sc = {"r": [int(x) for x in data[f"{name}__r"]], "r_true": [int(x) for x in data[f"{name}__r_true"]],
              "n_seeds": int(len(data[f"{name}__r"])), "methods": {}, "skipped": []}
        sc["r_equals_r_true"] = int(np.sum(data[f"{name}__r"] == data[f"{name}__r_true"]))
        base = data[f"{name}__svd__residual_db"]
        for label in [c[0] for c in CELLS] + ["U_true"]:
            k = f"{name}__{label}__"
            if np.all(np.isnan(data[k + "residual_db"])):
                sc["skipped"].append(label)
                continue
            dres = data[k + "residual_db"] - base
            sc["methods"][label] = {
                "detection_rate": float(np.nanmean(data[k + "detected"])),
                "residual_db": _stats(data[k + "residual_db"]),
                "dres_db_median": float(np.median(dres)), "dres_db_max": float(np.max(dres)),
                "dres_db_min": float(np.min(dres)), "n_dres_gt_0p5": int(np.sum(dres > 0.5)),
                "gps_loss_db_median": float(np.median(data[k + "gps_loss_db"])),
                "angle_rad_median": None if label == "U_true" else float(np.nanmedian(data[k + "angle_rad"])),
                "angle_rad_max": None if label == "U_true" else float(np.nanmax(data[k + "angle_rad"])),
                "passes": None if np.isnan(data[k + "passes"][0]) else int(data[k + "passes"][0]),
                "matvecs_median": None if np.all(np.isnan(data[k + "matvecs"])) else float(np.nanmedian(data[k + "matvecs"])),
                "peak_median": float(np.median(data[k + "peak"])),
            }
        out["scenarios"][name] = sc
    return out


def _floor(v):
    return np.maximum(v, FLOOR_DB)


def plot_dres(data: dict, summary: dict) -> list[Path]:
    names = list(summary["scenarios"])
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 4.6), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        base = data[f"{name}__svd__residual_db"]

        def series(label):
            d = data[f"{name}__{label}__residual_db"] - base
            return np.median(d), d.min(), d.max(), int(data[f"{name}__{label}__passes"][0])

        for fam, qs in (("rsvd", range(5)), ("krylov", (1, 2, 3))):
            pts = [series(f"{fam}_q{q}") + (q,) for q in qs
                   if f"{fam}_q{q}" in summary["scenarios"][name]["methods"]]
            x = np.array([p[3] for p in pts]) + (0.08 if fam == "krylov" else -0.08)
            med = np.array([p[0] for p in pts])
            lo, hi = _floor(np.array([p[1] for p in pts])), _floor(np.array([p[2] for p in pts]))
            ax.errorbar(x, _floor(med), yerr=[_floor(med) - lo, hi - _floor(med)], color=COLORS[fam], lw=2,
                        marker="o", ms=6, capsize=3, label=f"{fam} (p = {P})")
            for xi, m, p in zip(x, med, pts):
                ax.annotate(f"q={p[4]}", (xi, _floor(m)), textcoords="offset points", xytext=(6, 4), fontsize=8,
                            color=COLORS[fam])
        for label, mk, dx in (("svd", "s", -0.12), ("evd", "D", 0.0), ("rrqr", "^", 0.12)):
            m, lo, hi, pa = series(label)
            ax.errorbar([pa + dx], [_floor(m)], yerr=[[_floor(m) - _floor(lo)], [_floor(hi) - _floor(m)]], color=COLORS[label],
                        marker=mk, ms=8, capsize=3, ls="none", label=label)
        ax.set_yscale("log")
        ax.axhline(0.1, color="gray", ls=":", lw=1)
        ax.set_xlabel("passes over X")
        ax.set_title(f"{name} (r = {summary['scenarios'][name]['r'][0]}, {summary['scenarios'][name]['n_seeds']} seeds)",
                     fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel(f"median dRes vs svd [dB] (floored at {FLOOR_DB:g}; bars: min-max)")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Residual jammer excess over the exact SVD vs passes over X (dotted: 0.1 dB)", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    paths = savefig(fig, "fig_p2_02a")
    plt.close(fig)
    return paths


def plot_detection(summary: dict) -> list[Path]:
    names = list(summary["scenarios"])
    labels = [c[0] for c in CELLS]
    fig, ax = plt.subplots(figsize=(13, 4.4))
    w = 0.8 / len(labels)
    for i, name in enumerate(names):
        meth = summary["scenarios"][name]["methods"]
        for j, label in enumerate(labels):
            if label not in meth:
                continue
            fam = label.split("_")[0]
            x = i + (j - (len(labels) - 1) / 2) * w
            ax.bar(x, meth[label]["detection_rate"], width=w * 0.9, color=COLORS[fam])
            ax.text(x, -0.02, label.replace("_", " "), rotation=90, ha="center", va="top", fontsize=7)
        for ref, ls in (("svd", "--"), ("U_true", ":")):
            ax.hlines(meth[ref]["detection_rate"], i - 0.45, i + 0.45, color=COLORS[ref], ls=ls, lw=1.6,
                      label=f"{ref} rate" if i == 0 else None)
    ax.set_xticks(range(len(names)), [f"\n\n\n\n\n{n}" for n in names])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("GPS detection rate over seeds")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(alpha=0.25, lw=0.6, axis="y")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle("Detection after projection, per method (r = estimate_rank)", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    paths = savefig(fig, "fig_p2_02b")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p2_02_accuracy", lambda: compute(args.seeds), args.replot)
    summary = summarize(data)
    summary["per_direction_rsvd_q2_seed0"] = per_direction()
    paths = plot_dres(data, summary) + plot_detection(summary)     # figures first: their footer stamps a clean tree
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p2_02_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
