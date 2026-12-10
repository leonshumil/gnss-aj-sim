"""p2_03: stability of the find_U methods vs JNR and precision (criterion: STABILITY).

Run from the repo root: python -m analysis.part2_stability [--seeds 20 | --quick] [--replot]

Definitions (all evaluated in float64 against the ORIGINAL complex128 X, whatever dtype the method ran in):
- Backward error eta(U). Orthonormalize U in float64 first. U spans an exact r-dim left singular subspace of X + dX
  iff the cross block (I - UU^H) X X^H U vanishes; the smallest such dX is dX = -(I - UU^H) X W W^H, W = orth(X^H U):
      eta = ||X W - U (U^H X W)||_2 / ||X||_2.
- Forward error: largest principal angle between U (upcast) and U_ref = top-r left singular vectors of the complex128 X
  from LAPACK gesdd directly (np.linalg.svd), a different route from find_U's TSQR "svd", so svd's own angle is a
  real comparison of two stable algorithms rather than 0 by construction.
- Orthogonality loss: ||U^H U - I||_2 of U as returned (exact upcast to complex128 before the product).
- kappa_r = s_1 / s_r (strongest over weakest kept); s_1, s_r, s_{r+1} are logged too.

JNR sweep: every Jammer.jnr_db of default_config() is shifted by the same offset so the strongest jammer runs
40, 50, ..., 140 dB (default: both at 60 dB). Above ~80 dB the scenario is non-physical (shaded in the figures).
r = estimate_rank(X, cfg) on the complex128 X, shared by both dtypes and every method; r_true is logged.

Methods: svd, evd, rsvd (p=10, q=4), krylov (p=10, q=2), krylov half_qr. Each runs on X (complex128) and on
X.astype(complex64); for complex64 also svd in complex128 of the rounded X ("svd_rounded": data rounding only).
Projection in the method's dtype, one pass and a second pass. Graded:
  res_sub_db  : sim.metrics.residual_jnr_db(XJ, U) - subspace quality, exact arithmetic;
  res1/res2_db: power per entry of Y_k - P^k (XG + XW), P from U in float64: jammer left in the projected data,
                including data rounding and the rounding of the projection itself (k = 1, 2 passes);
  det1/det2   : sim.metrics.detect on row 0 of Y_1 / Y_2.
BBP floor: max_angle(svd U, U_true) where r == r_true; algorithm error matters only above it.
Rank in complex64 (p2_04b): r of find_U_ranked(X.astype(complex64), evd / svd) vs estimate_rank on complex128 X.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                   # single thread, before numpy is imported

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

from analysis.common import RESULTS, cache, parse_args, run, savefig, svals  # noqa: E402
from analysis.methods import find_U, find_U_ranked, project  # noqa: E402
from analysis.part1_rank_rule import estimate_rank  # noqa: E402
from sim import default_config, metrics  # noqa: E402
from sim.provenance import stamp  # noqa: E402

JNRS = tuple(range(40, 141, 10))                           # strongest jammer, dB
PHYSICAL_MAX_DB = 80
EPS = {"c128": float(np.finfo(np.float64).eps / 2), "c64": float(np.finfo(np.float32).eps / 2)}
DTYPES = {"c128": np.complex128, "c64": np.complex64}
P = 10
CELLS = (("svd", "svd", {}), ("evd", "evd", {}), ("rsvd_q4", "rsvd", {"p": P, "q": 4}),
         ("krylov_q2", "krylov", {"p": P, "q": 2}), ("krylov_q2_hqr", "krylov", {"p": P, "q": 2, "half_qr": True}))
LABELS = {"c128": [c[0] for c in CELLS], "c64": [c[0] for c in CELLS] + ["svd_rounded"]}
FIELDS = ("eta", "angle", "orth", "res_sub_db", "res1_db", "res2_db", "det1", "det2")
GLOBAL = ("r", "r_true", "s1", "sr", "sr1", "bbp_angle", "r_evd64", "r_svd64")   # r_*64: find_U_ranked on complex64
SAT_ANGLE = 0.1                                            # rad: fit slopes only below this (unsaturated)
COLORS = {"svd": "#222222", "evd": "#888780", "rsvd_q4": "#378ADD", "krylov_q2": "#1D9E75",
          "krylov_q2_hqr": "#BA7517", "svd_rounded": "#D4537E"}


def config_at(jnr_max_db: float):
    """default_config with every jammer's jnr_db shifted so the strongest is jnr_max_db."""
    cfg = default_config()
    off = jnr_max_db - max(j.jnr_db for j in cfg.jammers)
    return replace(cfg, jammers=[replace(j, jnr_db=j.jnr_db + off) for j in cfg.jammers])


def eta(U: np.ndarray, X: np.ndarray, s1: float | None = None) -> float:
    """Backward error of span(U) as a top-r left singular subspace of X (float64, X complex128)."""
    U64, _ = np.linalg.qr(U.astype(np.complex128))
    W, _ = np.linalg.qr(X.conj().T @ U64)
    XW = X @ W
    s1 = np.linalg.norm(X, 2) if s1 is None else s1
    return float(np.linalg.norm(XW - U64 @ (U64.conj().T @ XW), 2) / s1)


def orth_loss(U: np.ndarray) -> float:
    U64 = U.astype(np.complex128)
    return float(np.linalg.norm(U64.conj().T @ U64 - np.eye(U.shape[1]), 2))


def u_ref(X: np.ndarray, r: int) -> np.ndarray:
    """Top-r left singular vectors of complex128 X by LAPACK gesdd on X itself (not find_U's TSQR route)."""
    return np.linalg.svd(X, full_matrices=False)[0][:, :r]


def _applied_res_db(Y: np.ndarray, U: np.ndarray, S: np.ndarray, k: int) -> float:
    """Power per entry of Y - P^k S in float64, P = I - U U^H with U upcast (not re-orthonormalized)."""
    U64 = U.astype(np.complex128)
    for _ in range(k):
        S = project(U64, S)
    return float(10 * np.log10(np.linalg.norm(Y.astype(np.complex128) - S) ** 2 / Y.size))


def grade(U, Xd, X, XJ, S_gw, s1, Uref, g, fs, cd) -> dict:
    Y1 = project(U, Xd)
    Y2 = project(U, Y1)
    d1 = metrics.detect(Y1[0], g.prn, fs, g.doppler_hz, cd)
    d2 = metrics.detect(Y2[0], g.prn, fs, g.doppler_hz, cd)
    return {"eta": eta(U, X, s1), "angle": metrics.max_angle(U.astype(np.complex128), Uref), "orth": orth_loss(U),
            "res_sub_db": metrics.residual_jnr_db(XJ, U.astype(np.complex128)),
            "res1_db": _applied_res_db(Y1, U, S_gw, 1), "res2_db": _applied_res_db(Y2, U, S_gw, 2),
            "det1": float(d1["detected"]), "det2": float(d2["detected"])}


def run_seed(cfg, seed: int) -> dict:
    out = run(cfg, seed)
    X, XJ = out["X"], out["XJ"]
    S_gw = out["XG"] + out["XW"]
    g = cfg.gps[0]
    cd = out["meta"]["code_delay"][g.prn]
    r = estimate_rank(X, cfg)
    s = svals(X)
    Uref = u_ref(X, r)
    res = {"r": r, "r_true": int(out["meta"]["r_true"]), "s1": s[0], "sr": s[r - 1], "sr1": s[r]}
    for dt, dtype in DTYPES.items():
        Xd = X.astype(dtype)
        for label, method, opts in CELLS:
            o = {**opts, "seed": seed} if method in ("rsvd", "krylov") else opts
            try:
                U = find_U(Xd, r, method, **o)[0]
            except ValueError:
                continue
            res[(dt, label)] = grade(U, Xd, X, XJ, S_gw, s[0], Uref, g, cfg.fs, cd)
            if label == "svd" and dt == "c128":
                U_svd = U
        if dt == "c64":
            Xr = Xd.astype(np.complex128)
            res[(dt, "svd_rounded")] = grade(find_U(Xr, r, "svd")[0], Xr, X, XJ, S_gw, s[0], Uref, g, cfg.fs, cd)
            res["r_evd64"] = find_U_ranked(Xd, "evd", cfg_like=cfg)[0]     # rank from one complex64 eigh
            res["r_svd64"] = find_U_ranked(Xd, "svd", cfg_like=cfg)[0]     # rank from one complex64 TSQR
    res["bbp_angle"] = metrics.max_angle(U_svd, out["meta"]["U_true"]) if r == res["r_true"] else np.nan
    return res


def compute(n_seeds: int, jnrs=JNRS) -> dict:
    nj = len(jnrs)
    data = {"jnr": np.array(jnrs, float)}
    for k in GLOBAL:
        data[k] = np.full((nj, n_seeds), np.nan)
    for dt, labels in LABELS.items():
        for label in labels:
            for f in FIELDS:
                data[f"{dt}__{label}__{f}"] = np.full((nj, n_seeds), np.nan)
    for i, jnr in enumerate(jnrs):
        cfg = config_at(jnr)
        for seed in range(n_seeds):
            res = run_seed(cfg, seed)
            for k in GLOBAL:
                data[k][i, seed] = res[k]
            for dt, labels in LABELS.items():
                for label in labels:
                    if (dt, label) in res:
                        for f in FIELDS:
                            data[f"{dt}__{label}__{f}"][i, seed] = res[(dt, label)][f]
        print(f"  JNR {jnr} dB: r = {sorted(set(data['r'][i].astype(int)))}, "
              f"r_true = {sorted(set(data['r_true'][i].astype(int)))}", flush=True)
    return data


def _med(v):
    v = v[~np.isnan(v)]
    return float(np.median(v)) if len(v) else None


def _min(v):
    v = v[~np.isnan(v)]
    return float(np.min(v)) if len(v) else None


def _max(v):
    v = v[~np.isnan(v)]
    return float(np.max(v)) if len(v) else None


def _rowstat(fn, v: np.ndarray) -> np.ndarray:
    """fn over seeds per JNR row; NaN for an all-NaN row (no warning)."""
    return np.array([fn(row) if np.any(~np.isnan(row)) else np.nan for row in v])


def kappa(data: dict) -> np.ndarray:
    return data["s1"] / data["sr"]


def slope(data: dict, key: str, field: str) -> dict | None:
    """Least-squares slope of log10(median field) vs log10(median kappa_r), over the JNRs where the method ran and
    its median angle is below SAT_ANGLE (unsaturated)."""
    k = np.median(kappa(data), axis=1)
    v = _rowstat(np.nanmedian, data[f"{key}__{field}"])
    a = _rowstat(np.nanmedian, data[f"{key}__angle"])
    ok = ~np.isnan(v) & (v > 0) & (a < SAT_ANGLE)
    if ok.sum() < 2:
        return None
    s, c = np.polyfit(np.log10(k[ok]), np.log10(v[ok]), 1)
    return {"slope": round(float(s), 3), "log10_coef": round(float(c), 3), "n_points": int(ok.sum()),
            "jnr_db": [int(x) for x in data["jnr"][ok]]}


def summarize(data: dict) -> dict:
    jnrs = [int(x) for x in data["jnr"]]
    K = default_config().K
    k = kappa(data)
    per_jnr = []
    for i, jnr in enumerate(jnrs):
        row = {"jnr_db": jnr, "physical": jnr <= PHYSICAL_MAX_DB,
               "r": sorted(int(x) for x in set(data["r"][i])), "r_true": sorted(int(x) for x in set(data["r_true"][i])),
               "r_equals_r_true": int(np.sum(data["r"][i] == data["r_true"][i])),
               "kappa_r_median": _med(k[i]),
               "s1_db": _med(20 * np.log10(data["s1"][i] / np.sqrt(K))),
               "sr_db": _med(20 * np.log10(data["sr"][i] / np.sqrt(K))),
               "sr1_db": _med(20 * np.log10(data["sr1"][i] / np.sqrt(K))),
               "bbp_angle_rad_median": _med(data["bbp_angle"][i]),
               "rank_c64_find_U_ranked": {m: {"frac_equal_estimate_rank": float(np.mean(data[f"r_{m}64"][i] == data["r"][i])),
                                              "median": _med(data[f"r_{m}64"][i]), "min": _min(data[f"r_{m}64"][i]),
                                              "max": _max(data[f"r_{m}64"][i])} for m in ("evd", "svd")},
               "methods": {}}
        for dt, labels in LABELS.items():
            for label in labels:
                p = f"{dt}__{label}__"
                if np.all(np.isnan(data[p + "eta"][i])):
                    continue
                row["methods"][f"{dt}/{label}"] = {
                    **{f"{f}_median": _med(data[p + f][i]) for f in ("eta", "angle", "orth")},
                    **{f"{f}_max": _max(data[p + f][i]) for f in ("eta", "angle", "orth")},
                    "detection_rate_1pass": float(np.nanmean(data[p + "det1"][i])),
                    "detection_rate_2pass": float(np.nanmean(data[p + "det2"][i])),
                    "res_sub_db_median": _med(data[p + "res_sub_db"][i]),
                    "res1_db_median": _med(data[p + "res1_db"][i]), "res2_db_median": _med(data[p + "res2_db"][i]),
                }
        per_jnr.append(row)
    slopes = {f"{dt}/{label}": {f: slope(data, f"{dt}__{label}", f) for f in ("eta", "angle")}
              for dt, labels in LABELS.items() for label in labels}
    bbp = _med(data["bbp_angle"][jnrs.index(60)]) if 60 in jnrs else _med(data["bbp_angle"].ravel())
    return {"jnr_field": "Jammer.jnr_db (all jammers shifted by the same offset; strongest = jnr_db)",
            "n_seeds": int(data["r"].shape[1]), "eps": EPS, "bbp_floor_rad": bbp,
            "slope_rule": f"fit log10(median) vs log10(median kappa_r) over JNRs with median angle < {SAT_ANGLE} rad",
            "slopes": slopes, "per_jnr": per_jnr}


def _style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axvspan(PHYSICAL_MAX_DB + 5, 145, color="#f1efe8", zorder=0)
    ax.text(PHYSICAL_MAX_DB + 7, 0.98, "non-physical JNR", transform=ax.get_xaxis_transform(), fontsize=8,
            color="#5f5e5a", va="top")
    ax.set_xlim(35, 145)
    ax.set_xlabel("strongest jammer JNR [dB]")


def _lines(ax, data, dt, field):
    x = data["jnr"]
    for label in LABELS[dt]:
        v = data[f"{dt}__{label}__{field}"]
        if np.all(np.isnan(v)):
            continue
        med = _rowstat(np.nanmedian, v)
        mx = _rowstat(np.nanmax, v)
        ax.plot(x, med, color=COLORS[label], marker="o", ms=4, lw=2, label=label.replace("_", " "))
        ax.plot(x, mx, color=COLORS[label], lw=0.8, ls=":")


def plot_metric(data: dict, summary: dict, field: str, name: str, ylabel: str, guides) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), sharey=True)
    k = np.median(kappa(data), axis=1)
    for ax, dt in zip(axes, ("c128", "c64")):
        e = EPS[dt]
        for lab, fn, ls in guides:
            ax.plot(data["jnr"], fn(e, k), color="#b4b2a9", ls=ls, lw=1.2)
            ax.annotate(lab, (data["jnr"][-1], fn(e, k)[-1]), textcoords="offset points", xytext=(3, 0),
                        fontsize=8, color="#5f5e5a", va="center")
        if field == "angle":
            ax.axhline(summary["bbp_floor_rad"], color="#7F77DD", lw=1.4, ls="-.")
            ax.text(37, summary["bbp_floor_rad"] * 1.4, f"BBP floor {np.degrees(summary['bbp_floor_rad']):.1f}°"
                    " (svd vs U_true)", fontsize=8, color="#7F77DD")
        _lines(ax, data, dt, field)
        ax.set_yscale("log")
        ax.set_title(f"complex{dt[1:]} (ε = {e:.1e})", fontsize=10)
        _style(ax)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(f"{name}: median (solid) and max (dotted) over {summary['n_seeds']} seeds; grey guides", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    paths = savefig(fig, f"fig_p2_03{'a' if field == 'eta' else 'b'}")
    plt.close(fig)
    return paths


def plot_detection(data: dict, summary: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), sharey=True)
    x = data["jnr"]
    for ax, dt in zip(axes, ("c128", "c64")):
        for label in LABELS[dt]:
            for f, ls, suffix in (("det2", "-", ""), ("det1", ":", " (1 pass)")):
                v = data[f"{dt}__{label}__{f}"]
                if np.all(np.isnan(v)) or (dt == "c128" and f == "det1"):
                    continue
                ax.plot(x, np.nanmean(v, axis=1), color=COLORS[label], ls=ls, marker="o" if ls == "-" else None,
                        ms=4, lw=2 if ls == "-" else 1.2, label=label.replace("_", " ") + suffix)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"complex{dt[1:]}" + (" (solid: 2 passes, dotted: 1 pass)" if dt == "c64" else " (2 passes; all 5 methods overlap)"),
                     fontsize=10)
        _style(ax)
    axes[0].set_ylabel("GPS detection rate over seeds")
    axes[1].legend(fontsize=7, frameon=False, loc="lower left", ncol=2)
    fig.suptitle("Detection after projection vs JNR (r = estimate_rank on complex128 X)", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    paths = savefig(fig, "fig_p2_03c")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p2_03_stability", lambda: compute(args.seeds), args.replot)
    summary = summarize(data)
    path = RESULTS / "p2_03_summary.json"
    paths = plot_metric(data, summary, "eta", "Backward error eta", "eta = ||cross block|| / ||X||  (float64)",
                        [("ε", lambda e, k: np.full_like(k, e), "--"), ("ε·κ_r", lambda e, k: e * k, ":")])
    paths += plot_metric(data, summary, "angle", "Angle to U_ref (gesdd, complex128)", "largest principal angle [rad]",
                         [("ε·κ_r", lambda e, k: e * k, "--"), ("ε·κ_r²", lambda e, k: np.minimum(e * k ** 2, 10), ":")])
    paths += plot_detection(data, summary)                  # figures first: their footer stamps a clean tree
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
