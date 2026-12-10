"""p2_01 check: the five methods on the default scenario, seed 0, r = estimate_rank(X).

Run from the repo root: python -m analysis.part2_methods_check [--replot]
Prints one row per method (plus U_true) and writes analysis/results/p2_01_summary.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                   # single thread, before numpy is imported

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from analysis.common import RESULTS, cache, parse_args, run, svals  # noqa: E402
from analysis.methods import METHODS, find_U, project  # noqa: E402
from analysis.part1_rank_rule import estimate_rank  # noqa: E402
from sim import default_config, metrics  # noqa: E402
from sim.provenance import stamp  # noqa: E402

ROWS = ("U_true", *METHODS)
SEED = 0


def compute() -> dict:
    cfg = default_config()
    out = run(cfg, SEED)
    X, XJ, XG = out["X"], out["XJ"], out["XG"]
    s = svals(X)
    r = estimate_rank(X, cfg, s=s)
    g = cfg.gps[0]
    cd = out["meta"]["code_delay"][g.prn]
    Us = {"U_true": (out["meta"]["U_true"], {"passes": np.nan, "matvecs": None, "time_s": np.nan})}
    for m in METHODS:
        Us[m] = find_U(X, r, m)
    U_svd = Us["svd"][0]
    cols = {k: [] for k in ("angle_rad", "residual_db", "gps_loss_db", "detected", "peak_ratio", "passes",
                            "matvecs", "time_s", "rank")}
    for name in ROWS:
        U, info = Us[name]
        Y0 = project(U, X)[0]
        d = metrics.detect(Y0, g.prn, cfg.fs, g.doppler_hz, cd)
        same_r = U.shape[1] == r
        cols["angle_rad"].append(metrics.max_angle(U, U_svd) if same_r else np.nan)
        cols["residual_db"].append(metrics.residual_jnr_db(XJ, U))
        cols["gps_loss_db"].append(metrics.gps_loss_db(XG, U))
        cols["detected"].append(d["detected"])
        cols["peak_ratio"].append(d["peak_ratio"])
        cols["passes"].append(info["passes"])
        cols["matvecs"].append(-1 if info["matvecs"] is None else info["matvecs"])
        cols["time_s"].append(info["time_s"])
        cols["rank"].append(U.shape[1])
    return {**{k: np.array(v, dtype=float) for k, v in cols.items()}, "s": s, "r": np.array(r),
            "r_true": np.array(out["meta"]["r_true"]), "N": np.array(X.shape[0]), "K": np.array(X.shape[1])}


def predictions(d: dict) -> dict:
    """The p2_01 table, plus two sharper predictions computed from this run's singular values."""
    s, r, eps = d["s"], int(d["r"]), np.finfo(np.float64).eps
    kappa = s[0] / s[-1]
    return {
        "kappa": float(kappa),
        "evd_angle_rad_spec": float(eps * kappa ** 2),
        "evd_angle_rad_gap": float(eps * s[0] ** 2 / (s[r - 1] ** 2 - s[r] ** 2)),
        "rsvd_err_factor_q2_p10": float((s[r + 10] / s[r - 1]) ** 5),
        "table": {"svd": "angle 0; residual ~ -25.1 dB", "evd": "angle ~1e-8 rad; residual = svd to 0.01 dB",
                  "rsvd": "angle ~0.1 rad (a few deg); residual 0.5-1.5 dB worse than svd",
                  "krylov": "angle well below rsvd; residual within 0.3 dB of svd",
                  "rrqr": "angle > 10 deg; residual many dB worse, maybe above 0"},
    }


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    d = cache("p2_01_methods_check", compute, args.replot)
    print(f"N = {int(d['N'])}, K = {int(d['K'])}, r = estimate_rank(X) = {int(d['r'])}, r_true = {int(d['r_true'])}")
    print(f"{'row':8s} {'angle to svd':>14s} {'residual dB':>12s} {'GPS loss dB':>12s} {'detect':>7s} "
          f"{'peak':>7s} {'passes':>7s} {'matvecs':>8s} {'time s':>9s}")
    rows = {}
    for i, name in enumerate(ROWS):
        a = d["angle_rad"][i]
        mv = int(d["matvecs"][i])
        rows[name] = {"angle_rad": float(a), "angle_deg": float(np.degrees(a)), "residual_db": float(d["residual_db"][i]),
                      "gps_loss_db": float(d["gps_loss_db"][i]), "detected": bool(d["detected"][i]),
                      "peak_ratio": float(d["peak_ratio"][i]),
                      "passes": None if np.isnan(d["passes"][i]) else int(d["passes"][i]),
                      "matvecs": None if mv < 0 else mv,
                      "time_s": None if np.isnan(d["time_s"][i]) else float(d["time_s"][i]), "rank": int(d["rank"][i])}
        rw = rows[name]
        t = "" if rw["time_s"] is None else f"{rw['time_s']:.4f}"
        print(f"{name:8s} {a:9.2e} rad {rw['residual_db']:12.2f} {rw['gps_loss_db']:12.3f} {str(rw['detected']):>7s} "
              f"{rw['peak_ratio']:7.1f} {str(rw['passes']):>7s} {str(rw['matvecs']):>8s} {t:>9s}")
    summary = {"scenario": "default", "seed": SEED, "N": int(d["N"]), "K": int(d["K"]), "r": int(d["r"]),
               "r_true": int(d["r_true"]), "threads": 1, "rows": rows, "predictions": predictions(d),
               "provenance": stamp()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p2_01_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
