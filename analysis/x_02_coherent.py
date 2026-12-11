"""x_02: correlated (coherent) jammers. Run from the repo root: python -m analysis.x_02_coherent [--replot]

Scenarios (analysis.extra_coherent; default array M = 8, L = 16, K = 4000 and default GPS; 20 seeds each, seed = 0..19
shared across scenarios, so noise and GPS are paired):
C1 wideband pair 30 / -40 deg, 60 dB, 1 MHz: incoherent, coherent (group 1), single jammer at -40 deg.
C2 partial correlation: A (30 deg, group 1), B_c (-40 deg, group 1, 60 + 10 log10 rho^2), B_i (-40 deg, 60 + 10 log10
   (1 - rho^2)); 1 - rho^2 in {1, 1e-1, ..., 1e-10, 0}. Emulation check on seed 0: |corr(B stream, A stream)| vs rho.
C3 narrowband tones 30 / -40 deg, 60 dB, 0.2 MHz and 0.2 MHz + df, df in {0, 0.01, 0.1, 1, 10, 1000} Hz.
C4 coherent wideband pair, A at -40 deg, B at -40 + sep, sep in {5, 20, 70} deg.
Per scenario and seed: r_true (sim), find_U_ranked svd and evd (rank = estimate_rank on their singular values),
residual_jnr_db(XJ, U), gps_loss_db(XG, U), detection on row 0 of the projected X (sim.metrics.detect at the true
code delay). Spectra (dB over the MP edge, unit noise) for C1, seed 0.
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.common import RESULTS, cache, mp_edge, parse_args, predicted_spikes, run, savefig, svals  # noqa: E402
from analysis.extra_coherent import (array_gain, c1_jammers, c4_jammers, config, height_db, kept_count,  # noqa: E402
                                     measured_corr, narrow_jammers, orth_fraction, partial_jammers, tone_corr,
                                     wide)
from analysis.methods import find_U_ranked, project  # noqa: E402
from analysis.part3_paired import wilson_ci  # noqa: E402
from analysis.part3_rank import rule_margin  # noqa: E402
from sim import metrics  # noqa: E402
from sim.array import delays  # noqa: E402
from sim.provenance import stamp  # noqa: E402

SEEDS = 20
C1 = ("incoherent", "coherent", "single")
C2_X = (1.0,) + tuple(10.0 ** -k for k in range(1, 11)) + (0.0,)
C3_DF = (0.0, 0.01, 0.1, 1.0, 10.0, 1000.0)
C4_SEP = (5.0, 20.0, 70.0)
METHODS = ("svd", "evd")
COL = {"svd": "#378ADD", "evd": "#D4537E", "r_true": "#888780", "pred": "#1D9E75"}


def scenarios() -> dict:
    s = {f"C1_{v}": config(c1_jammers(v)) for v in C1}
    s.update({f"C2_{x:g}": config(partial_jammers(x)) for x in C2_X})
    s.update({f"C3_{df:g}": config(narrow_jammers(df)) for df in C3_DF})
    s.update({f"C4_{sep:g}": config(c4_jammers(sep)) for sep in C4_SEP})
    return s


def compute() -> dict:
    data = {}
    for name, cfg in scenarios().items():
        g = cfg.gps[0]
        rows = {"r_true": []}
        for m in METHODS:
            rows.update({f"{m}__{k}": [] for k in ("r", "res", "loss", "det")})
        for seed in range(SEEDS):
            out = run(cfg, seed)
            X, XJ, XG, cd = out["X"], out["XJ"], out["XG"], out["meta"]["code_delay"]
            rows["r_true"].append(out["meta"]["r_true"])
            for m in METHODS:
                r, U, _ = find_U_ranked(X, m, cfg_like=cfg)
                rows[f"{m}__r"].append(r)
                rows[f"{m}__res"].append(metrics.residual_jnr_db(XJ, U))
                rows[f"{m}__loss"].append(metrics.gps_loss_db(XG, U))
                rows[f"{m}__det"].append(metrics.detect(project(U, X)[0], g.prn, cfg.fs, g.doppler_hz, cd[g.prn])["detected"])
            if seed == 0 and name.startswith("C1_"):
                data[f"{name}__svals"] = svals(X)
            del out, X, XJ, XG
        for k, a in rows.items():
            data[f"{name}__{k}"] = np.array(a, float)
        print(f"  {name}: r svd {np.median(rows['svd__r']):.0f} evd {np.median(rows['evd__r']):.0f} "
              f"r_true {np.median(rows['r_true']):.0f}; det svd {np.mean(rows['svd__det']):.2f} "
              f"evd {np.mean(rows['evd__det']):.2f}; res {np.median(rows['svd__res']):.1f} dB", flush=True)
    data["C2_corr"] = np.array([measured_corr(config(partial_jammers(x)), 0, {1, 2}) for x in C2_X])   # seed 0
    print("  C2 corr check: " + ", ".join(f"{x:g}: {c:.4f}" for x, c in zip(C2_X, data["C2_corr"])), flush=True)
    return data


# ---------- predictions (Part 1 formula; no data) ----------

def predictions() -> dict:
    base = config([wide(-40.0)])
    N, K = base.M * base.L, base.K
    beta = N / K
    m_db, _ = rule_margin(N, base)
    ell = np.array(predicted_spikes(base, include_gps=False))
    c2 = {f"{x:g}": {"rank": 10 + kept_count(ell * x, beta, m_db), "r_true": 10 + int(np.sum(ell * x > 1)),
                     "Bi_heights_db": [float(h) for h in height_db(ell[:10] * x, beta)]} for x in C2_X}
    for x in C2_X:      # post-hoc (after the run): only the part of a(-40) orthogonal to the A + B_c source spikes
        f = orth_fraction(base, -40.0, [(30.0, 1.0), (-40.0, np.sqrt(1 - x))])
        c2[f"{x:g}"].update({"posthoc_orth_fraction": f, "posthoc_rank": 10 + kept_count(ell * x * f, beta, m_db),
                             "posthoc_r_true": 10 + int(np.sum(ell * x * f > 1))})
    c = abs(np.vdot(*[np.exp(-2j * np.pi * base.fc * delays(base.M, base.fc, a)) for a in (30.0, -40.0)])) / base.M
    c3 = {}
    for df in C3_DF:
        rho = tone_corr(df, K, base.fs)
        l2 = base.M * base.L * 1e6 * (1 - rho) * (1 - c ** 2)
        c3[f"{df:g}"] = {"one_minus_rho": 1 - rho, "ell2": l2, "height2_db": float(height_db(l2, beta)),
                         "rank": 1 + int(kept_count([l2], beta, m_db)), "r_true": 1 + int(l2 > 1)}
    return {"m_db": m_db, "beta": beta, "ell_single": ell[:11].tolist(), "steer_corr": float(c),
            "C1": {"incoherent": 20, "coherent": 10, "single": 10, "coherent_gain": array_gain(base, 30.0, -40.0)},
            "C2": c2, "C3": c3,
            "C4": {f"{s:g}": {"rank": 10, "gain": array_gain(base, -40.0, -40.0 + s)} for s in C4_SEP}}


# ---------- summary ----------

def summarize(data) -> dict:
    out = {"seeds": SEEDS, "predictions": predictions(), "scenarios": {}}
    for name in scenarios():
        d = {"r_true_median": float(np.median(data[f"{name}__r_true"]))}
        for m in METHODS:
            r, det = data[f"{name}__{m}__r"], data[f"{name}__{m}__det"]
            k = int(det.sum())
            d[m] = {"rank_median": float(np.median(r)), "rank_min": float(r.min()), "rank_max": float(r.max()),
                    "frac_rank_eq_r_true": float(np.mean(r == data[f"{name}__r_true"])),
                    "detection": k / SEEDS, "detection_ci": list(wilson_ci(k, SEEDS)),
                    "residual_db_median": float(np.median(data[f"{name}__{m}__res"])),
                    "gps_loss_db_median": float(np.median(data[f"{name}__{m}__loss"]))}
        d["svd_evd_same_detection"] = float(np.mean(data[f"{name}__svd__det"] == data[f"{name}__evd__det"]))
        d["svd_evd_same_rank"] = float(np.mean(data[f"{name}__svd__r"] == data[f"{name}__evd__r"]))
        out["scenarios"][name] = d
    beta = out["predictions"]["beta"]
    out["C1_spectra_db_over_edge_seed0"] = {
        v: (20 * np.log10(data[f"C1_{v}__svals"][:24] / (np.sqrt(4000) * mp_edge(beta)))).round(3).tolist() for v in C1}
    out["C2_corr_check_seed0"] = {f"{x:g}": {"rho": float(np.sqrt(1 - x)), "measured": float(c)}
                                  for x, c in zip(C2_X, data["C2_corr"])}
    return out


# ---------- figures ----------

def _xpos_c2(x):
    return -12.0 if x == 0 else np.log10(x)


def _rank_det(ax_r, ax_d, s, names, xs, title_x):
    sc = s["scenarios"]
    for m in METHODS:
        med = [sc[n][m]["rank_median"] for n in names]
        lo = [sc[n][m]["rank_min"] for n in names]
        hi = [sc[n][m]["rank_max"] for n in names]
        off = -0.08 if m == "svd" else 0.08
        ax_r.errorbar(np.array(xs) + off, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], color=COL[m],
                      marker="o" if m == "svd" else "s", ms=7, lw=2, capsize=3, label=f"estimate_rank ({m}), median [min, max]")
        det = [sc[n][m]["detection"] for n in names]
        ci = np.array([sc[n][m]["detection_ci"] for n in names])
        ax_d.errorbar(np.array(xs) + off, det, yerr=[np.subtract(det, ci[:, 0]), np.subtract(ci[:, 1], det)],
                      color=COL[m], marker="o" if m == "svd" else "s", ms=7, lw=2, capsize=3, label=f"{m}, Wilson 95% CI")
    ax_r.plot(xs, [sc[n]["r_true_median"] for n in names], color=COL["r_true"], ls=":", marker="x", ms=8, lw=1.5,
              label="r_true (median)")
    ax_r.set_ylabel("rank")
    ax_d.set_ylabel("GPS detection rate")
    ax_d.set_ylim(0, 1.05)
    ax_d.set_xlabel(title_x)
    for ax in (ax_r, ax_d):
        ax.grid(alpha=0.25)


def plot_partial(s) -> list[Path]:
    fig, (ax_r, ax_d, ax_h) = plt.subplots(3, 1, figsize=(7.6, 9.6), sharex=True)
    names = [f"C2_{x:g}" for x in C2_X]
    xs = [_xpos_c2(x) for x in C2_X]
    _rank_det(ax_r, ax_d, s, names, xs, "1 - rho^2 (uncorrelated fraction of jammer B's power)")
    p = s["predictions"]["C2"]
    ax_r.plot(xs, [p[f"{x:g}"]["rank"] for x in C2_X], color=COL["pred"], lw=2, drawstyle="steps-mid",
              label="predicted before the run (Part 1 spikes, margin)")
    ax_r.plot(xs, [p[f"{x:g}"]["posthoc_rank"] for x in C2_X], color="black", lw=1.2, ls="--", drawstyle="steps-mid",
              label="post-hoc: B_i spikes x orthogonal fraction (~0.44)")
    ax_r.legend(fontsize=8, frameon=False, loc="upper left")
    ax_d.legend(fontsize=8, frameon=False, loc="lower left")
    hts = np.array([p[f"{x:g}"]["Bi_heights_db"] for x in C2_X])
    for k in range(hts.shape[1]):
        ax_h.plot(xs, hts[:, k], color="#378ADD", lw=1.2, alpha=0.35 + 0.065 * k)
    ax_h.axhline(s["predictions"]["m_db"], color="black", ls="--", lw=1)
    ax_h.text(-11.8, s["predictions"]["m_db"] + 1, f"rule margin {s['predictions']['m_db']:.2f} dB", fontsize=8)
    ax_h.set_yscale("symlog", linthresh=10)
    ax_h.set_ylabel("predicted B_i spike height\nabove MP edge (dB)")
    ax_h.set_xticks(xs)
    ax_h.set_xticklabels(["1" if x == 1 else ("0" if x == 0 else f"1e{int(np.log10(x))}") for x in C2_X], fontsize=8)
    ax_h.set_xlabel("1 - rho^2")
    ax_h.grid(alpha=0.25)
    fig.suptitle("C2 partial correlation, wideband pair 30 / -40 deg, 60 dB, 20 seeds", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    paths = savefig(fig, "x_02_partial")
    plt.close(fig)
    return paths


def plot_narrow(s) -> list[Path]:
    fig, (ax_r, ax_d) = plt.subplots(2, 1, figsize=(7.2, 6.8), sharex=True)
    names = [f"C3_{df:g}" for df in C3_DF]
    xs = [-3.0 if df == 0 else np.log10(df) for df in C3_DF]
    _rank_det(ax_r, ax_d, s, names, xs, "tone separation df (Hz)")
    p = s["predictions"]["C3"]
    ax_r.plot(xs, [p[f"{df:g}"]["rank"] for df in C3_DF], color=COL["pred"], lw=2, drawstyle="steps-mid",
              label="predicted (ell_2 = M L JNR (1 - |rho|) vs margin)")
    ax_r.set_ylim(0.5, 2.5)
    ax_r.set_yticks([1, 2])
    ax_r.legend(fontsize=8, frameon=False, loc="lower right")
    ax_d.legend(fontsize=8, frameon=False, loc="lower right")
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels([("0" if df == 0 else f"{df:g}") for df in C3_DF])
    fig.suptitle("C3 narrowband tones 30 / -40 deg, 60 dB, 0.2 MHz and 0.2 MHz + df, 20 seeds", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    paths = savefig(fig, "x_02_narrow")
    plt.close(fig)
    return paths


def plot_spectra(s) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sty = {"incoherent": ("#378ADD", "o"), "coherent": ("#D4537E", "s"), "single": ("#888780", "D")}
    for v in C1:
        y = np.array(s["C1_spectra_db_over_edge_seed0"][v])
        ax.plot(np.arange(1, y.size + 1), y, color=sty[v][0], marker=sty[v][1], ms=6, lw=1.5,
                label=f"{v} (rank {s['scenarios'][f'C1_{v}']['svd']['rank_median']:.0f})")
    ax.axhline(s["predictions"]["m_db"], color="black", ls="--", lw=1)
    ax.text(18, s["predictions"]["m_db"] + 2, f"rule margin {s['predictions']['m_db']:.2f} dB", fontsize=8)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("singular value index")
    ax.set_ylabel("dB above MP edge (unit noise)")
    ax.set_title("C1 wideband pair 30 / -40 deg, 60 dB, seed 0", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    paths = savefig(fig, "x_02_spectra")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("x_02_coherent", compute, args.replot)
    summary = summarize(data)
    paths = plot_spectra(summary) + plot_partial(summary) + plot_narrow(summary)
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "x_02_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
