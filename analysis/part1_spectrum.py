"""P1-02 fig1_spectrum: singular-value spectrum of X vs Marchenko-Pastur edge and predicted spikes.

Run from the repo root: python -m analysis.part1_spectrum [gap] [--seeds 20 | --quick] [--replot]
(`gap` runs P1-04, see analysis/part1_gaps.py)
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.common import (RESULTS, cache, gps_spikes, mp_edge, parse_args, predicted_count, predicted_sdb,  # noqa: E402
                             predicted_spikes, run, savefig, svals, to_db)
from sim import default_config  # noqa: E402
from sim.provenance import stamp  # noqa: E402
from sim.sketch import COLORS  # noqa: E402

N_SHOW = 40
N_ZOOM = 25
ZOOM_DB = (0.0, 3.0)


def cases() -> dict:
    """Narrowband only (J1), wideband only (J2), default (J1 + J2); GPS kept as in the default scenario."""
    base = default_config()
    j1 = next(j for j in base.jammers if j.kind == "narrow")
    j2 = next(j for j in base.jammers if j.kind != "narrow")
    return {"narrow": replace(base, jammers=[j1]), "wide": replace(base, jammers=[j2]), "default": base}


def compute(n_seeds: int) -> dict:
    """Per case: singular values (seeds x N) with GPS on and off, and r_true per seed."""
    data = {}
    for name, cfg in cases().items():
        for tag, c in (("", cfg), ("_nogps", replace(cfg, gps=[]))):
            sv, rt = [], []
            for seed in range(n_seeds):
                out = run(c, seed)
                sv.append(svals(out["X"]))
                rt.append(out["meta"]["r_true"])
            data[f"sv_{name}{tag}"], data[f"rtrue_{name}{tag}"] = np.array(sv), np.array(rt)
    return data


def spikes(cfg) -> tuple[np.ndarray, np.ndarray]:
    """Predicted ell (jammers + GPS) sorted descending, and a mask that is True for GPS spikes."""
    jam, gps = predicted_spikes(cfg, include_gps=False), gps_spikes(cfg)
    ells = np.array(jam + gps)
    is_gps = np.r_[np.zeros(len(jam), bool), np.ones(len(gps), bool)]
    order = np.argsort(-ells, kind="stable")
    return ells[order], is_gps[order]


def summarize(data: dict) -> dict:
    """Per case: count above the MP edge (known sigma = 1) with GPS on and off, predicted counts, r_true,
    spike errors in dB (jammer spikes; GPS spikes listed separately: they sit ~0.1 dB above the edge)."""
    summary = {}
    for name, cfg in cases().items():
        sv, rt = data[f"sv_{name}"], data[f"rtrue_{name}"]
        K, beta = cfg.K, cfg.M * cfg.L / cfg.K
        counts = np.sum(sv / np.sqrt(K) > mp_edge(beta), axis=1)
        counts_off = np.sum(data[f"sv_{name}_nogps"] / np.sqrt(K) > mp_edge(beta), axis=1)
        jam = predicted_spikes(cfg, include_gps=False)
        n_jam = predicted_count(jam, beta)
        n_gps = predicted_count(gps_spikes(cfg), beta)
        ells, is_gps = spikes(cfg)
        meas_db = to_db(sv[:, :len(ells)], K)
        vis = predicted_sdb(ells, beta)
        jam_idx = np.flatnonzero(~is_gps & ~np.isnan(vis))
        gps_idx = np.flatnonzero(is_gps & ~np.isnan(vis))
        summary[name] = {
            "n_seeds": int(len(sv)),
            "count_above_edge_mean": float(counts.mean()),
            "count_above_edge_min": int(counts.min()),
            "count_above_edge_max": int(counts.max()),
            "count_above_edge_gps_off_mean": float(counts_off.mean()),
            "count_above_edge_gps_off_min": int(counts_off.min()),
            "count_above_edge_gps_off_max": int(counts_off.max()),
            "predicted_count": n_jam,
            "predicted_count_gps": n_gps,
            "predicted_count_with_gps": predicted_count(ells, beta),
            "r_true": sorted({int(r) for r in rt}),
            "max_abs_err_db_mean": float(np.max(np.abs(meas_db[:, jam_idx].mean(axis=0) - vis[jam_idx]))),
            "max_abs_err_db_any_seed": float(np.max(np.abs(meas_db[:, jam_idx] - vis[jam_idx]))),
            "predicted_db": [round(float(x), 2) for x in vis[jam_idx]],
            "measured_db_mean": [round(float(x), 2) for x in meas_db[:, jam_idx].mean(axis=0)],
            "gps_ell": [round(float(x), 3) for x in ells[gps_idx]],
            "gps_predicted_db": [round(float(x), 2) for x in vis[gps_idx]],
            "gps_measured_db_mean": [round(float(x), 2) for x in meas_db[:, gps_idx].mean(axis=0)],
            "mp_edge_db": round(float(20 * np.log10(mp_edge(beta))), 2),
        }
    return summary


def plot(data: dict, summary: dict) -> list[Path]:
    """Row 1: full spectrum (mean, 10-90% band, MP edge, predicted spikes, r_true). Row 2: zoom near the edge
    with the GPS-off mean as a reference and predicted GPS spikes as their own markers."""
    titles = {"narrow": "Narrowband only (J1)", "wide": "Wideband only (J2)", "default": "Default (J1 + J2)"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2), sharey="row")
    for col, (name, cfg) in enumerate(cases().items()):
        K, beta = cfg.K, cfg.M * cfg.L / cfg.K
        s, r = summary[name], summary[name]["r_true"][0]
        ells, is_gps = spikes(cfg)
        pred = predicted_sdb(ells, beta)
        k_pred = np.arange(1, len(ells) + 1)
        edge_db = 20 * np.log10(mp_edge(beta))
        for row, n_show in ((0, N_SHOW), (1, N_ZOOM)):
            ax = axes[row, col]
            idx = np.arange(1, n_show + 1)
            db = to_db(data[f"sv_{name}"][:, :n_show], K)
            lo, hi = np.percentile(db, [10, 90], axis=0)
            ax.fill_between(idx, lo, hi, color=COLORS["after"], alpha=0.25, lw=0, label="10-90% over seeds")
            ax.plot(idx, db.mean(axis=0), color=COLORS["after"], lw=2, label="measured (mean)")
            if row == 1:
                off = to_db(data[f"sv_{name}_nogps"][:, :n_show], K).mean(axis=0)
                ax.plot(idx, off, color="black", ls="--", lw=1.2, label="measured, GPS off (mean)")
            jam = ~is_gps & (k_pred <= n_show)
            ax.plot(k_pred[jam], pred[jam], "o", ms=8, mfc="none", mec=COLORS["jammer"], mew=1.5,
                    label="predicted jammer spike")
            if row == 1:
                gps = is_gps & (k_pred <= n_show)
                ax.plot(k_pred[gps], pred[gps], "D", ms=7, mfc="none", mec=COLORS["gps"], mew=1.5,
                        label="predicted GPS spike")
            ax.axhline(edge_db, color=COLORS["noise"], ls="--", lw=1.2, label="MP noise edge")
            ax.axvline(r + 0.5, color="black", ls=":", lw=1.2, label="r_true")
            ax.set_xlim(0, n_show + 1)
            ax.grid(alpha=0.25, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0, col].text(r + 1, 70, f"r_true = {r}", fontsize=9)
        axes[0, col].set_title(
            f"{titles[name]}\ncount above edge {s['count_above_edge_mean']:.1f} vs predicted "
            f"{s['predicted_count']} (+{s['predicted_count_gps']} GPS)\n"
            f"GPS off: {s['count_above_edge_gps_off_mean']:.1f}", fontsize=10)
        axes[1, col].set_xlabel("index k")
        zoom = axes[1, col]
        vis_jam = ~is_gps & ~np.isnan(pred)                   # weakest visible jammer spike, off-scale in the zoom
        k_jam, p_jam = int(k_pred[vis_jam][-1]), float(pred[vis_jam][-1])
        zoom.annotate(f"weakest jammer {p_jam:.1f} dB\n(edge +{p_jam - edge_db:.1f} dB)",
                      xy=(k_jam, ZOOM_DB[1] - 0.03), xytext=(k_jam + 2.5, 2.45), fontsize=8, va="center", annotation_clip=False,
                      arrowprops=dict(arrowstyle="->", color=COLORS["jammer"], lw=1.2))
        k_gps, p_gps = int(k_pred[is_gps][0]), float(pred[is_gps][0])
        zoom.annotate(f"top GPS {p_gps:.2f} dB (edge +{p_gps - edge_db:.2f} dB)",
                      xy=(k_gps, p_gps), xytext=(k_gps + 2.5, 1.95), fontsize=8, va="center",
                      arrowprops=dict(arrowstyle="->", color=COLORS["gps"], lw=1.2))
    axes[0, 0].set_ylim(-3, 88)
    axes[1, 0].set_ylim(*ZOOM_DB)
    axes[0, 0].set_ylabel(r"20 log$_{10}$(s$_k$ / $\sigma\sqrt{K}$)  [dB]")
    axes[1, 0].set_ylabel("zoom near the noise edge [dB]")
    axes[0, 0].legend(fontsize=8, loc="upper right", frameon=False)
    h, l = axes[1, 0].get_legend_handles_labels()
    keep = [i for i, t in enumerate(l) if t in ("measured, GPS off (mean)", "predicted GPS spike")]
    axes[1, 0].legend([h[i] for i in keep], [l[i] for i in keep], fontsize=8, loc="lower left", frameon=False)
    n = summary["default"]["n_seeds"]
    fig.suptitle(f"Singular values of X (M=8, L=16, K=4000), {n} seeds", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    paths = savefig(fig, "fig1_spectrum")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__, commands=("gap",))
    if args.cmd == "gap":
        from analysis import part1_gaps
        part1_gaps.main(args)
        return
    data = cache("spectrum", lambda: compute(args.seeds), args.replot)
    summary = summarize(data)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "spectrum_summary.json"
    out.write_text(json.dumps({"cases": summary, "provenance": stamp()}, indent=2) + "\n")
    for p in plot(data, summary) + [out]:
        print(p)


if __name__ == "__main__":
    main()
