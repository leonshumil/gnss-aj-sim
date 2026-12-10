"""p3_02: which sub-blocks of X are low rank, down to which tolerance (relative to each block's own noise level).

Run from the repo root: python -m analysis.p3_02_structure [--seeds 20 | --quick] [--replot]
Scenarios (K = 4000): default, wideband (p1_04 gap_scenarios()["wide"]: J2 alone) and narrowband (["narrow"]: J1
alone, added for P6's narrowband case). Per seed, X and XJ (jammer only) from one simulate(return_parts=True).
Blocks (analysis.part3_structure): B1 X_m, B2 tiles (K_b 256, 1024), B3 tap blocks, B4 column blocks (K_b 256, 1024),
B5 off-diagonal covariance blocks. Every block of each type is used (8 antennas, all full tiles / chunks, all 16
taps, all 28 antenna pairs); statistics are over seeds x blocks. Rank at tau in {-20, -10, -3, 0, +3, +10} dB of
the block's noise level, plus machine rank. B5 level: median top singular value of the noise-only (jammer-off)
off-diagonal blocks, same seeds. E2: wideband B1 at L = 8 / 16 / 32 (Slepian count, P2). Layout check on seed 0.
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

from analysis.common import RESULTS, cache, parse_args, run, savefig  # noqa: E402
from analysis.part1_gaps import gap_scenarios  # noqa: E402
from analysis.part3_structure import (KB, TAUS_DB, block_shape, block_svals, blocks, is_toeplitz_error,  # noqa: E402
                                      layout_error, machine_rank, mp_level, ranks_vs_tol, storage_ratio)
from sim import default_config  # noqa: E402
from sim.provenance import stamp  # noqa: E402

SCENARIOS = ("default", "wideband", "narrowband")
KINDS = ("B1", "B2_256", "B2_1024", "B3", "B4_256", "B4_1024", "B5")
SOURCES = ("X", "XJ")
L_SWEEP = (8, 16, 32)
TAU_LABELS = ["machine"] + [f"{t:+g}" for t in TAUS_DB]
COLORS = {"default": "#222222", "wideband": "#1D9E75", "narrowband": "#D85A30"}
L_COLORS = {8: "#9FE1CB", 16: "#1D9E75", 32: "#085041"}


def scenario_config(name: str):
    sc = gap_scenarios()
    return {"default": default_config(), "wideband": sc["wide"], "narrowband": sc["narrow"]}[name]


def _kind(kind: str) -> tuple[str, int | None]:
    k, _, kb = kind.partition("_")
    return k, int(kb) if kb else None


def rank_rows(A: np.ndarray, M: int, L: int, kind: str, level: float) -> np.ndarray:
    """(n_blocks, 1 + len(TAUS_DB)): machine rank, then rank at each tau."""
    k, kb = _kind(kind)
    out = []
    for B in blocks(A, M, L, k, kb):
        s = block_svals(B)
        out.append(np.concatenate([[machine_rank(s, B.shape)], ranks_vs_tol(s, level)]))
    return np.array(out)


def level_of(kind: str, M: int, L: int, K: int, b5_level: float) -> float:
    k, kb = _kind(kind)
    return b5_level if k == "B5" else mp_level(*block_shape(k, M, L, K, kb))


def b5_noise_level(cfg, n_seeds: int) -> dict:
    """Top singular value of the off-diagonal blocks X_m X_m'^H / K of jammer-off runs (noise + GPS)."""
    off = replace(cfg, jammers=[])
    tops = [block_svals(B)[0] for seed in range(n_seeds)
            for B in blocks(run(off, seed)["X"], cfg.M, cfg.L, "B5")]
    return {"median": float(np.median(tops)), "min": float(np.min(tops)), "max": float(np.max(tops)),
            "theory_2_sqrt_L_over_K": float(2 * np.sqrt(cfg.L / cfg.K))}


def compute(n_seeds: int) -> dict:
    data = {}
    base = default_config()
    b5 = b5_noise_level(base, n_seeds)
    data.update({f"b5_level__{k}": np.array(v) for k, v in b5.items()})
    print(f"  B5 noise level (jammer off): median {b5['median']:.4f} (theory 2 sqrt(L/K) = "
          f"{b5['theory_2_sqrt_L_over_K']:.4f})", flush=True)
    for name in SCENARIOS:
        cfg = scenario_config(name)
        M, L, K = cfg.M, cfg.L, cfg.K
        out0 = run(cfg, 0)
        data[f"{name}__layout_err"] = np.array(layout_error(out0["X"], out0["S"], L))
        data[f"{name}__toeplitz_err"] = np.array(max(is_toeplitz_error(B) for A in (out0["X"], out0["XJ"])
                                                     for B in blocks(A, M, L, "B1")))
        acc = {(kind, src): [] for kind in KINDS for src in SOURCES}
        for seed in range(n_seeds):
            out = out0 if seed == 0 else run(cfg, seed)
            for kind in KINDS:
                lev = level_of(kind, M, L, K, b5["median"])
                for src in SOURCES:
                    acc[(kind, src)].append(rank_rows(out[src], M, L, kind, lev))
        for (kind, src), v in acc.items():
            data[f"{name}__{kind}__{src}"] = np.array(v)          # (seeds, blocks, 1 + taus)
        print(f"  {name}: layout err {float(data[f'{name}__layout_err']):.1e}, B1 X rank at 0 dB median "
              f"{np.median(data[f'{name}__B1__X'][..., 1 + TAUS_DB.index(0.0)]):.0f}, XJ "
              f"{np.median(data[f'{name}__B1__XJ'][..., 1 + TAUS_DB.index(0.0)]):.0f}", flush=True)
    wide = scenario_config("wideband")
    for L in L_SWEEP:
        cfg = replace(wide, L=L)
        lev = mp_level(L, cfg.K)
        for src in SOURCES:
            data[f"Lsweep_{L}__{src}"] = np.array([rank_rows(run(cfg, seed)[src], cfg.M, L, "B1", lev)
                                                   for seed in range(n_seeds)])
        print(f"  L sweep L={L}: wideband B1 XJ rank at 0 dB median "
              f"{np.median(data[f'Lsweep_{L}__XJ'][..., 1 + TAUS_DB.index(0.0)]):.0f}", flush=True)
    return data


# ---------- summary ----------

def _st(v) -> dict:
    v = np.asarray(v, float).ravel()
    return {"median": float(np.median(v)), "min": int(np.min(v)), "max": int(np.max(v))}


def summarize(data: dict) -> dict:
    base = default_config()
    M, L, K = base.M, base.L, base.K
    b5 = {k.split("__")[1]: float(v) for k, v in data.items() if k.startswith("b5_level__")}
    out = {"layout": {"rule": "X[m*L + l, k] = S[m, k + L - 1 - l]; antenna block Toeplitz as stored "
                              "(row-reversed: Hankel H_m[j, k] = s_m[k + j])",
                      "max_rel_error_vs_rebuild": {s: float(data[f"{s}__layout_err"]) for s in SCENARIOS},
                      "max_rel_toeplitz_deviation": {s: float(data[f"{s}__toeplitz_err"]) for s in SCENARIOS}},
           "b5_noise_level": b5, "taus_db": list(TAUS_DB), "blocks": {}, "table": [], "L_sweep_wideband_B1": {}}
    i0, i3 = 1 + TAUS_DB.index(0.0), 1 + TAUS_DB.index(3.0)
    for kind in KINDS:
        k, kb = _kind(kind)
        rows, cols = block_shape(k, M, L, K, kb)
        entry = {"shape": [rows, cols], "full_rank": min(rows, cols),
                 "level": b5["median"] if k == "B5" else mp_level(rows, cols), "by_scenario": {}}
        for name in SCENARIOS:
            e = {}
            for src in SOURCES:
                a = data[f"{name}__{kind}__{src}"]
                e[src] = {lab: _st(a[..., j]) for j, lab in enumerate(TAU_LABELS)}
            for lab, j in (("0dB", i0), ("+3dB", i3)):
                kmed = float(np.median(data[f"{name}__{kind}__X"][..., j]))
                ratio = float(storage_ratio(kmed, rows, cols))
                e[f"storage_ratio_X_{lab}"] = ratio
                e[f"matvec_gain_X_{lab}"] = 1 / ratio if ratio > 0 else None
                out["table"].append({"block": kind, "scenario": name, "tau": lab, "rank_X_median": kmed,
                                     "rank_XJ_median": float(np.median(data[f"{name}__{kind}__XJ"][..., j])),
                                     "full": min(rows, cols), "storage_ratio": ratio,
                                     "matvec_gain": 1 / ratio if ratio > 0 else None})
            entry["by_scenario"][name] = e
        out["blocks"][kind] = entry
    for Lv in L_SWEEP:
        out["L_sweep_wideband_B1"][str(Lv)] = {src: {lab: _st(data[f"Lsweep_{Lv}__{src}"][..., j])
                                                     for j, lab in enumerate(TAU_LABELS)} for src in SOURCES}
    return out


def predictions(s: dict) -> dict:
    b = s["blocks"]

    def med(kind, name, src, lab):
        return b[kind]["by_scenario"][name][src][lab]["median"]

    full = {kind: b[kind]["full_rank"] for kind in KINDS}
    return {
        "P1 B1-B4 from X full rank at machine and tau <= -3 dB": {
            kind: {lab: {n: med(kind, n, "X", lab) for n in SCENARIOS} for lab in ("machine", "-20", "-10", "-3")}
            | {"full": full[kind]} for kind in KINDS if not kind.startswith("B5")},
        "P2 B1 XJ rank (tau 0 dB) ~ Slepian 6/9/14 for L 8/16/32 + 1 per narrowband": {
            "L_sweep_wideband": {Lv: s["L_sweep_wideband_B1"][str(Lv)]["XJ"]["+0"] for Lv in L_SWEEP},
            "default": b["B1"]["by_scenario"]["default"]["XJ"]["+0"],
            "narrowband": b["B1"]["by_scenario"]["narrowband"]["XJ"]["+0"]},
        "P3 B1/B2 X rank at +3 dB <= XJ rank, drops more for small K_b": {
            kind: {n: {"X+3": med(kind, n, "X", "+3"), "XJ0": med(kind, n, "XJ", "+0")} for n in SCENARIOS}
            for kind in ("B1", "B2_1024", "B2_256")},
        "P4 B3 ~ number of jammers; B4 ~ r at 1024, below at 256": {
            kind: {n: {lab: med(kind, n, "X", lab) for lab in ("+0", "+3")} for n in SCENARIOS}
            for kind in ("B3", "B4_1024", "B4_256")},
        "P5 B5 at 0 dB ~ XJ block rank, genuinely low rank": {
            n: {"B5_X_0": med("B5", n, "X", "+0"), "B5_XJ_0": med("B5", n, "XJ", "+0"),
                "B1_XJ_0": med("B1", n, "XJ", "+0")} for n in SCENARIOS},
        "P6 best gain at noise tolerance": [r for r in s["table"] if r["tau"] == "0dB"],
    }


# ---------- figure ----------

def plot(data: dict, s: dict) -> list[Path]:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.4), sharex=True)
    x = np.arange(len(TAU_LABELS))
    for ax, kind in zip(axes.flat, KINDS):
        e = s["blocks"][kind]
        for name in SCENARIOS:
            for src, ls, mk in (("X", "-", "o"), ("XJ", "--", "s")):
                a = data[f"{name}__{kind}__{src}"].reshape(-1, len(TAU_LABELS))
                med = np.median(a, axis=0)
                ax.plot(x, med, ls=ls, marker=mk, ms=4, lw=1.8, color=COLORS[name],
                        mfc=COLORS[name] if src == "X" else "white")
                if src == "X":
                    ax.fill_between(x, a.min(axis=0), a.max(axis=0), color=COLORS[name], alpha=0.12, lw=0)
        ax.axhline(e["full_rank"], color="#b4b2a9", lw=1, ls=":")
        ax.axvline(1 + TAUS_DB.index(0.0), color="#b4b2a9", lw=0.8)
        rows, cols = e["shape"]
        ax.set_title(f"{kind}: {rows} x {cols}" + ("  (level: jammer-off fluctuation)" if kind == "B5" else ""),
                     fontsize=9.5, loc="left")
        ax.set_ylim(0, e["full_rank"] * 1.06)
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax = axes.flat[-1]
    for Lv in L_SWEEP:
        a = data[f"Lsweep_{Lv}__XJ"].reshape(-1, len(TAU_LABELS))
        ax.plot(x, np.median(a, axis=0), ls="--", marker="s", ms=4, lw=1.8, color=L_COLORS[Lv], mfc="white",
                label=f"L = {Lv}")
        b = data[f"Lsweep_{Lv}__X"].reshape(-1, len(TAU_LABELS))
        ax.plot(x, np.median(b, axis=0), ls="-", marker="o", ms=4, lw=1.8, color=L_COLORS[Lv])
    ax.axvline(1 + TAUS_DB.index(0.0), color="#b4b2a9", lw=0.8)
    ax.set_title("B1 wideband vs L (XJ dashed, X solid)", fontsize=9.5, loc="left")
    ax.set_ylim(0, max(L_SWEEP) * 1.06)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, frameon=False)
    for ax in axes[1]:
        ax.set_xticks(x, TAU_LABELS, rotation=0, fontsize=8)
        ax.set_xlabel("tolerance tau, dB re block noise level")
    for ax in axes[:, 0]:
        ax.set_ylabel("numerical rank (median; band: X range)")
    handles = [plt.Line2D([], [], color=COLORS[n], lw=2, label=n) for n in SCENARIOS]
    handles += [plt.Line2D([], [], color="#5f5e5a", ls="-", marker="o", label="from X (jammer + GPS + noise)"),
                plt.Line2D([], [], color="#5f5e5a", ls="--", marker="s", mfc="white", label="from XJ (jammer only)"),
                plt.Line2D([], [], color="#b4b2a9", ls=":", label="full rank")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, frameon=False)
    fig.suptitle("p3_02: numerical rank of sub-blocks of X vs tolerance (K = 4000, 20 seeds x all blocks)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    paths = savefig(fig, "p3_02_rank_vs_tol")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p3_02_structure", lambda: compute(args.seeds), args.replot)
    summary = summarize(data)
    summary["predictions_vs_measured"] = predictions(summary)
    summary["settings"] = {"seeds": int(data["default__B1__X"].shape[0]), "K": 4000, "scenarios": list(SCENARIOS)}
    paths = plot(data, summary)
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p3_02_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
