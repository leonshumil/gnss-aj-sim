"""p3_05: whole-pipeline scaling (rank + U + projection) vs size, Part 2 baselines vs Part 3 versions, detection gated.

Run from the repo root: python -m analysis.p3_05_scaling [--seeds 20 | --quick] [--replot]
Pipelines (each returns the projected Y = X - U (U^H X)):
  P0 svd (find_U_ranked svd), P1 evd herk (find_U_ranked evd), P2 estimate_rank + krylov q=2 half_qr (Part 2 fast
  route), P3 krylov_ranked dense (p3_01), P4 krylov_ranked HankelOp (p3_03, operator built from the streams inside),
  P5 evd on hankel_gram (p3_03), P6 the p3_04 best variant (read from p3_04_summary.json "best_variant").
  krylov_ranked: b = min(32, N // 3). Column sampling (if P6) keeps its absolute K_s at every size.
Sizes: L in {16, 32, 64, 128} at M = 8; M in {4, 8, 16, 32} at L = 16 (K = 4000); K in {2e3, 4e3, 1e4, 4e4, 1e5,
  2.5e5} at M = 8, L = 16. Sizes whose X exceeds 1/4 of MemAvailable (/proc/meminfo) are skipped and listed.
Timing: seeds 0-2 (scenario default), each: load gate (p3_00), warm-up + 5 interleaved repeats (p3_01
  time_interleaved), median per seed, then the median over the 3 seeds.
Detection gate: 20 seeds, wideband scenario, at the default size and the largest feasible size of each axis (plus the
  default scenario at the default size), for P0, P1, P4, P6.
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

from analysis.common import RESULTS, cache, parse_args, savefig  # noqa: E402
from analysis.methods import find_U, find_U_ranked, project  # noqa: E402
from analysis.p3_01_cheap_rank import time_interleaved, wait_for_quiet  # noqa: E402
from analysis.part1_gaps import gap_scenarios  # noqa: E402
from analysis.part1_rank_rule import estimate_rank  # noqa: E402
from analysis.part2_cost import crossover, environment  # noqa: E402
from analysis.part3_aca import TileACAOp, sample_columns  # noqa: E402
from analysis.part3_fast import HankelOp, evd_ranked_gram, hankel_gram  # noqa: E402
from analysis.part3_rank import krylov_ranked, krylov_ritz  # noqa: E402
from sim import default_config, metrics, simulate  # noqa: E402
from sim.provenance import stamp  # noqa: E402

PIPES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6")
GATED = ("P0", "P1", "P4", "P6")
NAMES = {"P0": "P0 svd (Part 2)", "P1": "P1 evd herk (Part 2)", "P2": "P2 estimate_rank + krylov (Part 2)",
         "P3": "P3 krylov_ranked dense", "P4": "P4 krylov_ranked HankelOp", "P5": "P5 evd hankel_gram",
         "P6": "P6 best p3_04 variant"}
COLORS = {"P0": "#222222", "P1": "#888780", "P2": "#BA7517", "P3": "#D4537E", "P4": "#1D9E75", "P5": "#7F77DD",
          "P6": "#378ADD"}
SWEEPS = {"L": [(8, L, 4000) for L in (16, 32, 64, 128)],
          "M": [(M, 16, 4000) for M in (4, 8, 16, 32)],
          "K": [(8, 16, K) for K in (2000, 4000, 10_000, 40_000, 100_000, 250_000)]}
TIMING_SEEDS = (0, 1, 2)
# leading-order theory exponents (N, K) per pipeline, for the dashed guide lines (projection N K r is common)
THEORY = {"P0": "N^2 K", "P1": "N^2 K + N^3", "P2": "N^2 K", "P3": "N K b passes", "P4": "M K log K b passes",
          "P5": "M^2 L K + N^3", "P6": "variant"}
P3_04 = RESULTS / "p3_04_summary.json"


def best_variant() -> tuple[str | None, dict]:
    """P6. Spec: the fastest p3_04 variant whose detection stayed within 0.01 of svd (else column sampling at the
    smallest safe K_s). p3_04's own best_variant only ranked its TIMED candidates (K_s = 250 / 1000, B2) and picked
    B2_4000_3 (193 ms). Column sampling + evd at ANY K_s <= K costs at most the evd pipeline (7.9 ms), far below B2,
    so the fastest safe variant overall is column sampling + evd at the smallest K_s that is safe in all scenarios
    (detection graded at every K_s in p3_04 A)."""
    if not P3_04.exists():
        return None, {"reason": "p3_04_summary.json missing"}
    s = json.loads(P3_04.read_text())
    A, base = s["A_column_sampling"], s["baseline"]
    ks = sorted({int(k.split("_")[0]) for k in next(iter(A.values()))})
    safe = [K for K in ks if all(A[n][f"{K}_uniform"]["det_evd"] >= base[n]["svd_det"] - 0.01 for n in A)]
    p304 = (s.get("best_variant", {}).get("chosen") or {}).get("variant")
    info = {"p3_04_best_variant": p304, "safe_K_s_evd": safe}
    if safe:
        return f"A_evd_{min(safe)}", info
    return p304, info


def mem_available() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 1 << 40


def kr_b(N: int) -> int:
    return min(32, N // 3)


def p6_fn(variant: str | None, cfg, X, S):
    if variant is None:
        return None
    kind, *rest = variant.split("_")
    N = X.shape[0]
    if kind == "A":
        method, K_s = rest[0], int(rest[1])
        K_s = min(K_s, X.shape[1])

        def f():
            Xs = sample_columns(X, K_s, "uniform", np.random.default_rng(K_s))[0]
            U = (krylov_ranked(Xs, b=kr_b(N), cfg_like=cfg)[1] if method == "kr"
                 else find_U_ranked(Xs, "evd", cfg_like=cfg)[1])
            return project(U, X)
        return f
    if kind == "B2":
        Kb, tau = int(rest[0]), float(rest[1])

        def f():
            r = krylov_ranked(HankelOp(S, cfg.L), b=kr_b(N), cfg_like=cfg)[0]
            _, Qb, Ub = krylov_ritz(TileACAOp(X, cfg.M, cfg.L, Kb, tau), kr_b(N), 2)
            return project(Qb @ Ub[:, :r], X)
        return f
    raise ValueError(variant)


def pipelines(cfg, X, S, variant) -> dict:
    N = X.shape[0]
    b = kr_b(N)
    fns = {"P0": lambda: project(find_U_ranked(X, "svd", cfg_like=cfg)[1], X),
           "P1": lambda: project(find_U_ranked(X, "evd", cfg_like=cfg)[1], X),
           "P2": lambda: project(find_U(X, estimate_rank(X, cfg), "krylov", p=10, q=2, half_qr=True)[0], X),
           "P3": lambda: project(krylov_ranked(X, b=b, cfg_like=cfg)[1], X),
           "P4": lambda: project(krylov_ranked(HankelOp(S, cfg.L), b=b, cfg_like=cfg)[1], X),
           "P5": lambda: project(evd_ranked_gram(hankel_gram(S, cfg.L), X.shape[1], cfg_like=cfg)[1], X)}
    f6 = p6_fn(variant, cfg, X, S)
    if f6 is not None:
        fns["P6"] = f6
    return fns


def make(M, L, K, seed, base=None):
    cfg = replace(base or default_config(), M=M, L=L, K=K, seed=seed)
    out = simulate(cfg, return_parts=False)
    return cfg, out["X"], out["S"], out["meta"]["code_delay"]


def compute_timing(variant) -> dict:
    data, skipped = {}, []
    for sweep, sizes in SWEEPS.items():
        for i, (M, L, K) in enumerate(sizes):
            need = M * L * K * 16
            cap = mem_available() // 4
            if need > cap:
                skipped.append(f"{sweep}: M={M} L={L} K={K} (X {need / 2**20:.0f} MB > cap {cap / 2**20:.0f} MB)")
                continue
            per_seed, loads = {p: [] for p in PIPES}, []
            for seed in TIMING_SEEDS:
                cfg, X, S, _ = make(M, L, K, seed)
                fns = pipelines(cfg, X, S, variant)
                gate = wait_for_quiet()
                loads.append(gate)
                for p, t in time_interleaved(fns).items():
                    per_seed[p].append(t["median"])
                del X, S, fns
            for p in PIPES:
                v = np.median(per_seed[p]) if per_seed[p] else np.nan
                data.setdefault(f"{sweep}__{p}", np.full(len(sizes), np.nan))[i] = v
            for k, arr in (("N", M * L), ("K", K), ("M", M), ("L", L),
                           ("load1_max", max(g["load1"] for g in loads)),
                           ("load_waits", sum(g["load_waits"] for g in loads)),
                           ("load_flagged", float(any(g["load_flagged"] for g in loads)))):
                data.setdefault(f"{sweep}__{k}", np.full(len(sizes), np.nan))[i] = arr
            print(f"  {sweep} M={M} L={L} K={K}: " + ", ".join(f"{p} {1e3 * data[f'{sweep}__{p}'][i]:.1f}" for p in PIPES)
                  + f" ms (load max {data[f'{sweep}__load1_max'][i]:.2f}, waits {int(data[f'{sweep}__load_waits'][i])})",
                  flush=True)
    data["skipped_json"] = np.array(json.dumps(skipped))
    return data


def gate_sizes(data) -> list[tuple[str, tuple]]:
    """(label, (M, L, K, scenario)) for the detection gate: default size (default + wideband) and the largest
    feasible size of each axis (wideband)."""
    out = [("default_size_default", (8, 16, 4000, "default")), ("default_size_wideband", (8, 16, 4000, "wideband"))]
    for sweep, sizes in SWEEPS.items():
        ok = [s for s, t in zip(sizes, data[f"{sweep}__P0"]) if np.isfinite(t)]
        if ok:
            M, L, K = ok[-1]
            out.append((f"largest_{sweep}_wideband", (M, L, K, "wideband")))
    return out


def compute_gate(data, variant, n_seeds: int) -> dict:
    res = {}
    wide = gap_scenarios()["wide"]
    for label, (M, L, K, scen) in gate_sizes(data):
        base = default_config() if scen == "default" else wide
        det = {p: [] for p in GATED}
        for seed in range(n_seeds):
            cfg, X, S, cdel = make(M, L, K, seed, base)
            g = cfg.gps[0]
            fns = pipelines(cfg, X, S, variant)
            for p in GATED:
                if p in fns:
                    Y = fns[p]()
                    det[p].append(float(metrics.detect(Y[0], g.prn, cfg.fs, g.doppler_hz, cdel[g.prn])["detected"]))
            del X, S, fns
        for p in GATED:
            res[f"gate__{label}__{p}"] = np.array(det[p] if det[p] else [np.nan])
        res[f"gate__{label}__size"] = np.array([M, L, K])
        print(f"  gate {label} (M={M} L={L} K={K}): " + ", ".join(f"{p} {np.mean(det[p]):.2f}" for p in GATED if det[p]),
              flush=True)
    return res


def compute(n_seeds: int) -> dict:
    variant, info = best_variant()
    print(f"P6 = {variant} ({info})", flush=True)
    print("Timing:", flush=True)
    data = compute_timing(variant)
    data["p6_variant"] = np.array(variant or "")
    data["p6_info_json"] = np.array(json.dumps(info))
    print("Detection gate:", flush=True)
    data.update(compute_gate(data, variant, n_seeds))
    return data


# ---------- summary ----------

def _fit(x, y) -> float | None:
    ok = np.isfinite(y) & (y > 0)
    return round(float(np.polyfit(np.log10(x[ok]), np.log10(y[ok]), 1)[0]), 3) if ok.sum() >= 2 else None


def summarize(data: dict) -> dict:
    out = {"p6_variant": str(data["p6_variant"]), "p6_selection": json.loads(str(data["p6_info_json"])), "skipped_sizes": json.loads(str(data["skipped_json"])),
           "times_ms": {}, "slopes": {}, "crossovers": {}, "detection_gate": {}, "ratios_default": {}}
    xkey = {"L": "L", "M": "M", "K": "K"}
    for sweep in SWEEPS:
        x = data[f"{sweep}__{xkey[sweep]}"]
        out["times_ms"][sweep] = [{"N": int(data[f"{sweep}__N"][i]) if np.isfinite(data[f"{sweep}__N"][i]) else None,
                                   xkey[sweep]: int(x[i]) if np.isfinite(x[i]) else None,
                                   **{p: 1e3 * float(data[f"{sweep}__{p}"][i]) for p in PIPES},
                                   "load1_max": float(data[f"{sweep}__load1_max"][i]),
                                   "load_flagged": bool(data[f"{sweep}__load_flagged"][i] > 0)}
                                  for i in range(len(x)) if np.isfinite(x[i])]
        out["slopes"][sweep] = {p: _fit(x, data[f"{sweep}__{p}"]) for p in PIPES}
        N = data[f"{sweep}__N"] if sweep != "K" else x
        xc = {}
        for fast, ref in (("P4", "P1"), ("P3", "P0"), ("P4", "P0"), ("P3", "P1"), ("P5", "P1"), ("P6", "P1"), ("P6", "P0")):
            ok = np.isfinite(N) & np.isfinite(data[f"{sweep}__{fast}"]) & np.isfinite(data[f"{sweep}__{ref}"])
            xc[f"{fast}_vs_{ref}"] = crossover(N[ok], data[f"{sweep}__{fast}"][ok], data[f"{sweep}__{ref}"][ok]) if ok.sum() >= 2 else None
        out["crossovers"][f"{sweep} (x = {'N' if sweep != 'K' else 'K'})"] = xc
    i0 = list(SWEEPS["L"]).index((8, 16, 4000))
    t0 = {p: float(data[f"L__{p}"][i0]) for p in PIPES}
    out["ratios_default"] = {f"{p} / P1": t0[p] / t0["P1"] for p in PIPES}
    out["fastest_at_default"] = min((p for p in PIPES if np.isfinite(t0[p])), key=lambda p: t0[p])
    for k, v in data.items():
        if k.startswith("gate__") and not k.endswith("__size"):
            _, label, p = k.split("__")
            out["detection_gate"].setdefault(label, {"size_MLK": [int(s) for s in data[f"gate__{label}__size"]]})[p] = (
                float(np.nanmean(v)) if np.isfinite(v).any() else None)
    for label, d in out["detection_gate"].items():
        vals = [d[p] for p in ("P0", "P1", "P4") if d.get(p) is not None]
        d["P0_P1_P4_spread"] = float(max(vals) - min(vals)) if vals else None
        d["P6_minus_P0"] = (d["P6"] - d["P0"]) if d.get("P6") is not None and d.get("P0") is not None else None
    return out


def plot_sweep(data: dict, s: dict, sweep: str) -> list[Path]:
    xkey = {"L": "L", "M": "M", "K": "K"}[sweep]
    x = data[f"{sweep}__{xkey}"]
    ok = np.isfinite(x)
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for p in PIPES:
        y = 1e3 * data[f"{sweep}__{p}"][ok]
        if not np.isfinite(y).any():
            continue
        name = NAMES[p] if p != "P6" else f"P6 {s['p6_variant']} (cols {s['p6_variant'].split('_')[-1]} + evd)"
        ax.plot(x[ok], y, marker="o", ms=5, lw=2.4 if p in ("P4", "P6", "P1") else 1.6, color=COLORS[p],
                label=f"{name} (slope {s['slopes'][sweep][p]})")
    # theory guides: slope 1 and 2 (3 for N^3) from the smallest P1 point
    y0 = 1e3 * np.nanmin([data[f"{sweep}__{p}"][ok][0] for p in PIPES])
    for sl_, ls in ((1, ":"), (2, "--")):
        ax.plot(x[ok], 0.5 * y0 * (x[ok] / x[ok][0]) ** sl_, color="#b4b2a9", ls=ls, lw=1)
        ax.annotate(f"slope {sl_}", (x[ok][-1], 0.5 * y0 * (x[ok][-1] / x[ok][0]) ** sl_), fontsize=8, color="#5f5e5a",
                    textcoords="offset points", xytext=(3, 0))
    key = f"{sweep} (x = {'N' if sweep != 'K' else 'K'})"
    for j, fast in enumerate(("P4", "P3")):             # where a Part 3 Krylov pipeline overtakes P1 (evd)
        xc = s["crossovers"][key].get(f"{fast}_vs_P1")
        if xc and sweep != "K" and xc > (x[ok][0] * (8 if sweep == "L" else 16)):
            xv = xc / (8 if sweep == "L" else 16)
            ax.axvline(xv, color=COLORS[fast], ls=":", lw=1)
            ax.text(xv * 1.02, 0.03 + 0.05 * j, f"{fast} = P1 at N ≈ {xc:.0f}", transform=ax.get_xaxis_transform(),
                    fontsize=8, color="#5f5e5a")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(x[ok], [str(int(v)) for v in x[ok]])
    ax.minorticks_off()
    ax.grid(alpha=0.25, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    xl = {"L": "L taps (M = 8, K = 4000)", "M": "M antennas (L = 16, K = 4000)", "K": "K snapshots (M = 8, L = 16)"}[sweep]
    ax.set_xlabel(xl)
    ax.set_ylabel("rank + U + projection, ms (median over 3 seeds x 5 repeats)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    skipped = [t for t in s["skipped_sizes"] if t.startswith(sweep)]
    ax.set_title(f"p3_05: whole pipeline vs {sweep}" + (f" (skipped: {len(skipped)} size)" if skipped else ""),
                 fontsize=10, loc="left")
    fig.tight_layout()
    paths = savefig(fig, f"p3_05_time_vs_{sweep}")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__)
    data = cache("p3_05_scaling", lambda: compute(args.seeds), args.replot)
    summary = summarize(data)
    summary["environment"] = environment()
    paths = []
    for sweep in SWEEPS:
        paths += plot_sweep(data, summary, sweep)
    summary["provenance"] = stamp()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "p3_05_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for p in paths + [path]:
        print(p)


if __name__ == "__main__":
    main()
