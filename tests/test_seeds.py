"""Seed robustness: checks 4-6 must hold for seeds 0..9 of the default scenario."""
from dataclasses import replace

import numpy as np

from sim import default_config, metrics, simulate
from sim.truth import gram_svd

SEEDS = range(10)


def peak(X: np.ndarray, cfg, code_delay: dict) -> dict:
    """detect() for the default satellite on row 0 of X."""
    g = cfg.gps[0]
    return metrics.detect(X[0], g.prn, cfg.fs, g.doppler_hz, code_delay[g.prn])


def test_checks_4_to_6_all_seeds():
    rows, failures = [], []
    for seed in SEEDS:
        cfg = replace(default_config(), seed=seed)
        out = simulate(cfg)
        meta = out["meta"]
        clean = peak(simulate(replace(cfg, jammers=[]), return_parts=False)["X"], cfg, meta["code_delay"])
        jammed = peak(out["X"], cfg, meta["code_delay"])
        if not clean["detected"]:
            failures.append(f"seed {seed}: check 4 not detected without jammers")
        if jammed["detected"]:
            failures.append(f"seed {seed}: check 5 detected while jammed")
        row = {"seed": seed, "r": meta["r_true"], "clean": clean["peak_ratio"], "jammed": jammed["peak_ratio"]}
        Uhat = gram_svd(out["X"])[0][:, : meta["r_true"]]
        for name, U in (("U_true", meta["U_true"]), ("Uhat", Uhat)):
            d = peak(metrics.project(out["X"], U), cfg, meta["code_delay"])
            res = metrics.residual_jnr_db(out["XJ"], U)
            drop = 10 * np.log10(d["peak_ratio"] / clean["peak_ratio"])
            row |= {name: d["peak_ratio"], f"{name}_res": res}
            if not (res < 0 and d["detected"] and abs(drop) <= 3):
                failures.append(f"seed {seed} {name}: residual {res:.1f} dB, peak {d['peak_ratio']:.1f}, "
                                f"detected {d['detected']}, {drop:+.1f} dB vs no jammer")
        rows.append(row)

    print(f"\n{'seed':>4} {'r':>3} {'clean':>6} {'jammed':>7} {'U_true':>7} {'Uhat':>6} {'res_true':>9} {'res_hat':>8}")
    for w in rows:
        print(f"{w['seed']:>4} {w['r']:>3} {w['clean']:>6.1f} {w['jammed']:>7.1f} {w['U_true']:>7.1f} {w['Uhat']:>6.1f}"
              f" {w['U_true_res']:>7.1f}dB {w['Uhat_res']:>6.1f}dB")
    print("min peak ratios: " + ", ".join(f"{k} {min(w[k] for w in rows):.1f}" for k in ("clean", "U_true", "Uhat"))
          + f"; max jammed {max(w['jammed'] for w in rows):.1f} (threshold {metrics.DETECT_THR:g})")
    assert not failures, "\n".join(failures)
