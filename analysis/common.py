"""Shared helpers for Part 1: seeded runs, singular values, Marchenko-Pastur noise model, spike prediction, I/O."""
import argparse
import json
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.linalg import svdvals
from scipy.optimize import brentq
from scipy.signal.windows import dpss

from sim import Config, simulate
from sim.signals import db2amp
from sim.provenance import footer, png_metadata, stamp

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / "figs"
RESULTS = ROOT / "results"
SEEDS_DEFAULT, SEEDS_QUICK = 20, 3


# ---------- simulation and singular values ----------

def run(cfg: Config, seed: int, floor_db: float = 0.0) -> dict:
    """simulate() of cfg with its seed replaced (sim draws every random stream from cfg.seed)."""
    return simulate(replace(cfg, seed=seed), return_parts=True, floor_db=floor_db)


def svals(X: np.ndarray) -> np.ndarray:
    """Singular values of X, descending (scipy svdvals: no X X^H formed)."""
    return svdvals(X)


def to_db(s: np.ndarray, K: int, sigma: float = 1.0) -> np.ndarray:
    """Normalized singular values in dB: 20 log10(s / (sigma sqrt K))."""
    return 20 * np.log10(np.asarray(s) / (sigma * np.sqrt(K)))


# ---------- Marchenko-Pastur noise model (x = s^2 / (sigma^2 K)) ----------

def _mp_support(beta: float) -> tuple[float, float]:
    """MP support [a, b] = (1 -+ sqrt(beta))^2 for 0 < beta <= 1."""
    assert 0 < beta <= 1, f"beta = N/K must be in (0, 1], got {beta}"
    return (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2


def _mp_cdf(x: float, beta: float) -> float:
    """MP cumulative distribution at x."""
    a, b = _mp_support(beta)
    x = min(max(x, a), b)
    density = lambda t: np.sqrt(max((b - t) * (t - a), 0.0)) / (2 * np.pi * beta * t)  # noqa: E731
    return quad(density, a, x, limit=200)[0]


@lru_cache(maxsize=4096)
def mp_quantile(beta: float, p: float) -> float:
    """x with MP CDF(x) = p, for x = s^2 / (sigma^2 K) and beta = N/K."""
    a, b = _mp_support(beta)
    assert 0 < p < 1, f"p must be in (0, 1), got {p}"
    return brentq(lambda x: _mp_cdf(x, beta) - p, a, b, xtol=1e-14, rtol=1e-13)


def mp_edge(beta: float) -> float:
    """Top of the noise bulk in normalized singular-value units: 1 + sqrt(beta)."""
    return 1 + np.sqrt(beta)


def sigma_hat(s: np.ndarray, N: int, K: int, r: int = 0) -> float:
    """Noise sigma from the median of the N - r smallest singular values, matched to the MP quantile."""
    return float(np.median(s[r:]) / np.sqrt(K * mp_quantile(N / K, (N - r) / (2 * N))))


# ---------- spike prediction (BBP / spiked covariance) ----------

def predicted_spikes(cfg: Config) -> list[float]:
    """Spike strengths ell (excess eigenvalues over sigma^2 = 1) of each jammer, descending.

    Narrowband: ell = M L JNR. Wideband (flat band B, which is how sim draws it): ell_k = M JNR (fs/B) lambda_k,
    lambda_k the DPSS concentration ratios of (L, NW = L B / (2 fs)). Each jammer is treated on its own (steering
    vectors of different jammers are not orthogonal; that coupling is ignored), and the envelope delay across
    the array (~ns) is neglected. Coherent groups and moving jammers have no closed form here.
    """
    ells: list[float] = []
    for j in cfg.jammers:
        if j.group is not None or j.rate_deg_s:
            raise NotImplementedError("predicted_spikes covers independent, static jammers only")
        jnr = db2amp(j.jnr_db) ** 2
        if j.kind == "narrow":
            ells.append(cfg.M * cfg.L * jnr)
        else:
            _, ratios = dpss(cfg.L, cfg.L * j.bw_hz / (2 * cfg.fs), Kmax=cfg.L, return_ratios=True)
            ells.extend(cfg.M * jnr * (cfg.fs / j.bw_hz) * np.clip(ratios, 0, None))
    return sorted(ells, reverse=True)


def predicted_count(ells: list[float] | np.ndarray, beta: float) -> int:
    """Number of spikes above the detection threshold ell > sqrt(beta)."""
    return int(np.sum(np.asarray(ells) > np.sqrt(beta)))


def predicted_sdb(ell: float | np.ndarray, beta: float) -> np.ndarray:
    """Expected normalized singular value in dB: 10 log10((1 + ell)(1 + beta/ell)); NaN if ell <= sqrt(beta)."""
    ell = np.asarray(ell, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 10 * np.log10((1 + ell) * (1 + beta / ell))
    return np.where(ell > np.sqrt(beta), out, np.nan)


# ---------- figures, cache, command line ----------

def savefig(fig: plt.Figure, name: str) -> list[Path]:
    """Save fig as analysis/figs/<name>.png and .pdf with a provenance footer and metadata."""
    FIGS.mkdir(parents=True, exist_ok=True)
    s = stamp()
    fig.text(0.995, 0.003, footer(s), fontsize=6, color="gray", ha="right", va="bottom")
    paths = [FIGS / f"{name}.png", FIGS / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=150, metadata=png_metadata(s))
    fig.savefig(paths[1], metadata={"Subject": json.dumps(s), "Creator": f"gnss-aj-sim {s['sim_version']}"})
    return paths


def cache(name: str, fn: Callable[[], dict], replot: bool) -> dict:
    """Per-seed results in analysis/results/<name>.npz: compute with fn() and save, or load if replot."""
    path = RESULTS / f"{name}.npz"
    if replot:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run once without --replot first")
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files if k != "provenance_json"}
    data = {k: np.asarray(v) for k, v in fn().items()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data, provenance_json=np.asarray(json.dumps(stamp())))
    return data


def parse_args(argv: list[str] | None = None, description: str = "") -> argparse.Namespace:
    """--seeds N (default 20), --quick (3 seeds), --replot (redraw from cache); .seeds is the count to use."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seeds", type=int, default=SEEDS_DEFAULT, help="seeds per scenario (default 20)")
    p.add_argument("--quick", action="store_true", help=f"{SEEDS_QUICK} seeds, for a fast check")
    p.add_argument("--replot", action="store_true", help="redraw figures from analysis/results without simulating")
    args = p.parse_args(argv)
    if args.quick:
        args.seeds = SEEDS_QUICK
    return args
