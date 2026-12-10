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
from scipy.linalg import svdvals, toeplitz
from scipy.optimize import brentq
from scipy.signal.windows import dpss

from sim import Config, simulate
from sim.metrics import detect
from sim.signals import CHIP_RATE, db2amp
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

def gps_autocorr(cfg: Config, doppler_hz: float = 0.0) -> np.ndarray:
    """Autocorrelation r[d], d = 0..L-1, of one unit-power sampled GPS stream as sim draws it.

    Chips of +-1 at 1.023 MHz with a uniform random start: r[d] = max(0, 1 - |d| Rc/fs) (sampled triangle).
    With cfg.frontend_bw_hz, sim zeroes |f| > bw/2 and rescales to unit power, so r is the inverse DTFT of the
    triangle's (aliased) spectrum restricted to that band, normalized to r[0] = 1. The Doppler is a phase ramp.
    """
    span = int(np.ceil(cfg.fs / CHIP_RATE)) + 1
    tri_lags = np.arange(-span, span + 1)
    tri = np.clip(1 - np.abs(tri_lags) * CHIP_RATE / cfg.fs, 0, None)
    d = np.arange(cfg.L)
    if cfg.frontend_bw_hz is None:
        r = np.clip(1 - d * CHIP_RATE / cfg.fs, 0, None).astype(complex)
    else:
        f = np.linspace(-cfg.frontend_bw_hz / 2, cfg.frontend_bw_hz / 2, 8001)
        f = f[np.abs(f) <= cfg.fs / 2]
        psd = np.real(np.exp(-2j * np.pi * np.outer(f, tri_lags) / cfg.fs) @ tri)
        r = np.trapezoid(psd[:, None] * np.exp(2j * np.pi * np.outer(f, d) / cfg.fs), f, axis=0)
        r = r / r[0]
    return r * np.exp(2j * np.pi * doppler_hz * d / cfg.fs)


def gps_spikes(cfg: Config) -> list[float]:
    """GPS spike strengths, descending: ell_k = M SNR eig_k(R_gps), R_gps the L x L Toeplitz of gps_autocorr."""
    ells: list[float] = []
    for g in cfg.gps:
        R = toeplitz(gps_autocorr(cfg, g.doppler_hz))  # Hermitian: first column r, first row conj(r)
        ells.extend(cfg.M * db2amp(g.snr_db) ** 2 * np.clip(np.linalg.eigvalsh(R), 0, None))
    return sorted(ells, reverse=True)


def predicted_spikes(cfg: Config, include_gps: bool = True) -> list[float]:
    """Spike strengths ell (excess eigenvalues over sigma^2 = 1), descending: jammers, plus GPS if include_gps.

    Narrowband: ell = M L JNR. Wideband (flat band B, which is how sim draws it): ell_k = M JNR (fs/B) lambda_k,
    lambda_k the DPSS concentration ratios of (L, NW = L B / (2 fs)). GPS: see gps_spikes. Each source is treated
    on its own (steering vectors of different sources are not orthogonal; that coupling is ignored), and the
    envelope delay across the array (~ns) is neglected. Coherent groups and moving jammers have no closed form here.
    """
    ells: list[float] = gps_spikes(cfg) if include_gps else []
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


def parse_args(argv: list[str] | None = None, description: str = "", commands: tuple[str, ...] = ()) -> argparse.Namespace:
    """--seeds N (default 20), --quick (3 seeds), --replot (redraw from cache); .seeds is the count to use.
    With commands, an optional first positional .cmd picks one of them (None if absent)."""
    p = argparse.ArgumentParser(description=description)
    if commands:
        p.add_argument("cmd", nargs="?", choices=commands, help="subcommand")
    p.add_argument("--seeds", type=int, default=SEEDS_DEFAULT, help="seeds per scenario (default 20)")
    p.add_argument("--quick", action="store_true", help=f"{SEEDS_QUICK} seeds, for a fast check")
    p.add_argument("--replot", action="store_true", help="redraw figures from analysis/results without simulating")
    args = p.parse_args(argv)
    if args.quick:
        args.seeds = SEEDS_QUICK
    return args


# ---------- grading every rank at once ----------

def grade_all_r(out: dict, U: np.ndarray) -> dict:
    """Grades of projecting out U[:, :r] for every r = 0..N, from one full left basis U (N x N, descending).

    Same numbers as sim.metrics residual_jnr_db / gps_loss_db / detect on project(X, U[:, :r]), computed at once:
    U is a full orthonormal basis, so the energy left after removing r directions is the tail sum of the row
    energies of U^H A, and row 0 of the projected X is X[0] minus a cumulative sum.
    Returns residual_db, gps_loss_db (NaN without jammers / GPS), detected, peak_ratio: arrays of length N + 1.
    """
    X, XJ, XG, cfg = out["X"], out["XJ"], out["XG"], out["meta"]["cfg"]
    N = X.shape[0]
    assert U.shape == (N, N), "grade_all_r needs the full N x N basis"

    def left_db(A: np.ndarray, norm: float) -> np.ndarray:
        e = np.sum(np.abs(U.conj().T @ A) ** 2, axis=1)
        with np.errstate(divide="ignore"):
            return 10 * np.log10(np.r_[np.cumsum(e[::-1])[::-1], 0.0] / norm)

    nan = np.full(N + 1, np.nan)
    residual = left_db(XJ, XJ.size) if np.any(XJ) else nan
    gps_loss = left_db(XG, np.linalg.norm(XG) ** 2) if np.any(XG) else nan
    detected, peak = np.zeros(N + 1, bool), nan.copy()
    if cfg.gps:
        g = cfg.gps[0]
        n1 = int(round(cfg.fs * 1e-3))
        P = U.conj().T @ X[:, :n1]
        Y = X[0, :n1] - np.vstack([np.zeros(n1), np.cumsum(U[0, :, None] * P, axis=0)])
        for r, y in enumerate(Y):
            d = detect(y, g.prn, cfg.fs, g.doppler_hz, out["meta"]["code_delay"][g.prn])
            detected[r], peak[r] = d["detected"], d["peak_ratio"]
    return {"residual_db": residual, "gps_loss_db": gps_loss, "detected": detected, "peak_ratio": peak}


# ---------- randomized SVD ----------

def rsvd(X: np.ndarray, k: int, p: int, q: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Randomized SVD (Halko-Martinsson-Tropp): top-k left singular vectors (N x k) and values of X.

    Complex Gaussian Omega (K x (k+p)), Y = X Omega, q power iterations with QR re-orthonormalization at every
    step (Q <- qr(X qr(X^H Q))), then B = Q^H X and svd(B). Error of direction j ~ (s_{k+p+1} / s_j)^(2q+1).
    """
    N, K = X.shape
    ell = min(k + p, N)
    omega = (rng.standard_normal((K, ell)) + 1j * rng.standard_normal((K, ell))) / np.sqrt(2)
    Q, _ = np.linalg.qr(X @ omega)
    for _ in range(q):
        Z, _ = np.linalg.qr(X.conj().T @ Q)
        Q, _ = np.linalg.qr(X @ Z)
    Ub, s, _ = np.linalg.svd(Q.conj().T @ X, full_matrices=False)
    return (Q @ Ub)[:, :k], s[:k]
