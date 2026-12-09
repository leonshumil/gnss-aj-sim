"""Assemble the space-time data matrix X from antenna streams."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .config import Config
from .rng import make_rngs
from .signals import gps_streams, jammer_streams, noise
from .truth import true_subspace


def build_X(S: np.ndarray, L: int) -> np.ndarray:
    """Stack Hankel blocks: X[m*L + l, k] = S[m, k + L - 1 - l], shape (M*L, K)."""
    M, n = S.shape
    W = sliding_window_view(S, L, axis=1)[:, :, ::-1]  # (M, K, L), last axis newest-first
    return W.transpose(0, 2, 1).reshape(M * L, n - L + 1)


def streams(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, float]]:
    """Jammer, GPS and noise antenna streams (each (M, K+L-1)) plus GPS code delays."""
    rngs = make_rngs(cfg)
    S_G, code_delay = gps_streams(cfg, rngs)
    S_W = noise(cfg.M, cfg.K + cfg.L - 1, rngs["noise"])
    return jammer_streams(cfg, rngs), S_G, S_W, code_delay


def simulate(cfg: Config, return_parts: bool = True, floor_db: float = 0.0) -> dict:
    """Simulate X = XJ + XG + XW with ground truth (frozen interface, see specs/00_context.md).

    floor_db sets the true-rank cutoff: keep jammer directions with sigma^2 > 10**(floor_db/10) * K.
    """
    S_J, S_G, S_W, code_delay = streams(cfg)
    S = S_J + S_G + S_W
    XJ = XG = XW = U_true = None
    if return_parts:
        XJ, XG, XW = (build_X(P, cfg.L) for P in (S_J, S_G, S_W))
        U_true = true_subspace(XJ, cfg.K, floor_db)
    meta = {"U_true": U_true, "r_true": None if U_true is None else U_true.shape[1],
            "code_delay": code_delay, "cfg": cfg, "floor_db": floor_db}
    return {"X": build_X(S, cfg.L), "XJ": XJ, "XG": XG, "XW": XW, "S": S, "meta": meta}
