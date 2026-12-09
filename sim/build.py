"""Assemble the space-time data matrix X from antenna streams."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .config import Config
from .rng import make_rngs
from .signals import gps_streams, jammer_streams, noise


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
