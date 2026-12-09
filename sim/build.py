"""Assemble the space-time data matrix X from antenna streams."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def build_X(S: np.ndarray, L: int) -> np.ndarray:
    """Stack Hankel blocks: X[m*L + l, k] = S[m, k + L - 1 - l], shape (M*L, K)."""
    M, n = S.shape
    W = sliding_window_view(S, L, axis=1)[:, :, ::-1]  # (M, K, L), last axis newest-first
    return W.transpose(0, 2, 1).reshape(M * L, n - L + 1)
