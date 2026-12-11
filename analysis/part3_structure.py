"""Part 3 (p3_02): which sub-blocks of X are low rank, and down to which tolerance.

Layout (sim/build.py build_X): X[m*L + l, k] = S[m, k + L - 1 - l], S = simulate()["S"] (M x (K + L - 1) streams).
Rows m*L .. m*L + L - 1 are antenna m; tap l = 0 is the NEWEST sample. X_m[l, k] depends on k - l only: each
antenna block is TOEPLITZ as stored; reversing its rows gives the Hankel block H_m[j, k] = s_m[k + j].

Block types (p3_02):
  B1 antenna block X_m (L x K); B2 tile X_m[:, chunk] (L x K_b); B3 tap block X[l::L] (M x K, all antennas at tap l);
  B4 column block X[:, chunk] (N x K_b); B5 off-diagonal covariance block (X X^H / K)[m, m'] = X_m X_m'^H / K (L x L).
Noise level of a block: the MP upper edge sigma (sqrt(rows) + sqrt(cols)) for B1-B4 (sigma = 1: unit noise per
entry, sim.signals.noise); for B5 a level measured on a jammer-off run (noise_level_b5). The numerical rank at tau dB
counts singular values > level 10^(tau / 20); machine rank counts s > s_1 max(rows, cols) eps (numpy's default).
"""
import numpy as np
import scipy.linalg as sl

_F = {"check_finite": False}
TAUS_DB = (-20.0, -10.0, -3.0, 0.0, 3.0, 10.0)
KB = (256, 1024)


def antenna_block(X: np.ndarray, L: int, m: int) -> np.ndarray:
    return X[m * L:(m + 1) * L]


def tap_block(X: np.ndarray, L: int, l: int) -> np.ndarray:
    return X[l::L]


def toeplitz_block(s: np.ndarray, L: int, K: int) -> np.ndarray:
    """X_m rebuilt from one antenna stream s (length K + L - 1): X_m[l, k] = s[k + L - 1 - l]."""
    idx = np.arange(K)[None, :] + (L - 1 - np.arange(L))[:, None]
    return s[idx]


def layout_error(X: np.ndarray, S: np.ndarray, L: int) -> float:
    """max_m ||X_m - toeplitz_block(S[m])||_max / ||X_m||_max (0 if the layout is as documented)."""
    M, n = S.shape
    K = n - L + 1
    return max(float(np.abs(antenna_block(X, L, m) - toeplitz_block(S[m], L, K)).max()
                     / np.abs(antenna_block(X, L, m)).max()) for m in range(M))


def is_toeplitz_error(B: np.ndarray) -> float:
    """Largest deviation from constant diagonals, relative to max |B| (0 for an exact Toeplitz block)."""
    s = np.concatenate([B[::-1, 0], B[0, 1:]])            # s[L-1-l+k] = B[l, k] if Toeplitz
    L, K = B.shape
    return float(np.abs(B - toeplitz_block(s, L, K)).max() / np.abs(B).max())


def chunks(K: int, Kb: int) -> list[slice]:
    """Full, non-overlapping column chunks of width Kb (a remainder narrower than Kb is dropped)."""
    return [slice(i, i + Kb) for i in range(0, K - Kb + 1, Kb)]


def blocks(X: np.ndarray, M: int, L: int, kind: str, Kb: int | None = None) -> list[np.ndarray]:
    """All blocks of one type from X (or XJ). kind: B1, B2, B3, B4, B5."""
    K = X.shape[1]
    if kind == "B1":
        return [antenna_block(X, L, m) for m in range(M)]
    if kind == "B2":
        return [antenna_block(X, L, m)[:, c] for m in range(M) for c in chunks(K, Kb)]
    if kind == "B3":
        return [tap_block(X, L, l) for l in range(L)]
    if kind == "B4":
        return [X[:, c] for c in chunks(K, Kb)]
    if kind == "B5":
        Xm = [antenna_block(X, L, m) for m in range(M)]
        return [Xm[a] @ Xm[b].conj().T / K for a in range(M) for b in range(a + 1, M)]
    raise ValueError(f"unknown block kind {kind!r}")


def block_shape(kind: str, M: int, L: int, K: int, Kb: int | None = None) -> tuple[int, int]:
    return {"B1": (L, K), "B2": (L, Kb), "B3": (M, K), "B4": (M * L, Kb), "B5": (L, L)}[kind]


def mp_level(rows: int, cols: int, sigma: float = 1.0) -> float:
    """Noise level of a rows x cols block of unit-variance noise: the MP upper edge sigma (sqrt(rows) + sqrt(cols))."""
    return sigma * (np.sqrt(rows) + np.sqrt(cols))


def block_svals(B: np.ndarray) -> np.ndarray:
    return np.asarray(sl.svdvals(B, **_F), np.float64)


def machine_rank(s: np.ndarray, shape: tuple[int, int]) -> int:
    return int(np.sum(s > s[0] * max(shape) * np.finfo(np.float64).eps)) if s[0] > 0 else 0


def ranks_vs_tol(s: np.ndarray, level: float, taus_db=TAUS_DB) -> np.ndarray:
    """Numerical rank at each tau (dB relative to level)."""
    return np.array([int(np.sum(s > level * 10 ** (t / 20))) for t in taus_db])


def storage_ratio(k, rows: int, cols: int):
    """Storage (and matvec flops) of a rank-k factorization relative to the dense block: k (rows + cols) / (rows cols)."""
    return np.asarray(k, float) * (rows + cols) / (rows * cols)
