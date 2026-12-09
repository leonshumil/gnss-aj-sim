"""Ground-truth jammer subspace from the noise-free jammer matrix."""
import numpy as np


def gram_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left singular vectors and values of X (descending) via eigh(X X^H): fast for N << K.

    Exact up to rounding for sigma_i above ~1e-8 sigma_1 (everything at or above the noise floor); smaller
    values sit at that floor. About 20x faster than np.linalg.svd at N = 128, K = 1e5.
    """
    w, V = np.linalg.eigh(X @ X.conj().T)
    return V[:, ::-1], np.sqrt(np.clip(w[::-1], 0, None))


def true_subspace(XJ: np.ndarray, K: int, floor_db: float = 0.0) -> np.ndarray:
    """Left singular vectors of XJ with sigma_i^2 > 10**(floor_db/10) * K (above one noise direction), (N, r)."""
    U, s = gram_svd(XJ)
    return U[:, s ** 2 > 10 ** (floor_db / 10) * K]
