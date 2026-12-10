"""Ground-truth jammer subspace from the noise-free jammer matrix."""
import numpy as np

TSQR_MIN_BLOCK = 2048  # rows per block; ~4 MB blocks at N = 128 stay in cache (9x faster than one big QR)


def gram_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left singular vectors and values of X (descending) via eigh(X X^H): fast for N << K.

    Exact up to rounding for sigma_i above ~1e-8 sigma_1 (everything at or above the noise floor); smaller
    values sit at that floor. About 20x faster than np.linalg.svd at N = 128, K = 1e5.
    """
    w, V = np.linalg.eigh(X @ X.conj().T)
    return V[:, ::-1], np.sqrt(np.clip(w[::-1], 0, None))


def tsqr_r(A: np.ndarray) -> np.ndarray:
    """R factor of a tall-skinny A (K x N) by blocked TSQR: QR of row blocks, then QR of the stacked R's."""
    b = max(TSQR_MIN_BLOCK, 16 * A.shape[1])
    if A.shape[0] <= b:
        return np.linalg.qr(A, mode="r")
    return np.linalg.qr(np.vstack([np.linalg.qr(A[i:i + b], mode="r") for i in range(0, A.shape[0], b)]), mode="r")


def qr_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left singular vectors and values of a wide X (N x K) via X^H = QR, so X = R^H Q^H and svd(R^H) gives them.

    Backward stable like a full SVD (it never forms X X^H, which would square the condition number), and Q
    (K x N) is never built: only the small N x N R is kept.
    """
    U, s, _ = np.linalg.svd(tsqr_r(X.conj().T).conj().T, full_matrices=False)
    return U, s


def true_subspace(XJ: np.ndarray, K: int, floor_db: float = 0.0) -> np.ndarray:
    """Left singular vectors of XJ with sigma_i^2 > 10**(floor_db/10) * K (above one noise direction), (N, r).

    Computed by tall-skinny QR of XJ^H and an SVD of the N x N factor (qr_svd); this avoids forming XJ XJ^H,
    whose condition number is kappa(XJ)^2.
    """
    U, s = qr_svd(XJ)
    return U[:, s ** 2 > 10 ** (floor_db / 10) * K]
