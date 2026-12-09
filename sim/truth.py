"""Ground-truth jammer subspace from the noise-free jammer matrix."""
import numpy as np


def true_subspace(XJ: np.ndarray, K: int, floor_db: float = 0.0) -> np.ndarray:
    """Left singular vectors of XJ with sigma_i^2 > 10**(floor_db/10) * K (above one noise direction), (N, r)."""
    U, s, _ = np.linalg.svd(XJ, full_matrices=False)
    return U[:, s ** 2 > 10 ** (floor_db / 10) * K]
