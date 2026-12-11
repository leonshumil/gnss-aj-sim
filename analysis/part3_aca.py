"""Part 3 (p3_04): ACA compression of per-antenna tiles of X, and column subsampling (BBP-priced).

aca(A, tol, kmax) -> (Uf, Vf): partially pivoted ACA (Bebendorf) of a dense tile A (m x n), A ~ Uf @ Vf
  (m x k)(k x n). Step: residual row i (A[i] - Uf[i] Vf), pivot column j = argmax |row|, residual column, rank-1 term
  u v with v = row / row[j], u = residual column. The next row is argmax |u| over unused rows. A term is KEPT only
  if ||u|| ||v|| > tol (the term's size, comparable to a singular value), so the rank counts components above tol,
  like p3_02's numerical rank at tau. tol = tile noise level (p3_02 mp_level(L, K_b)) x 10^(tau / 20).
  Caveat (p3_04): ||u|| ||v|| is NOT a singular value. On pure noise a pivoted cross has ~||row|| ||col|| / |pivot|
  ~ 1.2x the MP level, and after a 60 dB jammer the leftover terms are 2-3x the level (cross-approximation leakage),
  so ACA keeps nearly full rank up to tau = +3 dB and compresses only above.
TileACAOp(X, M, L, Kb, tau_db): every antenna block X_m (L x K) cut into column tiles of width Kb (the last tile
  takes the remainder; Kb >= K: one tile = the whole block, B1), each ACA-compressed. An operator for krylov_ranked:
  shape, dtype, matmat, rmatmat, fro2 (exact, of X_tilde, from the small factor Grams). Also storage ratio, ranks.
sample_columns(X, K_s, rule, rng): column subsampling, i.e. sketching along K, not compression of a sub-block.
  Uniform or squared-column-norm sampling without replacement; norm sampling
  reweights columns by 1 / sqrt(K p_k) (uniform weight 1), the usual unbiased sketch.
"""
import numpy as np

from analysis.part3_structure import mp_level


def aca(A: np.ndarray, tol: float, kmax: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    m, n = A.shape
    kmax = min(m, n) if kmax is None else kmax
    us, vs = [], []
    used = np.zeros(m, bool)
    i = 0
    while len(us) < kmax and not used.all():
        used[i] = True
        row = A[i].copy()
        for u, v in zip(us, vs):
            row -= u[i] * v
        j = int(np.argmax(np.abs(row)))
        if abs(row[j]) == 0:                                  # row already reproduced: try another row
            i = int(np.argmax(~used))
            continue
        v = row / row[j]
        col = A[:, j].copy()
        for u, vv in zip(us, vs):
            col -= u * vv[j]
        if np.linalg.norm(col) * np.linalg.norm(v) <= tol:
            break
        us.append(col)
        vs.append(v)
        cand = np.where(used, -1.0, np.abs(col))
        i = int(np.argmax(cand))
    if not us:
        return np.zeros((m, 0), A.dtype), np.zeros((0, n), A.dtype)
    return np.array(us).T, np.array(vs)


def tile_slices(K: int, Kb: int) -> list[slice]:
    """Column tiles of width Kb covering 0..K-1; the remainder joins the last tile (Kb >= K: one tile)."""
    if Kb >= K:
        return [slice(0, K)]
    edges = list(range(0, K - Kb + 1, Kb))
    sl = [slice(e, e + Kb) for e in edges]
    sl[-1] = slice(edges[-1], K)
    return sl


class TileACAOp:
    """X_tilde: each antenna block's column tiles replaced by their ACA factors."""

    def __init__(self, X: np.ndarray, M: int, L: int, Kb: int, tau_db: float, sigma: float = 1.0):
        self.M, self.L = M, L
        self.shape, self.dtype = X.shape, X.dtype
        K = X.shape[1]
        self.tiles = tile_slices(K, Kb)
        self.factors = []                                      # [(m, slice, Uf, Vf)]
        for m in range(M):
            for c in self.tiles:
                A = X[m * L:(m + 1) * L, c]
                tol = mp_level(L, A.shape[1], sigma) * 10 ** (tau_db / 20)
                Uf, Vf = aca(A, tol)
                self.factors.append((m, c, Uf, Vf))

    @property
    def ranks(self) -> list[int]:
        return [f[2].shape[1] for f in self.factors]

    def storage_ratio(self) -> float:
        dense = self.shape[0] * self.shape[1]
        return sum(Uf.size + Vf.size for _, _, Uf, Vf in self.factors) / dense

    def matmat(self, V: np.ndarray) -> np.ndarray:
        L = self.L
        out = np.zeros((self.shape[0], V.shape[1]), dtype=np.result_type(self.dtype, V.dtype))
        for m, c, Uf, Vf in self.factors:
            if Uf.shape[1]:
                out[m * L:(m + 1) * L] += Uf @ (Vf @ V[c])
        return out

    def rmatmat(self, U: np.ndarray) -> np.ndarray:
        L = self.L
        out = np.zeros((self.shape[1], U.shape[1]), dtype=np.result_type(self.dtype, U.dtype))
        for m, c, Uf, Vf in self.factors:
            if Uf.shape[1]:
                out[c] += Vf.conj().T @ (Uf.conj().T @ U[m * L:(m + 1) * L])
        return out

    def fro2(self) -> float:
        """||X_tilde||_F^2 = sum over tiles of trace((Uf^H Uf)(Vf Vf^H)) (exact, small k x k products)."""
        return float(sum(np.real(np.sum((Uf.conj().T @ Uf) * (Vf @ Vf.conj().T).T)) for _, _, Uf, Vf in self.factors))

    def dense(self) -> np.ndarray:
        L = self.L
        out = np.zeros(self.shape, dtype=self.dtype)
        for m, c, Uf, Vf in self.factors:
            out[m * L:(m + 1) * L, c] = Uf @ Vf
        return out


def sample_columns(X: np.ndarray, K_s: int, rule: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(X[:, S] reweighted, S). rule: "uniform" (weights 1) or "norm" (p_k ~ ||x_k||^2, weights 1 / sqrt(K p_k))."""
    K = X.shape[1]
    if rule == "uniform":
        S = np.sort(rng.choice(K, K_s, replace=False))
        return X[:, S], S
    if rule == "norm":
        p = np.einsum("ij,ij->j", X.real, X.real) + np.einsum("ij,ij->j", X.imag, X.imag)
        p = p / p.sum()
        S = np.sort(rng.choice(K, K_s, replace=False, p=p))
        return X[:, S] / np.sqrt(K * p[S]), S
    raise ValueError(f"rule must be uniform or norm, not {rule!r}")
