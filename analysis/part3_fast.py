"""Part 3 (p3_03): exact fast products with X from its block-Toeplitz structure (no approximation).

Layout (p3_02, sim/build.py): X[m*L + l, k] = s_m[k + L - 1 - l], s_m = S[m] (length K + L - 1).
HankelOp(S, L) (the spec's name; the stored blocks are Toeplitz, the row-reversed ones Hankel) is the operator
krylov_ranked (p3_01) takes: shape, dtype, matmat, rmatmat, fro2. FFT length n = next_fast_len(K + L - 1);
FFT(s_m) is precomputed once per X. scipy.fft with workers=1.
  X_m V:    (X_m v)[l] = sum_k s_m[k + c] v[k], c = L - 1 - l: a correlation. W = FFT(conj V) once (b FFTs), then per
            antenna IFFT(S_m conj(W)) and keep c = L-1 .. 0 (M b inverse FFTs). No wrap-around: k + c <= K + L - 2 < n.
  X^H U:    (X_m^H u)[k] = conj(z_m[k + L - 1]), z_m = s_m * conj(u_m) (linear convolution): FFT of each zero-padded
            conj(u_m) (M b FFTs), multiply by S_m, SUM over antennas in frequency, b inverse FFTs; read
            k + L - 1 for k = 0..K-1 (the wrap of the length K + 2L - 2 convolution lands below index L - 1).
  fro2:     sum_m sum_l (P_m[K + L - 1 - l] - P_m[L - 1 - l]), P_m prefix sums of |s_m|^2: O(M (K + L)).
hankel_gram(S, L) = X X^H / K (as methods._gram), from lag-wise prefix sums:
  G[(m,l),(m',l')] = sum_k s_m[k + a] conj(s_m'[k + a']), a = L-1-l, a' = L-1-l'. For each lag d = a - a' and all
  antenna pairs at once, p_d[i] = s_m[i] conj(s_m'[i - d]) and its prefix sums Q_d; G = Q_d[a + K] - Q_d[a]
  (indices shifted to the valid range). O(M^2 (2L - 1) (K + L)) instead of O(M^2 L^2 K) (herk).
"""
import numpy as np
import scipy.fft as sfft
import scipy.linalg as sl

from analysis.part1_rank_rule import estimate_rank

_F = {"check_finite": False}


class HankelOp:
    """X (M L x K) given by its antenna streams S (M x (K + L - 1)), as an operator for krylov_ranked."""

    def __init__(self, S: np.ndarray, L: int, workers: int = 1):
        S = np.ascontiguousarray(S)
        self.S, self.L, self.workers = S, L, workers
        self.M, ns = S.shape
        self.K = ns - L + 1
        self.shape = (self.M * L, self.K)
        self.dtype = S.dtype
        self.n = sfft.next_fast_len(self.K + L - 1)
        self.S_hat = sfft.fft(S, n=self.n, axis=1, workers=workers)          # (M, n), once per X
        self._fro2 = None

    def matmat(self, V: np.ndarray) -> np.ndarray:
        """X V, V: K x b -> M L x b."""
        L, K, n = self.L, self.K, self.n
        V = V.reshape(K, -1)
        Wc = np.conj(sfft.fft(np.conj(V), n=n, axis=0, workers=self.workers))   # conj FFT(conj v): n x b
        out = np.empty((self.M * L, V.shape[1]), dtype=np.result_type(self.dtype, V.dtype))
        for m in range(self.M):
            corr = sfft.ifft(self.S_hat[m][:, None] * Wc, axis=0, workers=self.workers)   # corr[c] = sum s[k+c] v[k]
            out[m * L:(m + 1) * L] = corr[L - 1::-1]                                    # l = 0..L-1 <-> c = L-1..0
        return out

    def rmatmat(self, U: np.ndarray) -> np.ndarray:
        """X^H U, U: M L x b -> K x b (a new array)."""
        L, K, n = self.L, self.K, self.n
        U = U.reshape(self.M * L, -1)
        acc = np.zeros((n, U.shape[1]), dtype=np.result_type(self.dtype, U.dtype))
        for m in range(self.M):
            acc += self.S_hat[m][:, None] * sfft.fft(np.conj(U[m * L:(m + 1) * L]), n=n, axis=0, workers=self.workers)
        z = sfft.ifft(acc, axis=0, workers=self.workers)
        return np.ascontiguousarray(np.conj(z[L - 1:L - 1 + K]))

    def fro2(self) -> float:
        if self._fro2 is None:
            L, K = self.L, self.K
            P = np.concatenate([np.zeros((self.M, 1)), np.cumsum(np.abs(self.S) ** 2, axis=1)], axis=1)
            hi = K + L - 1 - np.arange(L)                    # tap l covers s[L-1-l .. K+L-2-l]
            lo = L - 1 - np.arange(L)
            self._fro2 = float(np.sum(P[:, hi] - P[:, lo]))
        return self._fro2

    def dense(self) -> np.ndarray:
        """X itself (for tests and checks)."""
        idx = np.arange(self.K)[None, :] + (self.L - 1 - np.arange(self.L))[:, None]
        return self.S[:, idx].reshape(self.M * self.L, self.K)


def hankel_gram(S: np.ndarray, L: int) -> np.ndarray:
    """C = X X^H / K (full Hermitian N x N, N = M L) from the antenna streams S (M x (K + L - 1))."""
    M, ns = S.shape
    K = ns - L + 1
    G = np.empty((M, L, M, L), dtype=S.dtype)              # G[m, l, m', l']
    a = L - 1 - np.arange(L)                                # start index of tap l
    Sc = np.conj(S)
    for d in range(-(L - 1), L):                            # d = a - a' = l' - l
        lo, hi = max(0, d), ns + min(0, d)                  # i with 0 <= i < ns and 0 <= i - d < ns
        p = S[:, None, lo:hi] * Sc[None, :, lo - d:hi - d]   # (M, M, hi - lo): s_m[i] conj(s_m'[i - d])
        Q = np.zeros((M, M, hi - lo + 1), dtype=S.dtype)
        np.cumsum(p, axis=2, out=Q[:, :, 1:])
        for l in range(L):                                  # pairs (l, l') with l' = l + d
            lp = l + d
            if not 0 <= lp < L:
                continue
            i0 = a[l] - lo                                  # sum over i = a .. a + K - 1
            G[:, l, :, lp] = Q[:, :, i0 + K] - Q[:, :, i0]
    return G.reshape(M * L, M * L) / K


def evd_ranked_gram(C: np.ndarray, K: int, cfg_like=None, **rank_opts) -> tuple[int, np.ndarray]:
    """The evd pipeline (find_U_ranked "evd") on a given C = X X^H / K: eigh (heevd), s = sqrt(K max(lambda, 0)),
    r = estimate_rank(s=s), U = top r eigenvectors."""
    w, V = sl.eigh(C, lower=False, driver="evd", **_F)
    w, V = w[::-1], V[:, ::-1]
    s = np.sqrt(K * np.clip(w, 0, None))
    N = C.shape[0]
    r = estimate_rank(_Shape(N, K), cfg_like, s=np.asarray(s, np.float64), **rank_opts)
    return r, V[:, :r]


class _Shape:
    """estimate_rank reads only X.shape when s is given: a stand-in that avoids allocating an N x K array."""

    def __init__(self, N: int, K: int):
        self.shape = (N, K)
