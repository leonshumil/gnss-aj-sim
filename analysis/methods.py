"""Part 2: five ways to find the jammer subspace U (N x r) of X, and the projection that removes it.

find_U(X, r, method, **opts) -> (U, info). U has orthonormal columns and the dtype of X.
info = {method, opts, passes, matvecs, time_s}:
  passes  = full passes over X,
  matvecs = columns multiplied by X or X^H (None for the dense factorizations svd / evd / rrqr),
  time_s  = perf_counter time of the core work.
find_U_ranked(X, method, cfg_like=None, **rank_opts) -> (r, U, info): rank and U from ONE factorization
(svd and evd only); rsvd and krylov need estimate_rank separately.

Precision (p2_04b): every factorization is scipy.linalg (LAPACK in the dtype of X). numpy.linalg qr / svd / eigh
compute complex64 in complex128 and cast back, a hidden upcast that find_U's dtype check cannot see.
No wasted work (p2_04b): R factors come from geqrf without forming Q; the Rayleigh-Ritz step uses
qr(B^H) -> R, then svd of the small R^H (only Ub is needed); X^H Q is computed as (Q^H X)^H, so X is never
conjugate-copied. evd forms X X^H with BLAS herk (half the flops of a GEMM, ~N^2 extra memory): since p2_04b
step 2 it replaces the numpy GEMM on a conjugate copy; this moved evd's U by ~6e-9 rad at the default scenario,
which is evd's own rounding sensitivity (eps kappa^2), so the evd results of p2_02 / p2_03 were rerun.
"""
from time import perf_counter

import numpy as np
import scipy.linalg as sl
from scipy.linalg import get_blas_funcs

from sim.metrics import project as _sim_project

METHODS = ("svd", "evd", "rsvd", "krylov", "rrqr")
_F = {"check_finite": False}


def project(U: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Y = X - U (U^H X), never forming the N x N projector (sim.metrics.project with the arguments swapped)."""
    return _sim_project(X, U)


def _gaussian(K: int, b: int, dtype, seed) -> np.ndarray:
    """Complex Gaussian K x b test matrix in the dtype of X."""
    rng = np.random.default_rng(seed)
    G = (rng.standard_normal((K, b)) + 1j * rng.standard_normal((K, b))) / np.sqrt(2)
    return G.astype(dtype, copy=False)


def _r_factor(A: np.ndarray) -> np.ndarray:
    """Economic R (n x n) of a tall m x n A, without forming Q. A is overwritten (pass a temporary)."""
    return sl.qr(A, mode="raw", overwrite_a=True, **_F)[1]  # mode "raw": ((qr, tau), economic R)


def _orth(A: np.ndarray) -> np.ndarray:
    """Economic Q of A (overwritten)."""
    return sl.qr(A, mode="economic", overwrite_a=True, **_F)[0]


def _hT(Q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """X^H Q computed as (Q^H X)^H: conjugates the small Q, never X. Returns a K x b view (F-ordered)."""
    return (Q.conj().T @ X).conj().T


def _ritz(Q: np.ndarray, X: np.ndarray, r: int) -> np.ndarray:
    """Top-r left singular vectors of X restricted to span(Q): B = Q^H X, B^H = Q_B R, svd(R^H) = Ub S Vb^H."""
    R = _r_factor((Q.conj().T @ X).conj().T)
    Ub = sl.svd(R.conj().T, **_F)[0]
    return Q @ Ub[:, :r]


def _svd_full(X):
    """Tall-skinny QR: X^H = Q R, svd(R^H) = Ub S Vb^H, so X = Ub S (Q Vb)^H. Returns Ub (N x N) and s (all N)."""
    R = _r_factor(X.conj().T)                              # the conjugate copy of X is QR'd in place
    Ub, s, _ = sl.svd(R.conj().T, **_F)
    return Ub, s


def _svd(X, r):
    return _svd_full(X)[0][:, :r], {"passes": 1, "matvecs": None}


def _gram(X: np.ndarray) -> np.ndarray:
    """Upper triangle of C = X X^H / K by BLAS herk in the dtype of X, without copying X: herk on the F-ordered view
    X^T with trans = C gives conj(X X^H) / K; its conjugate (N x N, cheap) is C."""
    herk = get_blas_funcs("herk", (X,))
    return herk(1.0 / X.shape[1], X.T, trans=2, lower=0).conj()


def _evd_full(X):
    """C = X X^H / K (herk, upper triangle), eigh (LAPACK heevd). Returns V (descending) and lambda (descending)."""
    w, V = sl.eigh(_gram(X), lower=False, driver="evd", **_F)
    return V[:, ::-1], w[::-1]


def _evd(X, r):
    """Forming C squares the condition number: this is the point."""
    return _evd_full(X)[0][:, :r], {"passes": 1, "matvecs": None}


def _rsvd(X, r, p=10, q=2, seed=0):
    """Halko-Martinsson-Tropp with q power steps, QR after every half-step. Local (common.rsvd draws Omega in
    complex128, which would upcast complex64 X)."""
    N, K = X.shape
    b = r + p
    Q = _orth(X @ _gaussian(K, b, X.dtype, seed))
    for _ in range(q):
        Z = _orth(_hT(Q, X))
        Q = _orth(X @ Z)
    return _ritz(Q, X, r), {"passes": 2 * q + 2, "matvecs": b * (2 * q + 2)}


def _krylov(X, r, p=10, q=2, seed=0, half_qr=False):
    """Block Krylov (Musco & Musco 2015): span[Y0, (XX^H) Y0, ..., (XX^H)^q Y0], Y0 = X Omega, block b = r + p.
    XX^H is applied as X (X^H Y). Each new block is orthogonalized against all earlier blocks by block
    Gram-Schmidt, twice, then QR'd. Then Rayleigh-Ritz on B = Q^H X.
    half_qr=True QR-orthonormalizes X^H Y before multiplying by X (same span in exact arithmetic): the product
    then rounds at eps s_1 instead of eps s_1^2 (p2_03). Default False keeps p2_02 results unchanged."""
    N, K = X.shape
    b = r + p
    if b * (q + 1) > N:
        raise ValueError(f"krylov: b (q+1) = {b} x {q + 1} = {b * (q + 1)} > N = {N}")
    blocks = [_orth(X @ _gaussian(K, b, X.dtype, seed))]
    for _ in range(q):
        Z = _hT(blocks[-1], X)
        if half_qr:
            Z = _orth(Z)
        W = X @ Z
        for _ in range(2):
            for B in blocks:
                W = W - B @ (B.conj().T @ W)
        blocks.append(_orth(W))
    return _ritz(np.hstack(blocks), X, r), {"passes": 2 * q + 2, "matvecs": b + 2 * b * q + b * (q + 1)}


def _rrqr(X, r):
    """Column-pivoted QR of X; U = first r columns of Q. scipy runs the full factorization (~N^2 K);
    a version stopped after r steps would cost ~N K r."""
    Q, _, _ = sl.qr(X, mode="economic", pivoting=True, **_F)
    return Q[:, :r], {"passes": 1, "matvecs": None}


_IMPL = {"svd": _svd, "evd": _evd, "rsvd": _rsvd, "krylov": _krylov, "rrqr": _rrqr}


def find_U(X: np.ndarray, r: int, method: str, **opts) -> tuple[np.ndarray, dict]:
    """U (N x r, orthonormal, dtype of X) spanning the estimated jammer subspace, and info about the work."""
    if method not in _IMPL:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    t0 = perf_counter()
    U, info = _IMPL[method](X, r, **opts)
    t = perf_counter() - t0
    assert U.dtype == X.dtype, f"{method} upcast {X.dtype} -> {U.dtype}"
    return U, {"method": method, "opts": opts, **info, "time_s": t}


def find_U_ranked(X: np.ndarray, method: str, cfg_like=None, **rank_opts) -> tuple[int, np.ndarray, dict]:
    """Rank and U from one factorization: svd (one TSQR) or evd (one eigh, s = sqrt(K lambda)).
    r = estimate_rank(X, cfg_like, s=s, **rank_opts) on those singular values, U = the top r vectors."""
    from analysis.part1_rank_rule import estimate_rank    # local: part1 is frozen, keep the import graph one-way
    t0 = perf_counter()
    if method == "svd":
        V, s = _svd_full(X)
    elif method == "evd":
        V, w = _evd_full(X)
        s = np.sqrt(X.shape[1] * np.clip(w, 0, None))
    else:
        raise ValueError(f"find_U_ranked: method must be svd or evd, not {method!r}")
    r = estimate_rank(X, cfg_like, s=np.asarray(s, np.float64), **rank_opts)
    U = V[:, :r]
    t = perf_counter() - t0
    assert U.dtype == X.dtype, f"{method} upcast {X.dtype} -> {U.dtype}"
    return r, U, {"method": method, "opts": rank_opts, "passes": 1, "matvecs": None, "time_s": t}
