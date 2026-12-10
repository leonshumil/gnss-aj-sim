"""Part 2: five ways to find the jammer subspace U (N x r) of X, and the projection that removes it.

find_U(X, r, method, **opts) -> (U, info). U has orthonormal columns and the dtype of X (no silent upcast).
info = {method, opts, passes, matvecs, time_s}:
  passes  = full passes over X,
  matvecs = columns multiplied by X or X^H (None for the dense factorizations svd / evd / rrqr),
  time_s  = perf_counter time of the core work.
"""
from time import perf_counter

import numpy as np
import scipy.linalg

from sim.metrics import project as _sim_project

METHODS = ("svd", "evd", "rsvd", "krylov", "rrqr")


def project(U: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Y = X - U (U^H X), never forming the N x N projector (sim.metrics.project with the arguments swapped)."""
    return _sim_project(X, U)


def _gaussian(K: int, b: int, dtype, seed) -> np.ndarray:
    """Complex Gaussian K x b test matrix in the dtype of X."""
    rng = np.random.default_rng(seed)
    G = (rng.standard_normal((K, b)) + 1j * rng.standard_normal((K, b))) / np.sqrt(2)
    return G.astype(dtype, copy=False)


def _svd(X, r):
    """Tall-skinny QR: X^H = Q R (economic), svd(R^H) = Ub S Vb^H, so X = Ub S (Q Vb)^H."""
    _, R = np.linalg.qr(X.conj().T)
    Ub, _, _ = np.linalg.svd(R.conj().T)
    return Ub[:, :r], {"passes": 1, "matvecs": None}


def _evd(X, r):
    """C = X X^H / K, eigh (ascending), top r. Forming C squares the condition number: this is the point."""
    C = X @ X.conj().T / X.shape[1]
    _, V = np.linalg.eigh(C)
    return V[:, ::-1][:, :r], {"passes": 1, "matvecs": None}


def _rsvd(X, r, p=10, q=2, seed=0):
    """Halko-Martinsson-Tropp with q power steps, QR after every half-step. Local (common.rsvd draws Omega in
    complex128, which would upcast complex64 X)."""
    N, K = X.shape
    b = r + p
    Q, _ = np.linalg.qr(X @ _gaussian(K, b, X.dtype, seed))
    for _ in range(q):
        Z, _ = np.linalg.qr(X.conj().T @ Q)
        Q, _ = np.linalg.qr(X @ Z)
    Ub, _, _ = np.linalg.svd(Q.conj().T @ X, full_matrices=False)
    return Q @ Ub[:, :r], {"passes": 2 * q + 2, "matvecs": b * (2 * q + 2)}


def _krylov(X, r, p=10, q=2, seed=0, half_qr=False):
    """Block Krylov (Musco & Musco 2015): span[Y0, (XX^H) Y0, ..., (XX^H)^q Y0], Y0 = X Omega, block b = r + p.
    XX^H is applied as X (X^H Y). Each new block is orthogonalized against all earlier blocks by block
    Gram-Schmidt, twice, then QR'd. Then B = Q^H X, svd(B).
    half_qr=True QR-orthonormalizes X^H Y before multiplying by X (same span in exact arithmetic): the product
    then rounds at eps s_1 instead of eps s_1^2 (p2_03). Default False keeps p2_02 results unchanged."""
    N, K = X.shape
    b = r + p
    if b * (q + 1) > N:
        raise ValueError(f"krylov: b (q+1) = {b} x {q + 1} = {b * (q + 1)} > N = {N}")
    Qb, _ = np.linalg.qr(X @ _gaussian(K, b, X.dtype, seed))
    blocks = [Qb]
    for _ in range(q):
        Z = X.conj().T @ blocks[-1]
        if half_qr:
            Z, _ = np.linalg.qr(Z)
        W = X @ Z
        for _ in range(2):
            for B in blocks:
                W = W - B @ (B.conj().T @ W)
        Qb, _ = np.linalg.qr(W)
        blocks.append(Qb)
    Q = np.hstack(blocks)
    Ub, _, _ = np.linalg.svd(Q.conj().T @ X, full_matrices=False)
    return Q @ Ub[:, :r], {"passes": 2 * q + 2, "matvecs": b + 2 * b * q + b * (q + 1)}


def _rrqr(X, r):
    """Column-pivoted QR of X; U = first r columns of Q. scipy runs the full factorization (~N^2 K);
    a version stopped after r steps would cost ~N K r."""
    Q, _, _ = scipy.linalg.qr(X, mode="economic", pivoting=True)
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
