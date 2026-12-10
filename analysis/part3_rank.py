"""Part 3 (p3_01): rank AND U from one block Krylov run, without a full SVD of X.

krylov_ranked(A, b=32, q=2, p=10, seed=0, fro2_value=None, **rule_opts) -> (r_hat, U, info)
  A is X (N x K ndarray) or any linear operator with .shape, .dtype, .matmat(Z) = X Z (K x b -> N x b),
  .rmatmat(Y) = X^H Y (N x b -> K x b; must return a NEW array, it is overwritten by the QRs) and the squared
  Frobenius norm as .fro2 (float or callable) or as fro2_value (p3_03 / p3_04 plug in fast matvecs this way;
  a scipy LinearOperator works with fro2_value). X itself is wrapped in DenseOp: the same products as Part 2.
  1. One block Krylov run, block b (r unknown, so b = r_max + p), q = 2, half_qr: the same basis as
     methods.find_U(X, b - p, "krylov", p=p, q=q, seed=seed, half_qr=True), rebuilt here from the frozen Part 2
     helpers because find_U's info does not expose the Ritz values. Rayleigh-Ritz: B^H = (Q^H X)^H = Q_B R,
     svd(R^H) = Ub Theta Vb^H. theta (m = b (q + 1) values, descending) are Ritz SINGULAR values of X
     (same units as svals(X)); the Ritz vectors are Q Ub.
  2. Noise level from fro2 = ||X||_F^2 (one pass), fixed point from k = 0:
        sigma2 = (fro2 - sum_{i<=k} theta_i^2) / ((N - k) K)
        k      = #{theta_i > (1 + margin) sqrt(sigma2) sqrt(K) mp_edge(N / K)}
     until k is stable. margin = db_margin(gps_margin_db(cfg_like, gps_snr_max_db, buffer_db)) and the count is
     analysis.part1_rank_rule.mp_count's test: the same threshold estimate_rank applies to svals(X).
  3. r_hat = k, U = the first r_hat Ritz vectors. If r_hat >= b - p the block may be too small: `saturated`,
     b doubles (capped at N // (q + 1)) and the run is repeated.
Interlacing: theta_i <= sigma_i(X) for every i (Ritz values of a subspace), so with the same sigma2 the Ritz count
can only UNDERcount estimate_rank's count, never overcount it. sigma2 itself is not the median-based sigma_hat of
estimate_rank: it holds the GPS power and any jammer power left below the threshold (biased high, never low,
given accurate theta), which again can only lower the count.
Breakdown (inherited from methods._krylov, frozen): when the Krylov space is (nearly) invariant, e.g. an exactly
flat noise bulk, a new block is roundoff after Gram-Schmidt, its QR normalizes that roundoff, Q stops being
orthonormal and the Ritz values can EXCEED sigma_i (interlacing lost). Real X has full-rank random noise; info
reports orth_loss = ||Q^H Q - I||_2 when check=True (off by default: not part of the timed work).
Precision: sigma2 subtracts sum theta^2 (~ the jammer power) from fro2, and the noise is ~1 / JNR of fro2, so the
error of sigma2 is ~ eps * JNR (eps of the Ritz values, i.e. of X's dtype). complex128: fine at 100 dB (p3_01 E2).
complex64 (p3_01 side check, 5 seeds): fine at 40 dB, sigma2 off by -54..+84 % at 60 dB (rank off by 1 on 3/5 seeds),
negative or 1e3-1e4 % off from 80 dB. A non-positive sigma2 (that, or a breakdown above) raises FloatingPointError
instead of returning a rank near N.
sigma2_mode="residual" (p3_07 C) avoids that subtraction: bulk energy(k) = ||X - Q Q^H X||_F^2 + sum_{i>k} theta_i^2,
Q = the whole Krylov basis (all m Ritz vectors; Q^H X has singular values theta, so in exact arithmetic this equals
fro2 - sum_{i<=k} theta_i^2), the theta tail summed from the small end. The residual is formed entrywise, whose
rounding is ~eps * sqrt(JNR) per entry instead of eps * JNR for the energy. Cost: one extra pass (dense X: X - Q (Q^H X);
operator: X^H (I - Q Q^H), N columns). Default stays "fro".
"""
from time import perf_counter

import numpy as np
import scipy.linalg as sl

from analysis.common import mp_edge
from analysis.methods import _gaussian, _hT, _orth, _r_factor      # frozen Part 2 helpers (import only)
from analysis.part1_rank_rule import BUFFER_DB, GPS_SNR_MAX_DB, db_margin, gps_margin_db

_F = {"check_finite": False}
_RULE_KEYS = {"cfg_like", "gps_snr_max_db", "buffer_db", "margin_db"}


def rule_margin(N: int, cfg_like=None, gps_snr_max_db: float = GPS_SNR_MAX_DB, buffer_db: float = BUFFER_DB,
                margin_db: float | None = None) -> tuple[float, float]:
    """(margin_db, linear margin) exactly as estimate_rank picks them."""
    if cfg_like is not None:
        assert cfg_like.M * cfg_like.L == N, f"cfg_like has N = {cfg_like.M * cfg_like.L}, X has {N} rows"
    m = gps_margin_db(cfg_like, gps_snr_max_db, buffer_db) if margin_db is None else margin_db
    return m, db_margin(m)


class DenseOp:
    """X as an operator: matmat(Z) = X Z, rmatmat(Y) = X^H Y computed as (Y^H X)^H (X never conjugate-copied,
    methods._hT), fro2 = ||X||_F^2. Exactly the products of methods._krylov."""

    def __init__(self, X: np.ndarray):
        self.X, self.shape, self.dtype = X, X.shape, X.dtype

    def matmat(self, Z: np.ndarray) -> np.ndarray:
        return self.X @ Z

    def rmatmat(self, Y: np.ndarray) -> np.ndarray:
        return _hT(Y, self.X)

    def fro2(self) -> float:
        return fro2(self.X)


def as_operator(A, fro2_value: float | None = None):
    """(operator, ||X||_F^2) from an ndarray or an operator (see the module docstring)."""
    if isinstance(A, np.ndarray):
        op = DenseOp(A)
    else:
        missing = [a for a in ("shape", "dtype", "matmat", "rmatmat") if not hasattr(A, a)]
        if missing:
            raise TypeError(f"krylov_ranked: operator lacks {missing}")
        op = A
    if fro2_value is None:
        f = getattr(op, "fro2", None)
        if f is None:
            raise TypeError("krylov_ranked: give ||X||_F^2 as op.fro2 or fro2_value")
        fro2_value = f() if callable(f) else f
    return op, float(fro2_value)


def krylov_ritz(A, b: int, q: int = 2, seed=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block Krylov basis Q (N x b (q + 1)) as methods._krylov(half_qr=True), then Rayleigh-Ritz as methods._ritz.
    A: ndarray X or operator. Returns theta (descending Ritz singular values, float64), Q, Ub (Ritz vectors Q @ Ub)."""
    op = DenseOp(A) if isinstance(A, np.ndarray) else A
    N, K = op.shape
    if b * (q + 1) > N:
        raise ValueError(f"krylov_ritz: b (q+1) = {b} x {q + 1} = {b * (q + 1)} > N = {N}")
    blocks = [_orth(op.matmat(_gaussian(K, b, op.dtype, seed)))]
    for _ in range(q):
        W = op.matmat(_orth(op.rmatmat(blocks[-1])))
        for _ in range(2):
            for B in blocks:
                W = W - B @ (B.conj().T @ W)
        blocks.append(_orth(W))
    Q = np.hstack(blocks)
    R = _r_factor(op.rmatmat(Q))
    Ub, theta, _ = sl.svd(R.conj().T, **_F)
    return np.asarray(theta, np.float64), Q, Ub


def orth_loss(Q: np.ndarray) -> float:
    return float(np.linalg.norm(Q.conj().T @ Q - np.eye(Q.shape[1]), 2))


def fro2(X: np.ndarray) -> float:
    """||X||_F^2 by one BLAS dot (accumulated in float64 also for complex64 X: the upcast copy is O(NK))."""
    x = X.reshape(-1) if X.dtype == np.complex128 else X.reshape(-1).astype(np.complex128)
    return float(np.vdot(x, x).real)


def noise_fixed_point(theta: np.ndarray, f2: float, N: int, K: int, margin: float,
                      max_iter: int = 50, residual: float | None = None) -> tuple[int, float, int, bool]:
    """Fixed point of (k, sigma2) from k = 0. Returns k, sigma2 (at that k), iterations, converged.
    residual=None: bulk energy(k) = f2 - sum_{i<=k} theta_i^2 ("fro"). residual = ||X - Q Q^H X||_F^2: bulk energy(k)
    = residual + sum_{i>k} theta_i^2 ("residual", no cancellation; f2 unused)."""
    unit = (1 + margin) * np.sqrt(K) * mp_edge(N / K)
    if residual is None:
        cum = np.concatenate(([0.0], np.cumsum(theta ** 2)))
        bulk = f2 - cum
    else:
        tail = np.concatenate((np.cumsum((theta ** 2)[::-1])[::-1], [0.0]))      # tail[k] = sum_{i>=k} (0-based)
        bulk = residual + tail
    k = 0
    for it in range(1, max_iter + 1):
        sigma2 = bulk[k] / ((N - k) * K)
        k_new = int(np.sum(theta > unit * np.sqrt(max(sigma2, 0.0))))
        if k_new == k:
            return k, float(sigma2), it, True
        k = k_new
    return k, float(bulk[k] / ((N - k) * K)), max_iter, False


def residual_energy(op, Q: np.ndarray) -> float:
    """||X - Q Q^H X||_F^2 formed entrywise (no energy subtraction). Dense: X - Q (X^H Q)^H; operator:
    ||X^H (I - Q Q^H)||_F^2 by one rmatmat with N columns."""
    if isinstance(op, DenseOp):
        return fro2(op.X - Q @ op.rmatmat(Q).conj().T)
    P = np.eye(Q.shape[0], dtype=Q.dtype) - Q @ Q.conj().T
    return fro2(np.asarray(op.rmatmat(P)))


def krylov_ranked(A, b: int = 32, q: int = 2, p: int = 10, seed=0, max_iter: int = 50, check: bool = False,
                  fro2_value: float | None = None, sigma2_mode: str = "fro",
                  **rule_opts) -> tuple[int, np.ndarray, dict]:
    """Rank r_hat and U (N x r_hat, dtype of X) from one block Krylov run (repeated with 2b while saturated).
    A: X or an operator (module docstring). rule_opts: cfg_like, gps_snr_max_db, buffer_db, margin_db
    (as estimate_rank). check=True adds orth_loss (not timed work). sigma2_mode: "fro" (default) or "residual"
    (module docstring)."""
    if sigma2_mode not in ("fro", "residual"):
        raise ValueError(f"krylov_ranked: sigma2_mode {sigma2_mode!r} not in ('fro', 'residual')")
    bad = set(rule_opts) - _RULE_KEYS
    if bad:
        raise TypeError(f"krylov_ranked: unknown rule options {sorted(bad)}")
    t0 = perf_counter()
    op, f2 = as_operator(A, fro2_value)
    N, K = op.shape
    m_db, margin = rule_margin(N, **rule_opts)
    runs, saturated, resolved = [], False, True
    while True:
        t1 = perf_counter()
        theta, Q, Ub = krylov_ritz(op, b, q, seed)
        res = residual_energy(op, Q) if sigma2_mode == "residual" else None
        k, sigma2, its, conv = noise_fixed_point(theta, f2, N, K, margin, max_iter, res)
        if not sigma2 > 0:
            raise FloatingPointError(f"krylov_ranked: noise power sigma2 = {sigma2:.3g} <= 0: fro2 - sum theta^2 "
                                     f"cancelled (X dtype {op.dtype}; complex64 at high JNR) or Q lost orthonormality "
                                     f"(Krylov breakdown, Ritz values above sigma_i)")
        runs.append({"b": b, "k": k, "iterations": its, "converged": conv, "time_s": perf_counter() - t1,
                     "orth_loss": orth_loss(Q) if check else None})
        if k < b - p:
            break
        saturated = True
        b_next = min(2 * b, N // (q + 1))
        if b_next <= b:
            resolved = False
            break
        b = b_next
    U = Q @ Ub[:, :k]
    t = perf_counter() - t0
    assert U.dtype == op.dtype, f"krylov_ranked upcast {op.dtype} -> {U.dtype}"
    per_run = 2 * q + 2
    info = {"method": "krylov_ranked", "b": b, "q": q, "p": p, "seed": seed, "margin_db": m_db,
            "sigma2": sigma2, "sigma2_mode": sigma2_mode, "fro2": f2, "theta": theta, "iterations": its, "converged": conv,
            "orth_loss": runs[-1]["orth_loss"],
            "saturated": saturated, "saturation_resolved": resolved, "n_runs": len(runs), "runs": runs,
            "passes": 1 + per_run * len(runs),
            "matvecs": sum(r["b"] + 2 * r["b"] * q + r["b"] * (q + 1) for r in runs), "time_s": t}
    return k, U, info
