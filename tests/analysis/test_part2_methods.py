"""p2_01: the five find_U methods and project, on the default scenario, seed 0."""
from pathlib import Path

import numpy as np
import pytest

from analysis.common import run
from analysis.methods import METHODS, find_U, find_U_ranked, project
from analysis.part1_rank_rule import estimate_rank
from sim import default_config, metrics
from sim.truth import qr_svd

PASSES = {"svd": 1, "evd": 1, "rrqr": 1, "rsvd": 2 * 2 + 2, "krylov": 2 * 2 + 2}


@pytest.fixture(scope="module")
def case():
    cfg = default_config()
    X = run(cfg, 0)["X"]
    return X, estimate_rank(X, cfg)


@pytest.mark.parametrize("method", METHODS)
def test_shape_orthonormal_passes(case, method):
    """Shape (N, r), orthonormal columns to 1e-12, passes as in the spec (q = 2 for rsvd / krylov)."""
    X, r = case
    U, info = find_U(X, r, method)
    assert U.shape == (X.shape[0], r)
    assert np.linalg.norm(U.conj().T @ U - np.eye(r)) < 1e-12
    assert info["passes"] == PASSES[method] and info["method"] == method and info["time_s"] > 0


def test_svd_matches_sim_and_evd(case):
    """Local svd vs sim.truth.qr_svd < 1e-10 rad; evd vs svd < 1e-6 rad."""
    X, r = case
    U_svd, _ = find_U(X, r, "svd")
    assert metrics.max_angle(U_svd, qr_svd(X)[0][:, :r]) < 1e-10
    assert metrics.max_angle(find_U(X, r, "evd")[0], U_svd) < 1e-6


def test_project(case):
    """Y = X - U (U^H X) is orthogonal to U to rounding, and equals sim.metrics.project.

    Spec asked ||U^H Y|| / ||Y|| < 1e-13. One pass cancels a 63 dB jammer (||X|| / ||Y|| ~ 1.5e3), so rounding
    leaves ||U^H Y|| ~ eps ||X||: measured 1.8e-12 relative to ||Y||, 1.2e-15 relative to ||X||. We test the
    achievable bound relative to ||X||; a second projection pass reaches ~1e-16 relative to ||Y||."""
    X, r = case
    U, _ = find_U(X, r, "svd")
    Y = project(U, X)
    assert np.linalg.norm(U.conj().T @ Y) / np.linalg.norm(X) < 1e-14
    Y2 = project(U, Y)
    assert np.linalg.norm(U.conj().T @ Y2) / np.linalg.norm(Y2) < 1e-13
    assert np.linalg.norm(Y - metrics.project(X, U)) <= 1e-12 * np.linalg.norm(Y)


@pytest.mark.parametrize("method", METHODS)
def test_complex64_no_upcast(case, method):
    """complex64 X gives complex64 U."""
    X, r = case
    U, _ = find_U(X.astype(np.complex64), r, method)
    assert U.dtype == np.complex64


def test_krylov_too_big(case):
    """b (q+1) > N raises: r + p = 11 + 40 = 51, q = 2 -> 153 > 128."""
    X, r = case
    with pytest.raises(ValueError):
        find_U(X, r, "krylov", p=40, q=2)
    find_U(X, r, "krylov", p=10, q=2)          # 21 x 3 = 63 <= 128 is fine


# ---------- p2_04b: real single precision, unchanged results, rank and U from one factorization ----------

def test_svd_complex64_is_real_single_precision():
    """X = U diag(s) V^H, s from 1 to 1e-4. svd on complex64 X must show single-precision error in the weakest kept
    direction (> 1e-5 rad; measured ~6e-5). The reference is the SVD of the ROUNDED data in complex128, so data
    rounding is excluded: a hidden upcast to complex128 (old numpy.linalg code) gives ~1e-7."""
    rng = np.random.default_rng(0)
    N, K = 64, 1000

    def orth(n, k):
        return np.linalg.qr(rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k)))[0]

    X64 = ((orth(N, N) * np.logspace(0, -4, N)) @ orth(K, N).conj().T).astype(np.complex64)
    r = N - 1
    U_ref = np.linalg.svd(X64.astype(np.complex128), full_matrices=False)[0][:, :r]
    U = find_U(X64, r, "svd")[0]
    assert U.dtype == np.complex64
    assert metrics.max_angle(U.astype(np.complex128), U_ref) > 1e-5


U_SAVED = Path(__file__).parent / "data" / "p2_04b_U_seed0.npz"
SAVED_CELLS = {"svd": ("svd", {}), "evd": ("evd", {}), "rrqr": ("rrqr", {}),
               **{f"rsvd_q{q}": ("rsvd", {"p": 10, "q": q, "seed": 0}) for q in range(5)},
               **{f"krylov_q{q}": ("krylov", {"p": 10, "q": q, "seed": 0}) for q in (1, 2, 3)},
               "krylov_q2_hqr": ("krylov", {"p": 10, "q": 2, "seed": 0, "half_qr": True})}


@pytest.mark.parametrize("label", list(SAVED_CELLS))
def test_same_U_as_before_p2_04b(case, label):
    """The p2_04b edits change no math: angle to U saved from the old code (default seed 0, complex128) < 1e-10."""
    X, r = case
    with np.load(U_SAVED) as f:
        assert int(f["r"]) == r
        U_old = f[label]
    method, opts = SAVED_CELLS[label]
    # evd: 1e-7, not 1e-10. Since p2_04b step 2 it forms X X^H with herk instead of a GEMM; the different rounding
    # moves U by ~6e-9, evd's own sensitivity eps kappa^2 ~ 5e-9 at the default scenario. Every other method: 1e-10.
    tol = 1e-7 if label == "evd" else 1e-10
    assert metrics.max_angle(find_U(X, r, method, **opts)[0], U_old) < tol


@pytest.mark.parametrize("method", ["svd", "evd"])
def test_find_U_ranked_matches_estimate_rank(method):
    cfg = default_config()
    for seed in range(5):
        X = run(cfg, seed)["X"]
        r, U, info = find_U_ranked(X, method, cfg_like=cfg)
        assert r == estimate_rank(X, cfg), (method, seed)
        assert U.shape == (X.shape[0], r) and info["method"] == method
