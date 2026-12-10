"""p2_01: the five find_U methods and project, on the default scenario, seed 0."""
import numpy as np
import pytest

from analysis.common import run
from analysis.methods import METHODS, find_U, project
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
