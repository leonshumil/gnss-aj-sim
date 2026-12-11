"""p2_03: backward error definition, krylov half_qr, dtype preservation."""
import numpy as np
import pytest

from analysis.common import run
from analysis.methods import find_U
from analysis.part1_rank_rule import estimate_rank
from analysis.part2_stability import CELLS, eta
from sim import default_config, metrics


@pytest.fixture(scope="module")
def case():
    cfg = default_config()
    X = run(cfg, 0)["X"]
    return X, estimate_rank(X, cfg)


def test_eta_svd_complex128(case):
    X, r = case
    assert eta(find_U(X, r, "svd")[0], X) < 1e-14


def test_eta_grows_with_rotation_into_noise(case):
    X, r = case
    Ufull = np.linalg.svd(X, full_matrices=False)[0]
    U, n = Ufull[:, :r].copy(), Ufull[:, r]
    etas = []
    for t in (0.0, 1e-6, 1e-4, 1e-2, 0.3):
        Ut = U.copy()
        Ut[:, -1] = np.cos(t) * U[:, -1] + np.sin(t) * n
        etas.append(eta(Ut, X))
    assert etas[0] < 1e-14
    assert all(b > a for a, b in zip(etas, etas[1:])), etas


def test_krylov_half_qr_same_span_complex128(case):
    X, r = case
    Ua = find_U(X, r, "krylov", p=10, q=2, seed=0)[0]
    Ub = find_U(X, r, "krylov", p=10, q=2, seed=0, half_qr=True)[0]
    assert metrics.max_angle(Ua, Ub) < 1e-8


def test_complex64_in_complex64_out(case):
    X, r = case
    X64 = X.astype(np.complex64)
    for _, method, opts in CELLS:
        assert find_U(X64, r, method, **opts)[0].dtype == np.complex64, method
