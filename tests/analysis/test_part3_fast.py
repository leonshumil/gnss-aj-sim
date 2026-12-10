"""p3_03: exact FFT products (HankelOp) and the structured Gram (hankel_gram) on the real layout of X."""
import numpy as np
import pytest

from analysis.common import run
from analysis.methods import _gram, find_U_ranked
from analysis.part3_fast import HankelOp, evd_ranked_gram, hankel_gram
from analysis.part3_rank import fro2, krylov_ranked
from sim import default_config, metrics
from sim.build import build_X


@pytest.fixture(scope="module", params=[(3, 5, 50), (2, 7, 101)])
def random_stack(request):
    M, L, K = request.param
    rng = np.random.default_rng(K)
    S = rng.standard_normal((M, K + L - 1)) + 1j * rng.standard_normal((M, K + L - 1))
    return S, L, build_X(S, L)


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_products_exact(random_stack):
    S, L, X = random_stack
    op = HankelOp(S, L)
    rng = np.random.default_rng(0)
    V = rng.standard_normal((X.shape[1], 4)) + 1j * rng.standard_normal((X.shape[1], 4))
    U = rng.standard_normal((X.shape[0], 4)) + 1j * rng.standard_normal((X.shape[0], 4))
    assert np.array_equal(op.dense(), X)
    assert _rel(op.matmat(V), X @ V) < 1e-12
    assert _rel(op.rmatmat(U), X.conj().T @ U) < 1e-12
    assert abs(op.fro2() / fro2(X) - 1) < 1e-12


def test_gram_exact(random_stack):
    S, L, X = random_stack
    assert _rel(hankel_gram(S, L), X @ X.conj().T / X.shape[1]) < 1e-12


def test_pipelines_match_dense_seed0():
    cfg = default_config()
    out = run(cfg, 0)
    X, S = out["X"], out["S"]
    r, U, _ = krylov_ranked(X, cfg_like=cfg)
    r_h, U_h, _ = krylov_ranked(HankelOp(S, cfg.L), cfg_like=cfg)
    assert r_h == r and metrics.max_angle(U_h, U) < 1e-10
    r_e, U_e, _ = find_U_ranked(X, "evd", cfg_like=cfg)
    C = _gram(X)
    assert _rel(hankel_gram(S, cfg.L), np.triu(C) + np.triu(C, 1).conj().T) < 1e-12
    r_g, U_g = evd_ranked_gram(hankel_gram(S, cfg.L), cfg.K, cfg_like=cfg)
    assert r_g == r_e and metrics.max_angle(U_g, U_e) < 1e-6
