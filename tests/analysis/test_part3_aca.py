"""p3_04: ACA recovers exact low-rank tiles; the tile operator equals the dense product of its factors."""
import numpy as np

from analysis.part3_aca import TileACAOp, aca, sample_columns, tile_slices


def _lowrank(m, n, k, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, k)) + 1j * rng.standard_normal((m, k))
    B = rng.standard_normal((k, n)) + 1j * rng.standard_normal((k, n))
    return A @ B


def test_aca_recovers_exact_low_rank():
    A = _lowrank(16, 300, 4)
    Uf, Vf = aca(A, tol=1e-8 * np.linalg.norm(A))
    assert Uf.shape[1] == 4
    assert np.linalg.norm(A - Uf @ Vf) / np.linalg.norm(A) < 1e-10


def test_aca_tolerance_stops_early():
    A = _lowrank(16, 300, 4)
    Uf, Vf = aca(A, tol=10 * np.linalg.norm(A))                # nothing is above the tolerance
    assert Uf.shape == (16, 0) and Vf.shape == (0, 300)


def test_tile_operator_matches_dense_factors():
    rng = np.random.default_rng(3)
    M, L, K = 3, 6, 250
    X = rng.standard_normal((M * L, K)) + 1j * rng.standard_normal((M * L, K))
    op = TileACAOp(X, M, L, Kb=100, tau_db=0.0)
    Xt = op.dense()
    V = rng.standard_normal((K, 5)) + 1j * rng.standard_normal((K, 5))
    U = rng.standard_normal((M * L, 5)) + 1j * rng.standard_normal((M * L, 5))
    assert np.allclose(op.matmat(V), Xt @ V) and np.allclose(op.rmatmat(U), Xt.conj().T @ U)
    assert abs(op.fro2() / np.linalg.norm(Xt) ** 2 - 1) < 1e-12
    assert [s.stop - s.start for s in tile_slices(K, 100)] == [100, 150]
    full = TileACAOp(X, M, L, Kb=100, tau_db=-200.0)            # tolerance ~0: tiles exact
    assert np.linalg.norm(full.dense() - X) / np.linalg.norm(X) < 1e-10


def test_sampling_weights():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((8, 1000)) + 0j
    Xs, S = sample_columns(X, 100, "uniform", rng)
    assert Xs.shape == (8, 100) and np.array_equal(Xs, X[:, S])
    Xn, S = sample_columns(X, 100, "norm", rng)
    assert Xn.shape == (8, 100) and len(set(S)) == 100
