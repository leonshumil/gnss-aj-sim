"""p3_02: layout of X (Toeplitz antenna blocks), block extraction, numerical rank vs tolerance."""
from dataclasses import replace

import numpy as np

from analysis.common import run
from analysis.part3_structure import (antenna_block, block_shape, blocks, chunks, is_toeplitz_error, layout_error,
                                      machine_rank, mp_level, ranks_vs_tol, storage_ratio, tap_block, toeplitz_block)
from sim import default_config
from sim.build import build_X


def test_layout_matches_build_X():
    rng = np.random.default_rng(1)
    M, L, K = 3, 5, 40
    S = rng.standard_normal((M, K + L - 1)) + 1j * rng.standard_normal((M, K + L - 1))
    X = build_X(S, L)
    assert layout_error(X, S, L) == 0.0
    # X[m*L + l, k] = S[m, k + L - 1 - l]: antenna block is Toeplitz, tap 0 newest
    assert X[1 * L + 2, 7] == S[1, 7 + L - 1 - 2]
    assert is_toeplitz_error(antenna_block(X, L, 2)) == 0.0
    assert np.array_equal(antenna_block(X, L, 0), toeplitz_block(S[0], L, K))
    assert np.array_equal(tap_block(X, L, 3), X[[3, 3 + L, 3 + 2 * L]])


def test_simulated_blocks_are_toeplitz():
    cfg = replace(default_config(), K=500)
    out = run(cfg, 0)
    assert layout_error(out["X"], out["S"], cfg.L) <= 1e-14
    assert max(is_toeplitz_error(B) for B in blocks(out["X"], cfg.M, cfg.L, "B1")) <= 1e-14


def test_block_shapes_and_b5():
    rng = np.random.default_rng(2)
    M, L, K = 4, 6, 600
    X = rng.standard_normal((M * L, K)) + 1j * rng.standard_normal((M * L, K))
    for kind, kb, n in (("B1", None, M), ("B2", 256, M * 2), ("B3", None, L), ("B4", 256, 2), ("B5", None, 6)):
        bl = blocks(X, M, L, kind, kb)
        assert len(bl) == n and all(B.shape == block_shape(kind, M, L, K, kb) for B in bl), kind
    C = X @ X.conj().T / K
    assert np.allclose(blocks(X, M, L, "B5")[0], C[0:L, L:2 * L])          # pair (0, 1)
    assert chunks(600, 256) == [slice(0, 256), slice(256, 512)]


def test_ranks_vs_tolerance_known_spectrum():
    level = mp_level(16, 4000)
    s = level * np.array([10.0, 2.0, 1.2, 0.9, 0.5, 0.2, 1e-20])
    r = ranks_vs_tol(s, level, taus_db=(-20.0, -3.0, 0.0, 3.0, 10.0))
    assert list(r) == [6, 4, 3, 2, 1]
    assert machine_rank(s, (16, 4000)) == 6
    assert np.isclose(storage_ratio(1, 16, 4000), (16 + 4000) / (16 * 4000))
