"""Part 1: indexing, narrowband jammer rank, coherent groups, noise spectrum."""
import numpy as np
import pytest

from sim import Config, Jammer, build_X
from sim.array import delays
from sim.rng import make_rngs
from sim.signals import db2amp, jammer_streams, narrowband, noise


def rank(X: np.ndarray, tol: float = 1e-8) -> int:
    """Number of singular values with sigma_i / sigma_1 > tol."""
    s = np.linalg.svd(X, compute_uv=False)
    return int((s / s[0] > tol).sum())


def jam_X(cfg: Config) -> np.ndarray:
    """Noise-free jammer-only X for cfg."""
    return build_X(jammer_streams(cfg, make_rngs(cfg)), cfg.L)


def test_indexing():
    M, L, K = 2, 3, 5
    S = np.arange(M * (K + L - 1)).reshape(M, K + L - 1)
    X = build_X(S, L)
    assert X.shape == (M * L, K)
    for m in range(M):
        for l in range(L):
            for k in range(K):
                assert X[m * L + l, k] == S[m, k + L - 1 - l]


def test_check1_one_narrow_rank1():
    cfg = Config(jammers=[Jammer(30.0, 60.0, "narrow", offset_hz=0.2e6)])
    assert rank(jam_X(cfg)) == 1


def test_check2_three_narrow_rank3():
    cfg = Config(jammers=[
        Jammer(30.0, 60.0, "narrow", offset_hz=0.2e6),
        Jammer(-40.0, 50.0, "narrow", offset_hz=-0.7e6),
        Jammer(5.0, 40.0, "narrow", offset_hz=1.1e6),
    ])
    assert rank(jam_X(cfg)) == 3


def two_jammers(group: int | None, offset2: float = 0.2e6) -> Config:
    """Two narrowband jammers at 30 and -20 deg."""
    return Config(jammers=[Jammer(30.0, 60.0, "narrow", 0.2e6, group=group),
                           Jammer(-20.0, 60.0, "narrow", offset2, group=group)])


def test_coherent_same_offset_rank1():
    # Two tones at one frequency share their temporal factor, so the sum is rank 1
    # whether or not they are grouped; the group only fixes their relative phase.
    assert rank(jam_X(two_jammers(None))) == 1
    assert rank(jam_X(two_jammers(0))) == 1


def test_group_shares_phase():
    cfg = two_jammers(0)
    n = cfg.K + cfg.L - 1
    phi = make_rngs(cfg)["jam"][0].uniform(0, 2 * np.pi)
    expected = sum(db2amp(j.jnr_db) * narrowband(n, cfg.fs, cfg.fc, j.offset_hz,
                                                 delays(cfg.M, cfg.fc, j.angle_deg), phi)
                   for j in cfg.jammers)
    S = jammer_streams(cfg, make_rngs(cfg))
    np.testing.assert_allclose(S, expected, rtol=0, atol=1e-9 * np.abs(expected).max())
    assert not np.allclose(S, jammer_streams(two_jammers(None), make_rngs(cfg)))


def test_different_offsets_rank2():
    assert rank(jam_X(two_jammers(None, offset2=-0.5e6))) == 2


def test_group_mismatch_rejected():
    with pytest.raises(AssertionError):
        jammer_streams(two_jammers(0, offset2=-0.5e6), make_rngs(two_jammers(0)))


def test_wide_not_implemented():
    cfg = Config(jammers=[Jammer(-40.0, 60.0, "wide", bw_hz=1e6)])
    with pytest.raises(NotImplementedError):
        jammer_streams(cfg, make_rngs(cfg))


def test_noise_marchenko_pastur():
    cfg = Config()
    N, K = cfg.M * cfg.L, cfg.K
    X = build_X(noise(cfg.M, K + cfg.L - 1, make_rngs(cfg)["noise"]), cfg.L)
    s = np.linalg.svd(X, compute_uv=False)
    lo = np.sqrt(K) * (1 - np.sqrt(N / K)) * 0.9
    hi = np.sqrt(K) * (1 + np.sqrt(N / K)) * 1.1
    print(f"\nnoise sigma: min {s.min():.2f} max {s.max():.2f}  band [{lo:.2f}, {hi:.2f}]")
    assert lo <= s.min() and s.max() <= hi
