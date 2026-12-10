"""Part 1 helpers: Marchenko-Pastur quantiles, noise-only edge and sigma_hat on Hankel X, spike prediction."""
from dataclasses import replace

import numpy as np
import pytest

from analysis.common import (mp_edge, mp_quantile, predicted_count, predicted_sdb, predicted_spikes, run,
                             sigma_hat, svals)
from sim import default_config

REFERENCE_DB = [81.1, 75.1, 75.0, 74.9, 73.7, 69.4, 61.0, 49.6, 36.1, 21.0, 5.8]   # P1-00, seed 0


def test_mp_median_small_beta():
    """Median of x = s^2/(sigma^2 K) tends to 1 as beta -> 0 (the bulk collapses onto sigma^2)."""
    meds = [mp_quantile(b, 0.5) for b in (1e-2, 1e-3, 1e-4)]
    assert abs(meds[-1] - 1) < 1e-3
    assert abs(meds[0] - 1) > abs(meds[1] - 1) > abs(meds[2] - 1)


def test_mp_median_monte_carlo():
    """MP median matches the median squared singular value of iid complex Gaussian N x K within 1%."""
    rng = np.random.default_rng(0)
    N, K = 128, 4000
    meds = []
    for _ in range(10):
        G = (rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))) / np.sqrt(2)
        meds.append(np.median(svals(G) ** 2 / K))
    assert np.mean(meds) == pytest.approx(mp_quantile(N / K, 0.5), rel=0.01)


@pytest.fixture(scope="module")
def noise_only():
    """Singular values of X with no jammers and no GPS (noise only, sigma = 1), 20 seeds."""
    cfg = replace(default_config(), jammers=[], gps=[])
    return cfg, np.array([svals(run(cfg, seed)["X"]) for seed in range(20)])


def test_noise_edge_hankel(noise_only):
    """Top singular value sits at the MP edge 1 + sqrt(beta) despite the Hankel overlap of X's columns."""
    cfg, S = noise_only
    N, K = cfg.M * cfg.L, cfg.K
    edge = np.mean(S[:, 0]) / np.sqrt(K)
    assert edge == pytest.approx(mp_edge(N / K), rel=0.02), f"measured edge {edge:.4f}, MP {mp_edge(N / K):.4f}"


def test_sigma_hat_noise_only(noise_only):
    """sigma_hat recovers sigma = 1 within 2% on every seed."""
    cfg, S = noise_only
    N, K = cfg.M * cfg.L, cfg.K
    est = np.array([sigma_hat(s, N, K) for s in S])
    assert np.all(np.abs(est - 1) < 0.02), f"sigma_hat range {est.min():.4f}..{est.max():.4f}"


def test_predicted_spikes_default():
    """Default scenario: predicted dB matches P1-00 (top 10 within 0.5 dB, 11th within 2 dB), count 11."""
    cfg = default_config()
    beta = cfg.M * cfg.L / cfg.K
    ells = predicted_spikes(cfg)
    assert predicted_count(ells, beta) == 11
    sdb = predicted_sdb(np.array(ells[:11]), beta)
    np.testing.assert_allclose(sdb[:10], REFERENCE_DB[:10], atol=0.5)
    assert abs(sdb[10] - REFERENCE_DB[10]) < 2.0
    assert np.isnan(predicted_sdb(np.sqrt(beta) / 2, beta))
