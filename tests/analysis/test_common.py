"""Part 1 helpers: Marchenko-Pastur quantiles, noise-only edge and sigma_hat on Hankel X, spike prediction."""
from dataclasses import replace

import numpy as np
import pytest

from analysis.common import (gps_spikes, mp_edge, mp_quantile, predicted_count, predicted_sdb, predicted_spikes, run,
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
    """Default scenario, jammers only: predicted dB matches P1-00 (top 10 within 0.5 dB, 11th within 2 dB), count 11."""
    cfg = default_config()
    beta = cfg.M * cfg.L / cfg.K
    ells = predicted_spikes(cfg, include_gps=False)
    assert predicted_count(ells, beta) == 11
    sdb = predicted_sdb(np.array(ells[:11]), beta)
    np.testing.assert_allclose(sdb[:10], REFERENCE_DB[:10], atol=0.5)
    assert abs(sdb[10] - REFERENCE_DB[10]) < 2.0
    assert np.isnan(predicted_sdb(np.sqrt(beta) / 2, beta))


def test_gps_spikes_default():
    """GPS at -20 dB: top 3 ell within 20% of the measured 0.30 / 0.27 / 0.22, all above sqrt(beta)."""
    cfg = default_config()
    beta = cfg.M * cfg.L / cfg.K
    g = gps_spikes(cfg)
    np.testing.assert_allclose(g[:3], [0.30, 0.27, 0.22], rtol=0.2)
    assert predicted_count(g, beta) == 3
    assert predicted_count(predicted_spikes(cfg), beta) == 14


@pytest.mark.parametrize("frontend_bw_hz", [None, 2e6])
def test_gps_spikes_match_xg(frontend_bw_hz):
    """Toeplitz prediction matches the eigenvalues of XG XG^H / K (3 seeds) within 5%, with and without front end."""
    cfg = replace(default_config(), jammers=[], frontend_bw_hz=frontend_bw_hz)
    meas = np.mean([svals(run(cfg, seed)["XG"])[:3] ** 2 / cfg.K for seed in range(3)], axis=0)
    np.testing.assert_allclose(gps_spikes(cfg)[:3], meas, rtol=0.05)


def test_grade_all_r_matches_sim_metrics():
    """grade_all_r equals sim.metrics on project(X, U_r) for several r (default scenario, seed 0)."""
    from sim import metrics
    from sim.truth import qr_svd
    from analysis.common import grade_all_r
    cfg = default_config()
    out = run(cfg, 0)
    U, _ = qr_svd(out["X"])
    gr = grade_all_r(out, U)
    g = cfg.gps[0]
    for r in (1, 5, 11, 12, 20):
        Ur = U[:, :r]
        assert gr["residual_db"][r] == pytest.approx(metrics.residual_jnr_db(out["XJ"], Ur), abs=1e-8)
        assert gr["gps_loss_db"][r] == pytest.approx(metrics.gps_loss_db(out["XG"], Ur), abs=1e-8)
        d = metrics.detect(metrics.project(out["X"], Ur)[0], g.prn, cfg.fs, g.doppler_hz,
                           out["meta"]["code_delay"][g.prn])
        assert gr["detected"][r] == d["detected"]
        assert gr["peak_ratio"][r] == pytest.approx(d["peak_ratio"], rel=1e-9)
