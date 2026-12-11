"""x_02 helpers: coherent / partially correlated jammer scenarios."""
import math

import numpy as np
import pytest

from analysis.common import predicted_spikes, run
from analysis.extra_coherent import (array_gain, c1_jammers, config, kept_count, measured_corr, narrow_jammers,
                                     partial_jammers, tone_corr, wide)
from analysis.part3_rank import rule_margin


def test_partial_jammers_endpoints():
    a, bc, bi = partial_jammers(1.0)
    assert bc.jnr_db == -math.inf and bi.jnr_db == pytest.approx(60.0) and a.group == bc.group == 1 and bi.group is None
    a, bc, bi = partial_jammers(0.0)
    assert bc.jnr_db == pytest.approx(60.0) and bi.jnr_db == -math.inf
    assert partial_jammers(1e-4)[1].jnr_db == pytest.approx(60 + 10 * math.log10(1 - 1e-4))


@pytest.mark.parametrize("x, rho", [(0.0, 1.0), (0.75, 0.5), (1.0, 0.0)])
def test_measured_correlation_matches_rho(x, rho):
    c = measured_corr(config(partial_jammers(x)), 0, {1, 2})
    assert abs(c - rho) < 0.06


def test_tone_corr():
    assert tone_corr(0.0, 4000, 4e6) == 1.0
    assert tone_corr(1000.0, 4000, 4e6) < 1e-6
    x = math.pi * 0.1 * 4000 / 4e6
    assert 1 - tone_corr(0.1, 4000, 4e6) == pytest.approx(x * x / 6, rel=1e-3)


def test_predicted_counts_and_gain():
    cfg = config([wide(-40.0)])
    N = cfg.M * cfg.L
    m_db, _ = rule_margin(N, cfg)
    ell = np.array(predicted_spikes(cfg, include_gps=False))
    assert kept_count(ell, N / cfg.K, m_db) == 10
    assert kept_count(ell * 1e-8, N / cfg.K, m_db) == 0
    assert array_gain(cfg, 30.0, -40.0) == pytest.approx(2.25, abs=0.01)


def test_coherent_pair_is_one_source():
    r = {v: run(config(c1_jammers(v)), 0)["meta"]["r_true"] for v in ("coherent", "single", "incoherent")}
    assert r["coherent"] == r["single"] and r["incoherent"] == 2 * r["single"]
    assert run(config(narrow_jammers(0.0)), 0)["meta"]["r_true"] == 1
