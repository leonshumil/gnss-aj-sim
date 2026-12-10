"""P1-03 rank rules: estimate_rank on the default scenario, rule sanity on noise and clear spikes, scenario grid."""
from dataclasses import replace

import numpy as np

from analysis.common import run, svals
from analysis.part1_rank_rule import (DB_MARGINS, RECOMMENDED_DB, RULE_FN, db_margin, estimate_rank, gps_bound_db,
                                      grid_scenarios, rule_mp_iter, safe_window)
from sim import default_config


def test_estimate_rank_default():
    """Default scenario (r_true = 11, GPS spikes at edge + 0.16 dB): estimate_rank finds 11 on seeds 0..4."""
    cfg = default_config()
    for seed in range(5):
        out = run(cfg, seed)
        assert out["meta"]["r_true"] == 11
        assert estimate_rank(out["X"]) == 11


def test_rules_on_clear_spikes():
    """Synthetic spectrum with 5 spikes far above a MP bulk: every rule but mdl/max_gap gets 5 exactly."""
    N, K = 128, 4000
    rng = np.random.default_rng(0)
    G = (rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))) / np.sqrt(2)
    s = svals(G)
    s[:5] = np.sqrt(K) * np.array([1e3, 5e2, 1e2, 50, 20])
    for name in ("mp_median", "mp_iter", "oracle_mp"):
        assert RULE_FN[name](s, N, K, 0.01) == 5, name
    assert RULE_FN["max_gap"](s, N, K) == 5
    assert rule_mp_iter(s, N, K, db_margin(1.0)) == 5


def test_noise_only_counts_zero_with_margin():
    """Noise only: mp_iter at 1 dB above the edge counts nothing on 10 seeds."""
    cfg = replace(default_config(), jammers=[], gps=[])
    for seed in range(10):
        X = run(cfg, seed)["X"]
        assert rule_mp_iter(svals(X), *X.shape, db_margin(1.0)) == 0


def test_grid_and_windows():
    """30 scenarios, deterministic, valid; default-like safe window is open; margins list as specified."""
    a, b = grid_scenarios(), grid_scenarios()
    assert len(a) == 30 and [n for n, _ in a] == [n for n, _ in b]
    assert DB_MARGINS == (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
    w = safe_window(default_config())
    assert not w["closed"] and abs(w["gps_top_db"] - 0.16) < 0.01 and abs(w["jammer_low_db"] - 4.33) < 0.05


def test_gps_top_below_margin():
    """Default GPS (-20 dB), with and without a 2 MHz front end: predicted top GPS spike above the edge is
    < 2 dB for K in {4000, 20000, 1e5} and never exceeds the K-free bound 10 log10(1 + ell_max) < 2 dB."""
    for fe in (None, 2e6):
        cfg = replace(default_config(), frontend_bw_hz=fe)
        bound = gps_bound_db(cfg)
        assert 1.1 < bound < 1.3 and bound < RECOMMENDED_DB
        for K in (4000, 20000, 100000):
            top = safe_window(replace(cfg, K=K))["gps_top_db"]
            assert top < RECOMMENDED_DB and top <= bound
