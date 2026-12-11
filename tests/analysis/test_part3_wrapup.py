"""p3_08 helpers: BBP height and threshold-crossing interpolation."""
import numpy as np

from analysis.p3_04_aca_cur import scenario_config
from analysis.p3_07_paired_check import ks_star
from analysis.p3_08_wrapup import bbp_db, crossing
from analysis.part3_rank import rule_margin


def test_bbp_db_equals_margin_at_ks_star():
    cfg = scenario_config("wideband")
    N = cfg.M * cfg.L
    star = ks_star()["wideband"]
    m_db, _ = rule_margin(N, cfg)
    assert abs(bbp_db(star["l_r"], N / star["Ks_star"]) - m_db) < 1e-6
    assert bbp_db(star["l_r"], N / 2000) > m_db > bbp_db(star["l_r"], N / 1000)


def test_crossing_log_interpolation_and_edges():
    ks = (1000, 4000)
    c = crossing(ks, [0.0, 2.0], 1.0)
    assert np.isclose(c["Ks"], 2000.0)                      # halfway in log K_s
    assert crossing(ks, [1.5, 2.0], 1.0)["Ks"] is None      # already above
    assert crossing(ks, [0.0, 0.5], 1.0)["Ks"] is None      # never reaches
