"""p3_07: the pre-registered paired rule on synthetic paired data, and krylov_ranked's sigma2_mode="residual"."""
import numpy as np
import pytest

from analysis.common import run, svals
from analysis.part2_stability import config_at
from analysis.part3_fast import HankelOp
from analysis.part3_paired import keeps_detection, mcnemar_exact, wilson_ci
from analysis.part3_rank import krylov_ranked


def _paired(n=100, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    res_svd = -25 + rng.normal(0, 0.5, n)
    return res_svd, res_svd + shift + rng.normal(0, 0.01, n)


def test_wilson_and_mcnemar_known_values():
    lo, hi = wilson_ci(95, 100)
    assert abs(lo - 0.8882) < 1e-3 and abs(hi - 0.9785) < 1e-3
    assert wilson_ci(100, 100)[1] > 1 - 1e-12 and abs(wilson_ci(100, 100)[0] - 0.9630) < 1e-3
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-12           # 2 / 2^6
    assert abs(mcnemar_exact(1, 5) - 0.21875) < 1e-12           # 2 (1 + 6) / 2^6
    assert mcnemar_exact(3, 3) == 1.0


def test_rule_identical_passes():
    s, v = _paired()
    d = np.ones(100, bool)
    out = keeps_detection(v - s, v, d, d)
    assert out["keeps"] and out["discordant_svd_only"] == 0 and out["mcnemar_p"] == 1.0


def test_rule_each_condition_fails_alone():
    s, v = _paired()
    d = np.ones(100, bool)
    # 1: mean shift +1 dB (residual still far below -16)
    s1, v1 = _paired(shift=1.0)
    o = keeps_detection(v1 - s1, v1, d, d)
    assert not o["cond1_dres"] and o["cond2_res"] and o["cond3_mcnemar"] and not o["keeps"]
    # 1: mean fine but a heavy tail (6 seeds at +5 dB) breaks the 95th percentile
    v2 = v.copy()
    v2[:6] += 5.0
    o = keeps_detection(v2 - s, v2, d, d)
    assert o["mean_dres_db"] <= 0.5 and not o["cond1_dres"]
    # 2: 6 % of seeds above -16 dB, paired with an svd that is equally bad there (dRes stays 0)
    s3, v3 = s.copy(), v.copy()
    s3[:6] = v3[:6] = -14.0
    o = keeps_detection(v3 - s3, v3, d, d)
    assert o["cond1_dres"] and not o["cond2_res"] and not o["keeps"]
    # 3: variant misses 6 seeds svd detects
    dv = d.copy()
    dv[:6] = False
    o = keeps_detection(v - s, v, dv, d)
    assert o["cond1_dres"] and o["cond2_res"] and not o["cond3_mcnemar"] and o["discordant_svd_only"] == 6
    # 3 passes with 1 vs 5 discordant (p = 0.22), and the CI is reported
    dv2, ds2 = d.copy(), d.copy()
    dv2[0] = False
    ds2[1:6] = False
    o = keeps_detection(v - s, v, dv2, ds2)
    assert o["cond3_mcnemar"] and o["discordant_variant_only"] == 5 and o["det_variant_ci"][0] < o["det_variant"]


def test_sigma2_residual_mode_matches_svd_tail_at_140_db():
    cfg = config_at(140)
    out = run(cfg, 0)
    X = out["X"]
    N, K = X.shape
    k_res, _, ir = krylov_ranked(X, cfg_like=cfg, sigma2_mode="residual")
    k_fro, _, i_f = krylov_ranked(X, cfg_like=cfg)
    s = svals(X)
    ref = np.sum(s[k_res:] ** 2) / ((N - k_res) * K)           # exact-arithmetic bulk at the same k
    assert abs(ir["sigma2"] / ref - 1) < 1e-6
    assert abs(i_f["sigma2"] / ref - 1) > 1e-4                   # "fro" cancels at 140 dB
    kh, _, ih = krylov_ranked(HankelOp(out["S"], cfg.L), cfg_like=cfg, sigma2_mode="residual")
    assert kh == k_res and abs(ih["sigma2"] / ir["sigma2"] - 1) < 1e-8


def test_sigma2_mode_default_and_invalid():
    cfg = config_at(60)
    X = run(cfg, 1)["X"]
    k1, _, i1 = krylov_ranked(X, cfg_like=cfg)
    k2, _, i2 = krylov_ranked(X, cfg_like=cfg, sigma2_mode="residual")
    assert i1["sigma2_mode"] == "fro" and k1 == k2 and abs(i1["sigma2"] / i2["sigma2"] - 1) < 1e-6
    with pytest.raises(ValueError):
        krylov_ranked(X, cfg_like=cfg, sigma2_mode="exact")
