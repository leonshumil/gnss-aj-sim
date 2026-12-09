"""Part 8: moving jammer (angle sweeps linearly over the record)."""
from dataclasses import replace

import numpy as np

from sim import Config, Jammer, build_X, default_config, metrics, simulate
from sim.array import delays, moving_delays
from sim.build import streams
from sim.signals import narrowband
from sim.truth import gram_svd

K_LONG = 100_000  # 25 ms at 4 MHz


def test_rate_zero_reproduces_previous_X():
    # Fingerprints of the default X recorded before part 8 was implemented.
    X = simulate(default_config(), return_parts=False)["X"]
    S_J = streams(default_config())[0]
    ref = [(X.sum(), 1215806.4891096132 + 549860.5445175286j), (X[5, 123], -197.68967690495725 - 508.4184619595658j),
           (X[100, 3999], 1183.5601986907868 - 2316.872656083764j),
           (S_J[7, 4014], 1037.4093692399667 - 1652.854964131101j)]
    for got, want in ref:
        assert abs(got - want) <= 1e-12 * abs(want)
    assert abs(np.linalg.norm(X) ** 2 / 1018214988706.1705 - 1) < 1e-12


def test_moving_path_at_rate_zero_equals_static():
    cfg = default_config()
    n = cfg.K + cfg.L - 1
    t = np.arange(n) / cfg.fs
    static = narrowband(n, cfg.fs, cfg.fc, 0.2e6, delays(cfg.M, cfg.fc, 30.0), 0.7)
    moving = narrowband(n, cfg.fs, cfg.fc, 0.2e6, moving_delays(cfg.M, cfg.fc, 30.0, 0.0, t), 0.7)
    np.testing.assert_allclose(moving, static, rtol=0, atol=1e-12)


def narrow_X(rate: float) -> np.ndarray:
    """Noise-free X of one narrowband jammer sweeping at rate deg/s over K_LONG snapshots."""
    cfg = Config(K=K_LONG, jammers=[Jammer(30.0, 60.0, "narrow", offset_hz=0.2e6, rate_deg_s=rate)])
    return build_X(streams(cfg)[0], cfg.L)


def exact_sv(X: np.ndarray) -> np.ndarray:
    """Singular values to full precision via QR of X^H (stable, faster than SVD for N << K)."""
    return np.linalg.svd(np.linalg.qr(X.conj().T, mode="r"), compute_uv=False)


def test_moving_narrow_rank():
    s0, s100 = exact_sv(narrow_X(0.0)), exact_sv(narrow_X(100.0))
    print(f"\nsigma_2/sigma_1: rate 0 -> {s0[1] / s0[0]:.1e}, rate 100 deg/s -> {s100[1] / s100[0]:.1e}")
    assert (s0 / s0[0] > 1e-8).sum() == 1
    assert (s100 / s100[0] > 1e-8).sum() > 1


def test_moving_narrow_count_grows_with_rate():
    rates = [0.0, 10.0, 100.0, 1000.0]
    counts = []
    for rate in rates:
        s = gram_svd(narrow_X(rate))[1]  # a 1e-3 threshold is far above the Gram floor (~1e-8)
        counts.append(int((s / s[0] > 1e-3).sum()))
    print("\nrate (deg/s) -> count sigma_i/sigma_1 > 1e-3:", dict(zip(rates, counts)))
    assert counts == sorted(counts)


def test_print_moving_default_analysis():
    g = default_config().gps[0]
    print(f"\nK = {K_LONG}: {'jammer 1':>12} {'r_true':>6} {'U':>6} {'resid_jnr':>10} {'peak':>6} {'detected':>9}")
    for rate in (0.0, 100.0):
        cfg = replace(default_config(), K=K_LONG)
        cfg.jammers[0].rate_deg_s = rate
        out = simulate(cfg)
        meta = out["meta"]
        r = meta["r_true"]
        Uhat = gram_svd(out["X"])[0][:, :r]
        for name, U in [("U_true", meta["U_true"]), ("Uhat", Uhat)]:
            d = metrics.detect(metrics.project(out["X"], U)[0], g.prn, cfg.fs, g.doppler_hz,
                               meta["code_delay"][g.prn])
            print(f"{'':>13}{rate:>8g} deg/s {r:>6} {name:>6} {metrics.residual_jnr_db(out['XJ'], U):>8.1f}dB"
                  f" {d['peak_ratio']:>6.1f} {d['detected']!s:>9}")
