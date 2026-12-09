"""Part 4: simulate(), ground-truth subspace, grading metrics, end-to-end check."""
import time
from dataclasses import replace

import numpy as np

from sim import Jammer, default_config, metrics, simulate


def test_parts_sum_and_reproducible():
    out = simulate(default_config())
    np.testing.assert_allclose(out["X"], out["XJ"] + out["XG"] + out["XW"], rtol=0, atol=1e-10)
    assert np.array_equal(out["X"], simulate(default_config())["X"])


def test_third_jammer_leaves_rest_unchanged():
    cfg2 = default_config()
    cfg3 = replace(cfg2, jammers=cfg2.jammers + [Jammer(-10.0, 50.0, "narrow", offset_hz=-1.3e6)])
    # Same 3-jammer RNG draws, but the first two silenced: isolates jammer 3's contribution.
    only3 = replace(cfg3, jammers=[replace(j, jnr_db=-np.inf) for j in cfg3.jammers[:2]] + cfg3.jammers[2:])
    a, b, c = simulate(cfg2), simulate(cfg3), simulate(only3)
    assert np.array_equal(a["XW"], b["XW"]) and np.array_equal(a["XG"], b["XG"])
    np.testing.assert_allclose(b["XJ"] - c["XJ"], a["XJ"], rtol=0, atol=1e-8)


def test_projection_identities():
    out = simulate(default_config())
    U = out["meta"]["U_true"]
    assert np.abs(metrics.project(U, U)).max() < 1e-12
    assert np.abs(U.conj().T @ metrics.project(out["X"], U)).max() < 1e-8 * np.abs(out["X"]).max()


def test_check6_end_to_end():
    cfg = default_config()
    g = cfg.gps[0]
    out = simulate(cfg)
    meta = out["meta"]
    U_true, r = meta["U_true"], meta["r_true"]

    def peak(X: np.ndarray) -> dict:
        return metrics.detect(X[0], g.prn, cfg.fs, g.doppler_hz, meta["code_delay"][g.prn])

    clean = simulate(replace(cfg, jammers=[]))
    ref = peak(clean["X"])["peak_ratio"]
    jammed = peak(out["X"])["peak_ratio"]
    Uhat = np.linalg.svd(out["X"], full_matrices=False)[0][:, :r]

    print(f"\nr_true = {r}; no-jammer peak_ratio = {ref:.1f}; jammed peak_ratio = {jammed:.1f}")
    print(f"{'method':>7} {'r':>3} {'max_angle':>10} {'resid_jnr':>10} {'gps_loss':>9} {'peak':>7}")
    for name, U in [("U_true", U_true), ("Uhat", Uhat)]:
        res = metrics.residual_jnr_db(out["XJ"], U)
        loss = metrics.gps_loss_db(out["XG"], U)
        ang = np.degrees(metrics.max_angle(U, U_true))
        d = peak(metrics.project(out["X"], U))
        print(f"{name:>7} {U.shape[1]:>3} {ang:>9.2f}d {res:>8.1f}dB {loss:>7.2f}dB {d['peak_ratio']:>7.1f}")
        assert res < 0
        assert d["detected"]
        assert abs(10 * np.log10(d["peak_ratio"] / ref)) <= 3


def test_scale():
    cfg = replace(default_config(), M=16, L=32, K=20000)
    t = time.perf_counter()
    out = simulate(cfg, return_parts=False)
    dt = time.perf_counter() - t
    print(f"\nM=16 L=32 K=20000: simulate {dt:.2f} s, X {out['X'].shape}, {out['X'].nbytes / 1e6:.0f} MB")
    assert out["XJ"] is None and out["meta"]["U_true"] is None and out["meta"]["r_true"] is None
    assert dt < 5


def test_spatial_response_nulls_jammer():
    cfg = replace(default_config(), jammers=[Jammer(30.0, 60.0, "narrow", offset_hz=0.2e6)], gps=[])
    out = simulate(cfg)
    angles = np.linspace(-90, 90, 721)
    before = metrics.spatial_response(out["X"], cfg.M, cfg.L, cfg.fc, angles)
    after = metrics.spatial_response(metrics.project(out["X"], out["meta"]["U_true"]), cfg.M, cfg.L, cfg.fc, angles)
    i30 = np.argmin(np.abs(angles - 30))
    print(f"\nbeam at 30 deg: {before[i30]:.1f} dB before, {after[i30]:.1f} dB after projection")
    assert abs(angles[np.argmax(before)] - 30) < 1
    assert before[i30] > 55 and after[i30] < 5
