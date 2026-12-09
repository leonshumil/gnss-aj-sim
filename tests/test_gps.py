"""Part 3: GPS C/A code, satellite streams, and acquisition-style detection."""
import numpy as np
import pytest

from sim import Config, Gps, build_X, default_config, metrics
from sim.build import streams
from sim.signals import _ca_bits, ca_code

OCTAL_FIRST10 = {1: "1440", 2: "1620", 3: "1710", 4: "1744", 5: "1133",
                 6: "1455", 7: "1131", 8: "1454", 9: "1626", 10: "1504"}


@pytest.mark.parametrize("prn", range(1, 11))
def test_ca_code(prn):
    c = ca_code(prn)
    assert c.shape == (1023,) and (c == -1).sum() == 512
    ac = np.rint(np.fft.ifft(np.abs(np.fft.fft(c)) ** 2).real).astype(int)
    assert ac[0] == 1023 and set(ac[1:]) <= {-65, -1, 63}
    assert int("".join(map(str, _ca_bits(prn)[:10])), 2) == int(OCTAL_FIRST10[prn], 8)


def row0(cfg: Config, jammers: bool = True, noise: bool = True) -> tuple[np.ndarray, dict]:
    """Row 0 of X built from the selected stream parts, plus code delays."""
    S_J, S_G, S_W, code_delay = streams(cfg)
    S = S_G + (S_J if jammers else 0) + (S_W if noise else 0)
    return build_X(S, cfg.L)[0], code_delay


def test_truth_code_delay():
    cfg = Config(gps=[Gps(1, 10.0, doppler_hz=1e3)])
    y, cd = row0(cfg, noise=False)
    r = metrics.detect(y, 1, cfg.fs, 1e3)
    n1 = int(cfg.fs * 1e-3)
    assert abs((r["peak_idx"] - round(cd[1]) + n1 // 2) % n1 - n1 // 2) <= 1


def detect_default(jammers: bool, doppler: float | None = None) -> dict:
    """Detect PRN 1 on row 0 of the default scenario."""
    cfg = default_config()
    g = cfg.gps[0]
    y, cd = row0(cfg, jammers=jammers)
    return metrics.detect(y, g.prn, cfg.fs, g.doppler_hz if doppler is None else doppler, cd[g.prn])


def test_check4_detected_without_jammers():
    r = detect_default(jammers=False)
    print(f"\nno jammers: peak_ratio = {r['peak_ratio']:.1f}")
    assert r["detected"]


def test_check5_not_detected_with_jammers():
    r = detect_default(jammers=True)
    print(f"\njammed: peak_ratio = {r['peak_ratio']:.1f}")
    assert not r["detected"]


def test_print_no_doppler_removal():
    r = detect_default(jammers=False, doppler=0.0)
    print(f"\nno jammers, Doppler not removed: peak_ratio = {r['peak_ratio']:.1f}, detected = {r['detected']}")


def test_print_gps_rank():
    cfg = Config(gps=[Gps(1, 10.0, doppler_hz=1e3)])
    _, S_G, _, _ = streams(cfg)
    s = np.linalg.svd(build_X(S_G, cfg.L), compute_uv=False)
    c = int((s / s[0] > 1e-3).sum())
    print(f"\none satellite, noise-free: count sigma_i/sigma_1 > 1e-3 = {c} (expect ~L = {cfg.L})")
