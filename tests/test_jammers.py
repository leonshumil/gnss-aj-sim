"""Part 2: wideband jammer with exact frequency-domain delay."""
import numpy as np

from sim import Config, Jammer, build_X
from sim.rng import make_rngs
from sim.signals import delay_spectrum, jammer_streams, wideband_spectrum


def count(X: np.ndarray, tol: float = 1e-3) -> int:
    """Number of singular values with sigma_i / sigma_1 > tol."""
    s = np.linalg.svd(X, compute_uv=False)
    return int((s / s[0] > tol).sum())


def wide_count(L: int, bw_hz: float, angles=(30.0,), group: int | None = None) -> int:
    """Count for noise-free wideband jammers sharing one band."""
    cfg = Config(L=L, jammers=[Jammer(a, 60.0, "wide", bw_hz=bw_hz, group=group) for a in angles])
    return count(build_X(jammer_streams(cfg, make_rngs(cfg)), L))


def spectrum(n: int = 4015, bw_hz: float = 1e6, offset_hz: float = 0.0) -> np.ndarray:
    return wideband_spectrum(n, 4e6, bw_hz, offset_hz, np.random.default_rng(1))


def test_delay_zero_and_integer():
    Z = spectrum()
    x = np.fft.ifft(Z)
    np.testing.assert_allclose(delay_spectrum(Z, np.array([0.0]), 4e6)[0], x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(delay_spectrum(Z, np.array([3 / 4e6]), 4e6)[0], np.roll(x, 3),
                               rtol=0, atol=1e-10)


def test_unit_power():
    for bw, off in [(1e6, 0.0), (0.25e6, 0.5e6), (2e6, -0.8e6)]:
        assert abs(np.mean(np.abs(np.fft.ifft(spectrum(bw_hz=bw, offset_hz=off))) ** 2) - 1) < 1e-12


def slepian_count(L: int, bw_hz: float, fs: float = 4e6, tol: float = 1e-3) -> int:
    """Theoretical count: sqrt-eigenvalues of the L x L flat-band covariance above tol."""
    d = np.arange(L)[:, None] - np.arange(L)[None, :]
    s = np.sqrt(np.clip(np.linalg.eigvalsh(bw_hz / fs * np.sinc(bw_hz / fs * d)), 0, None))
    return int((s / s.max() > tol).sum())


def test_check3_one_wide():
    # B(L-1)/fs + 1 = 4.75 counts the strong values; at 1e-3 the prolate (Slepian) tail adds more.
    c, theory = wide_count(16, 1e6), slepian_count(16, 1e6)
    print(f"\nwide 1 MHz, L=16: count = {c}, Slepian theory = {theory}, B(L-1)/fs+1 = 4.75")
    assert c >= 3 and abs(c - theory) <= 1


def test_sweep_L_bw():
    Ls, bws = [8, 16, 32], [0.25e6, 0.5e6, 1e6, 2e6]
    table = np.array([[wide_count(L, bw) for bw in bws] for L in Ls])
    print("\nL \\ bw[MHz] " + "".join(f"{bw / 1e6:>6}" for bw in bws))
    for L, row in zip(Ls, table):
        print(f"{L:>11} " + "".join(f"{c:>6}" for c in row))
    assert (np.diff(table, axis=0) >= 0).all() and (np.diff(table, axis=1) >= 0).all()


def test_coherence_group():
    single = wide_count(16, 1e6)
    free = wide_count(16, 1e6, angles=(30.0, -20.0))
    grouped = wide_count(16, 1e6, angles=(30.0, -20.0), group=0)
    print(f"\nsingle {single}, ungrouped {free}, grouped {grouped}")
    assert grouped < free
