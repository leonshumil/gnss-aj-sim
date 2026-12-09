"""Signal generators: noise and jammers as complex baseband antenna streams."""
import numpy as np

from .array import delays
from .config import Config, Jammer


def db2amp(db: float) -> float:
    """Convert a power ratio in dB to an amplitude factor."""
    return 10 ** (db / 20)


def noise(M: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-power circular complex white Gaussian noise, shape (M, n)."""
    return (rng.standard_normal((M, n)) + 1j * rng.standard_normal((M, n))) / np.sqrt(2)


def narrowband(n: int, fs: float, fc: float, offset_hz: float,
               taus: np.ndarray, phase0: float) -> np.ndarray:
    """Unit-power tone at offset_hz, exactly delayed by taus (envelope + carrier), shape (M, n)."""
    t = np.arange(n) / fs
    tau = np.asarray(taus, dtype=float)[:, None]
    return np.exp(1j * (2 * np.pi * offset_hz * (t - tau) + phase0)) * np.exp(-2j * np.pi * fc * tau)


def wideband_spectrum(n: int, fs: float, bw_hz: float, offset_hz: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Random flat band-limited spectrum Z (n,) whose ifft has unit mean power exactly."""
    assert -fs / 2 < offset_hz - bw_hz / 2 and offset_hz + bw_hz / 2 < fs / 2, "band outside (-fs/2, fs/2)"
    f = np.fft.fftfreq(n, 1 / fs)
    band = np.abs(f - offset_hz) <= bw_hz / 2
    Z = np.zeros(n, dtype=np.complex128)
    Z[band] = (rng.standard_normal(band.sum()) + 1j * rng.standard_normal(band.sum())) / np.sqrt(2)
    return Z * (n / np.linalg.norm(Z))


def delay_spectrum(Z: np.ndarray, taus: np.ndarray, fs: float) -> np.ndarray:
    """Exact circular delay of ifft(Z) by each tau_m via a phase ramp, shape (M, n)."""
    f = np.fft.fftfreq(Z.shape[-1], 1 / fs)
    tau = np.asarray(taus, dtype=float)[:, None]
    return np.fft.ifft(Z * np.exp(-2j * np.pi * f * tau), axis=1)


def wideband(Z: np.ndarray, taus: np.ndarray, fs: float, fc: float) -> np.ndarray:
    """Wideband waveform at the antennas: delayed envelope times carrier phase, shape (M, n)."""
    return delay_spectrum(Z, taus, fs) * np.exp(-2j * np.pi * fc * np.asarray(taus, dtype=float))[:, None]


def group_leaders(jammers: list[Jammer]) -> list[int]:
    """Index of the first member of each jammer's coherent group (itself if ungrouped)."""
    first: dict[int, int] = {}
    leaders = []
    for i, j in enumerate(jammers):
        if j.group is None:
            leaders.append(i)
            continue
        lead = first.setdefault(j.group, i)
        ref = jammers[lead]
        assert (j.kind, j.offset_hz, j.bw_hz) == (ref.kind, ref.offset_hz, ref.bw_hz), \
            f"group {j.group}: members must share kind, offset_hz, bw_hz"
        leaders.append(lead)
    return leaders


def jammer_streams(cfg: Config, rngs: dict) -> np.ndarray:
    """Sum of all jammer streams at the antennas, shape (M, K+L-1)."""
    n = cfg.K + cfg.L - 1
    S = np.zeros((cfg.M, n), dtype=np.complex128)
    bases: dict[int, float | np.ndarray] = {}  # phase0 (narrow) or spectrum Z (wide), one per group
    for j, lead in zip(cfg.jammers, group_leaders(cfg.jammers)):
        rng = rngs["jam"][lead]
        taus = delays(cfg.M, cfg.fc, j.angle_deg)
        if j.kind == "narrow":
            if lead not in bases:
                bases[lead] = rng.uniform(0, 2 * np.pi)
            stream = narrowband(n, cfg.fs, cfg.fc, j.offset_hz, taus, bases[lead])
        elif j.kind == "wide":
            if lead not in bases:
                bases[lead] = wideband_spectrum(n, cfg.fs, j.bw_hz, j.offset_hz, rng)
            stream = wideband(bases[lead], taus, cfg.fs, cfg.fc)
        else:
            raise ValueError(f"unknown jammer kind {j.kind!r}")
        S += db2amp(j.jnr_db) * stream
    return S
