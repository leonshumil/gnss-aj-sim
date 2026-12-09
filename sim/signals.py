"""Signal generators: noise, jammers and GPS C/A as complex baseband antenna streams."""
from functools import lru_cache

import numpy as np

from .array import delays, moving_delays
from .config import Config, Jammer

CHIP_RATE = 1.023e6
CA_TAPS = {1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9),
           6: (2, 10), 7: (1, 8), 8: (2, 9), 9: (3, 10), 10: (2, 3)}


def db2amp(db: float) -> float:
    """Convert a power ratio in dB to an amplitude factor."""
    return 10 ** (db / 20)


def noise(M: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-power circular complex white Gaussian noise, shape (M, n)."""
    return (rng.standard_normal((M, n)) + 1j * rng.standard_normal((M, n))) / np.sqrt(2)


def narrowband(n: int, fs: float, fc: float, offset_hz: float,
               taus: np.ndarray, phase0: float) -> np.ndarray:
    """Unit-power tone at offset_hz, exactly delayed (envelope + carrier) by taus (M,) or per sample (M, n)."""
    t = np.arange(n) / fs
    tau = np.asarray(taus, dtype=float)
    tau = tau[:, None] if tau.ndim == 1 else tau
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


def wideband(Z: np.ndarray, taus: np.ndarray, fs: float, fc: float,
             carrier_taus: np.ndarray | None = None) -> np.ndarray:
    """Wideband waveform at the antennas, shape (M, n): envelope delayed by taus (exact), times carrier phase.

    For a moving source pass carrier_taus (M, n) = tau_m(t) and taus at the mean angle: envelope delays are
    ~ns against 250 ns per sample, so the envelope stays put; the carrier phase carries the direction.
    """
    ct = np.asarray(taus, dtype=float)[:, None] if carrier_taus is None else carrier_taus
    return delay_spectrum(Z, taus, fs) * np.exp(-2j * np.pi * fc * ct)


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
        t = np.arange(n) / cfg.fs
        moving = j.rate_deg_s != 0
        track = moving_delays(cfg.M, cfg.fc, j.angle_deg, j.rate_deg_s, t) if moving else None
        if j.kind == "narrow":
            if lead not in bases:
                bases[lead] = rng.uniform(0, 2 * np.pi)
            taus = track if moving else delays(cfg.M, cfg.fc, j.angle_deg)
            stream = narrowband(n, cfg.fs, cfg.fc, j.offset_hz, taus, bases[lead])
        elif j.kind == "wide":
            if lead not in bases:
                bases[lead] = wideband_spectrum(n, cfg.fs, j.bw_hz, j.offset_hz, rng)
            mean_angle = j.angle_deg + j.rate_deg_s * t.mean()
            stream = wideband(bases[lead], delays(cfg.M, cfg.fc, mean_angle), cfg.fs, cfg.fc, track)
        else:
            raise ValueError(f"unknown jammer kind {j.kind!r}")
        S += db2amp(j.jnr_db) * stream
    return S


@lru_cache(maxsize=None)
def _ca_bits(prn: int) -> tuple[int, ...]:
    """Raw 0/1 C/A chips for one PRN from the G1/G2 shift registers."""
    s1, s2 = CA_TAPS[prn]
    g1, g2 = [1] * 10, [1] * 10
    bits = []
    for _ in range(1023):
        bits.append(g1[9] ^ g2[s1 - 1] ^ g2[s2 - 1])
        g1 = [g1[2] ^ g1[9]] + g1[:9]
        g2 = [g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]] + g2[:9]
    return tuple(bits)


def ca_code(prn: int) -> np.ndarray:
    """GPS C/A Gold code of one PRN as +1/-1, shape (1023,)."""
    return 1.0 - 2.0 * np.array(_ca_bits(prn))


def ca_replica(prn: int, fs: float, n: int) -> np.ndarray:
    """C/A code sampled at fs starting at chip 0: c[k] = code[floor(k*1.023e6/fs) mod 1023], shape (n,)."""
    return ca_code(prn)[np.floor(np.arange(n) * CHIP_RATE / fs).astype(int) % 1023]


def lowpass(S: np.ndarray, fs: float, bw_hz: float) -> np.ndarray:
    """Ideal low-pass along time: zero FFT bins with |f| > bw/2 (circular over the buffer, like wideband)."""
    f = np.fft.fftfreq(S.shape[-1], 1 / fs)
    return np.fft.ifft(np.fft.fft(S, axis=-1) * (np.abs(f) <= bw_hz / 2), axis=-1)


def gps_streams(cfg: Config, rngs: dict) -> tuple[np.ndarray, dict[int, float]]:
    """Sum of GPS satellite streams (M, K+L-1) and each PRN's code delay in row 0 of X (samples).

    With cfg.frontend_bw_hz set, each satellite's unit-power stream is low-passed like a real receiver front end
    (about +-1 MHz) and rescaled to unit power before the snr_db gain; None keeps the unfiltered chips.
    """
    n = cfg.K + cfg.L - 1
    n1 = cfg.fs * 1e-3
    S = np.zeros((cfg.M, n), dtype=np.complex128)
    code_delay: dict[int, float] = {}
    for g, rng in zip(cfg.gps, rngs["gps"]):
        t0 = rng.uniform(0, 1e-3)
        phase0 = rng.uniform(0, 2 * np.pi)
        tau = delays(cfg.M, cfg.fc, g.angle_deg)[:, None]
        t = np.arange(n) / cfg.fs - tau
        chip = np.floor((t + t0) * CHIP_RATE).astype(int) % 1023
        u = ca_code(g.prn)[chip] * np.exp(1j * (2 * np.pi * g.doppler_hz * t + phase0)) * np.exp(
            -2j * np.pi * cfg.fc * tau)
        if cfg.frontend_bw_hz is not None:
            u = lowpass(u, cfg.fs, cfg.frontend_bw_hz)
            u /= np.sqrt(np.mean(np.abs(u) ** 2))
        S += db2amp(g.snr_db) * u
        code_delay[g.prn] = float((-(t0 * cfg.fs + cfg.L - 1)) % n1)
    return S, code_delay
