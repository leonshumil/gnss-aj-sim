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
    phases: dict[int, float] = {}
    for i, (j, lead) in enumerate(zip(cfg.jammers, group_leaders(cfg.jammers))):
        if j.kind == "wide":
            raise NotImplementedError("wideband jammers come in part 2")
        if lead not in phases:
            phases[lead] = rngs["jam"][lead].uniform(0, 2 * np.pi)
        taus = delays(cfg.M, cfg.fc, j.angle_deg)
        S += db2amp(j.jnr_db) * narrowband(n, cfg.fs, cfg.fc, j.offset_hz, taus, phases[lead])
    return S
