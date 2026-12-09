"""Scenario configuration: jammers, GPS satellites, array and sampling parameters."""
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Jammer:
    """One jammer; jammers sharing a non-None group share one base waveform (coherent)."""
    angle_deg: float
    jnr_db: float
    kind: Literal["narrow", "wide"]
    offset_hz: float = 0.0
    bw_hz: float = 0.0
    group: int | None = None
    rate_deg_s: float = 0.0  # angle sweep over the record: theta(t) = angle_deg + rate_deg_s * t


@dataclass
class Gps:
    """One GPS satellite signal."""
    prn: int
    angle_deg: float
    snr_db: float = -20.0
    doppler_hz: float = 0.0


@dataclass
class Config:
    """Full simulation configuration."""
    M: int = 8
    L: int = 16
    K: int = 4000
    fs: float = 4e6
    fc: float = 1.57542e9
    jammers: list[Jammer] = field(default_factory=list)
    gps: list[Gps] = field(default_factory=list)
    seed: int = 0
    frontend_bw_hz: float | None = None  # receiver low-pass on GPS (~2 MHz in real front ends); None = raw chips


def default_config() -> Config:
    """Return the default scenario (fresh objects every call)."""
    return Config(
        jammers=[
            Jammer(angle_deg=30.0, jnr_db=60.0, kind="narrow", offset_hz=0.2e6),
            Jammer(angle_deg=-40.0, jnr_db=60.0, kind="wide", bw_hz=1e6, offset_hz=0.0),
        ],
        gps=[Gps(prn=1, angle_deg=10.0, snr_db=-20.0, doppler_hz=1e3)],
        seed=0,
    )
