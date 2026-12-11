"""x_02 helpers: coherent / partially correlated jammer scenarios and their predicted spikes.

Scenarios (default array and GPS, sim.default_config): wideband jammers are 60 dB, 1 MHz, offset 0.
- c1_jammers(variant): "incoherent" (30 / -40 deg, no group), "coherent" (both group 1), "single" (-40 deg only).
- partial_jammers(x), x = 1 - rho^2: A at 30 deg (group 1, 60 dB); at -40 deg B_c (group 1, 60 + 10 log10 rho^2) and B_i
  (no group, 60 + 10 log10 x). A JNR of -inf dB is a zero-amplitude jammer (sim: db2amp(-inf) = 0); it is kept in the
  list so every jammer keeps its random stream (sim draws jammer i from rngs["jam"][i] of its group leader).
- narrow_jammers(df): tones at 30 deg, 0.2 MHz and at -40 deg, 0.2 MHz + df (no group; same frequency = coherent).
- c4_jammers(sep): coherent wideband pair, A at -40 deg and B at -40 + sep deg (group 1).
measured_corr(cfg, a, b): |<S_a, S_b>| / (|S_a| |S_b|) on antenna 0 between jammer a's stream and the sum of the
  streams in b (sim.signals.jammer_streams with the other jammers' amplitudes set to zero).
"""
import math
from dataclasses import replace

import numpy as np

from analysis.common import mp_edge
from sim import default_config
from sim.array import delays
from sim.config import Config, Jammer
from sim.rng import make_rngs
from sim.signals import jammer_streams

WIDE_BW = 1e6
JNR = 60.0
NARROW_OFF = 0.2e6


def db(x: float) -> float:
    """10 log10 x, with log of 0 = -inf (no warning)."""
    return -math.inf if x == 0 else 10 * math.log10(x)


def wide(angle: float, jnr: float = JNR, group: int | None = None) -> Jammer:
    return Jammer(angle_deg=angle, jnr_db=jnr, kind="wide", offset_hz=0.0, bw_hz=WIDE_BW, group=group)


def c1_jammers(variant: str) -> list[Jammer]:
    if variant == "incoherent":
        return [wide(30.0), wide(-40.0)]
    if variant == "coherent":
        return [wide(30.0, group=1), wide(-40.0, group=1)]
    if variant == "single":
        return [wide(-40.0)]
    raise ValueError(variant)


def partial_jammers(x: float) -> list[Jammer]:
    """x = 1 - rho^2 in [0, 1]."""
    assert 0.0 <= x <= 1.0, x
    return [wide(30.0, group=1), wide(-40.0, JNR + db(1.0 - x), group=1), wide(-40.0, JNR + db(x))]


def narrow_jammers(df: float) -> list[Jammer]:
    return [Jammer(30.0, JNR, "narrow", offset_hz=NARROW_OFF), Jammer(-40.0, JNR, "narrow", offset_hz=NARROW_OFF + df)]


def c4_jammers(sep: float) -> list[Jammer]:
    return [wide(-40.0, group=1), wide(-40.0 + sep, group=1)]


def config(jammers: list[Jammer]) -> Config:
    return replace(default_config(), jammers=jammers)


def _streams_of(cfg: Config, keep: set[int]) -> np.ndarray:
    js = [j if i in keep else replace(j, jnr_db=-math.inf) for i, j in enumerate(cfg.jammers)]
    c = replace(cfg, jammers=js)
    return jammer_streams(c, make_rngs(c))


def measured_corr(cfg: Config, a: int, b: set[int]) -> float:
    sa, sb = _streams_of(cfg, {a})[0], _streams_of(cfg, b)[0]
    den = np.linalg.norm(sa) * np.linalg.norm(sb)
    return float(abs(np.vdot(sa, sb)) / den) if den > 0 else float("nan")


def array_gain(cfg: Config, angle1: float, angle2: float) -> float:
    """|a1 + a2|^2 / M at the carrier (coherent pair, equal amplitudes, in phase at antenna 0)."""
    a = lambda ang: np.exp(-2j * np.pi * cfg.fc * delays(cfg.M, cfg.fc, ang))       # noqa: E731
    return float(np.linalg.norm(a(angle1) + a(angle2)) ** 2 / cfg.M)


def height_db(ell, beta: float):
    """Asymptotic spike height above the MP edge in dB (eigenvalue units); NaN if ell <= sqrt(beta)."""
    ell = np.asarray(ell, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = 10 * np.log10((1 + ell) * (1 + beta / ell) / mp_edge(beta) ** 2)
    return np.where(ell > np.sqrt(beta), h, np.nan)


def kept_count(ells, beta: float, m_db: float) -> int:
    h = height_db(ells, beta)
    return int(np.sum(np.nan_to_num(h, nan=-np.inf) >= m_db))


def tone_corr(df: float, K: int, fs: float) -> float:
    """|Dirichlet| correlation of two unit tones df apart over K samples."""
    x = math.pi * df * K / fs
    return 1.0 if x == 0 else abs(math.sin(x) / (K * math.sin(x / K)))


def orth_fraction(cfg: Config, angle: float, others: list[tuple[float, float]]) -> float:
    """Fraction of a(angle)'s power orthogonal to v = sum of amp * a(angle_j) over others (carrier steering vectors).
    Post-hoc (x_02): the uncorrelated part B_i at -40 deg shares its direction with the coherent A + B_c source, so
    only this fraction of each B_i spike forms a separate spike."""
    a = lambda ang: np.exp(-2j * np.pi * cfg.fc * delays(cfg.M, cfg.fc, ang))       # noqa: E731
    v = sum(amp * a(ang) for ang, amp in others)
    b = a(angle)
    return float(1 - abs(np.vdot(v, b)) ** 2 / (np.linalg.norm(v) ** 2 * np.linalg.norm(b) ** 2))
