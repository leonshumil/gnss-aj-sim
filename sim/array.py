"""Uniform linear array geometry (half-wavelength spacing, antenna 0 at origin)."""
import numpy as np

C = 299792458.0


def positions(M: int, fc: float) -> np.ndarray:
    """Antenna positions x_m = m * lambda/2 in metres, shape (M,)."""
    return np.arange(M) * (C / fc) / 2


def delays(M: int, fc: float, angle_deg: float) -> np.ndarray:
    """Arrival delays tau_m = x_m sin(theta) / c in seconds, shape (M,)."""
    return positions(M, fc) * np.sin(np.deg2rad(angle_deg)) / C
