"""Grading tools: subspace projection, residual jammer, GPS loss, and GPS detection."""
import numpy as np
from scipy.linalg import subspace_angles

from .array import C, positions
from .signals import ca_replica

DETECT_THR = 20.0  # pure noise gives peak_ratio ~ ln(4000) ~ 8.5; GPS at -20 dB gives ~ 40


def detect(y: np.ndarray, prn: int, fs: float, doppler_hz: float,
           code_delay: float | None = None, thr: float = DETECT_THR) -> dict:
    """Doppler-wiped circular code correlation over 1 ms; detected if the peak stands out (at code_delay)."""
    n1f = fs * 1e-3
    n1 = int(round(n1f))
    assert n1 == n1f and len(y) >= n1, "need an integer number of samples per ms and >= 1 ms of data"
    n = np.arange(n1)
    yd = y[:n1] * np.exp(-2j * np.pi * doppler_hz * n / fs)
    corr = np.abs(np.fft.ifft(np.fft.fft(yd) * np.conj(np.fft.fft(ca_replica(prn, fs, n1))))) ** 2
    peak_idx = int(np.argmax(corr))
    off = np.abs((n - peak_idx + n1 // 2) % n1 - n1 // 2) > 2
    peak_ratio = float(corr[peak_idx] / corr[off].mean())

    def circ_dist(a: float, b: float) -> float:
        return abs((a - b + n1 / 2) % n1 - n1 / 2)

    detected = peak_ratio > thr and (code_delay is None or circ_dist(peak_idx, code_delay) <= 2)
    return {"peak_ratio": peak_ratio, "peak_idx": peak_idx, "detected": bool(detected), "corr": corr}


def project(X: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Remove span(U) from the columns of X: X - U (U^H X), without forming N x N."""
    return X - U @ (U.conj().T @ X)


def max_angle(U: np.ndarray, V: np.ndarray) -> float:
    """Largest principal angle between span(U) and span(V), radians."""
    return float(np.max(subspace_angles(U, V)))


def jammer_capture(XJ: np.ndarray, U: np.ndarray) -> float:
    """Fraction of jammer energy inside span(U): ||U^H XJ||_F^2 / ||XJ||_F^2 in [0, 1], any number of columns.

    Energy-weighted, so it saturates near 1 at high JNR: at 60 dB a capture of 0.999 still leaves 1e-3 of the
    jammer energy, i.e. about +30 dB over noise. Grade with residual_jnr_db, which reads that leftover directly.
    """
    total = np.linalg.norm(XJ) ** 2
    return float(np.linalg.norm(U.conj().T @ XJ) ** 2 / total) if total > 0 else float("nan")


def residual_jnr_db(XJ: np.ndarray, U: np.ndarray) -> float:
    """Jammer power left after projection, per entry, in dB relative to unit noise."""
    return float(10 * np.log10(np.linalg.norm(project(XJ, U)) ** 2 / XJ.size))


def gps_loss_db(XG: np.ndarray, U: np.ndarray) -> float:
    """Fraction of GPS energy kept after projection, in dB (<= 0)."""
    return float(10 * np.log10(np.linalg.norm(project(XG, U)) ** 2 / np.linalg.norm(XG) ** 2))


def spatial_response(X: np.ndarray, M: int, L: int, fc: float, angles_deg: np.ndarray) -> np.ndarray:
    """Narrowband beam power of the tap-0 rows of X toward each angle, dB re unit noise per antenna."""
    X0 = X[::L]  # rows m*L: antenna m, newest tap, (M, K)
    R = X0 @ X0.conj().T / X0.shape[1]
    A = np.exp(-2j * np.pi * fc * np.sin(np.deg2rad(np.asarray(angles_deg)))[:, None] * positions(M, fc) / C)
    return 10 * np.log10(np.einsum("am,mn,an->a", A.conj(), R, A).real / M)
