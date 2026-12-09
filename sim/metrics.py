"""Grading tools: GPS acquisition-style detection on a cleaned row of X."""
import numpy as np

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
