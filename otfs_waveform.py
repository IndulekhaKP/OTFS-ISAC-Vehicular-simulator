"""Minimal NumPy OTFS waveform primitives using rectangular pulses.

The transforms follow the ISFFT/SFFT and Zak-domain workflow used in the
reference OTFS implementations.  Array order is (delay bins M, Doppler bins N).
"""
from __future__ import annotations

import math
import numpy as np


def qpsk(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Generate unit-average-energy Gray-equivalent QPSK symbols."""
    bits = rng.integers(0, 2, size=(*shape, 2))
    return ((2 * bits[..., 0] - 1) + 1j * (2 * bits[..., 1] - 1)) / math.sqrt(2)


def isfft(dd: np.ndarray) -> np.ndarray:
    """Delay-Doppler to time-frequency transform (unitary convention)."""
    m, n = dd.shape
    return np.fft.fft(np.fft.ifft(dd, axis=0), axis=1) * math.sqrt(n / m)


def sfft(tf: np.ndarray) -> np.ndarray:
    """Inverse of :func:`isfft`, returning a delay-Doppler symbol grid."""
    m, n = tf.shape
    return np.fft.fft(np.fft.ifft(tf, axis=1), axis=0) * math.sqrt(m / n)


def heisenberg(tf: np.ndarray) -> np.ndarray:
    """Rectangular-pulse Heisenberg transform: TF grid to time samples."""
    m, _ = tf.shape
    return (np.fft.ifft(tf, axis=0) * math.sqrt(m)).reshape(-1, order="F")


def wigner(samples: np.ndarray, delay_bins: int, doppler_bins: int) -> np.ndarray:
    """Matched rectangular receive pulse: time samples back to TF grid."""
    blocks = samples.reshape((delay_bins, doppler_bins), order="F")
    return np.fft.fft(blocks, axis=0) / math.sqrt(delay_bins)


def modulate(dd: np.ndarray) -> np.ndarray:
    return heisenberg(isfft(dd))


def demodulate(samples: np.ndarray, delay_bins: int, doppler_bins: int) -> np.ndarray:
    return sfft(wigner(samples, delay_bins, doppler_bins))
