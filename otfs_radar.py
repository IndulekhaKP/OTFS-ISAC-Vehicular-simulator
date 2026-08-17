"""Delay-Doppler matched-filter radar demonstrator for integer-bin OTFS paths."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

C = 299_792_458.0


@dataclass(frozen=True)
class RadarTarget:
    range_m: float
    radial_velocity_mps: float
    coefficient: complex = 1 + 0j


def target_bins(target: RadarTarget, delay_bins: int, doppler_bins: int, subcarrier_spacing_hz: float, carrier_hz: float) -> tuple[int, int]:
    """Map monostatic target parameters to nearest cyclic OTFS DD bins."""
    delay_s = 2 * target.range_m / C
    doppler_hz = 2 * target.radial_velocity_mps * carrier_hz / C
    delay = round(delay_s * delay_bins * subcarrier_spacing_hz)
    doppler = round(doppler_hz * doppler_bins / subcarrier_spacing_hz)
    return int(delay) % delay_bins, int(doppler) % doppler_bins


def apply_targets(dd_tx: np.ndarray, targets: list[RadarTarget], subcarrier_spacing_hz: float, carrier_hz: float, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Apply a sparse integer-bin monostatic DD channel and complex AWGN."""
    m, n = dd_tx.shape
    received = np.zeros_like(dd_tx, dtype=complex)
    for target in targets:
        delay, doppler = target_bins(target, m, n, subcarrier_spacing_hz, carrier_hz)
        received += target.coefficient * np.roll(np.roll(dd_tx, delay, axis=0), doppler, axis=1)
    sigma = math.sqrt(np.mean(np.abs(received) ** 2) / (2 * 10 ** (snr_db / 10)))
    return received + sigma * (rng.standard_normal(received.shape) + 1j * rng.standard_normal(received.shape))


def matched_filter_profile(dd_tx: np.ndarray, dd_rx: np.ndarray) -> np.ndarray:
    """Circular 2-D correlation profile indexed by (delay, Doppler) bin."""
    return np.abs(np.fft.ifft2(np.fft.fft2(dd_rx) * np.conj(np.fft.fft2(dd_tx)))) ** 2


def strongest_peaks(profile: np.ndarray, count: int = 1, guard: tuple[int, int] = (2, 2)) -> list[tuple[int, int, float]]:
    """Return strongest non-maximum-suppressed (delay, Doppler, power) peaks."""
    work = profile.copy()
    peaks: list[tuple[int, int, float]] = []
    for _ in range(count):
        delay, doppler = np.unravel_index(np.argmax(work), work.shape)
        power = float(work[delay, doppler])
        if power <= 0:
            break
        peaks.append((int(delay), int(doppler), power))
        for di in range(-guard[0], guard[0] + 1):
            for dj in range(-guard[1], guard[1] + 1):
                work[(delay + di) % work.shape[0], (doppler + dj) % work.shape[1]] = 0
    return peaks


def bins_to_physical(delay_bin: int, doppler_bin: int, delay_bins: int, doppler_bins: int, subcarrier_spacing_hz: float, carrier_hz: float) -> tuple[float, float]:
    """Convert DD bins to monostatic range (m) and radial velocity (m/s)."""
    signed_doppler = doppler_bin if doppler_bin <= doppler_bins // 2 else doppler_bin - doppler_bins
    range_m = delay_bin * C / (2 * delay_bins * subcarrier_spacing_hz)
    velocity_mps = signed_doppler * C * subcarrier_spacing_hz / (2 * doppler_bins * carrier_hz)
    return range_m, velocity_mps
