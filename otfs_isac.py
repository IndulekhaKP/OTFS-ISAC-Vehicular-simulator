"""Small, reproducible OTFS-ISAC vehicular simulation core.

The sensing relations follow Yuan et al., IEEE JSTSP 2021:
    gamma = 2 * range / c
    omega = 2 * speed * fc * sin(theta) / c
The communications experiment uses the integer-bin DD equivalent channel,
which is appropriate when delay/Doppler are aligned to the OTFS grid.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any

import numpy as np

C = 299_792_458.0


@dataclass(frozen=True)
class Scenario:
    x_m: float = 20.0
    y_m: float = 50.0
    speed_mps: float = 15.0
    carrier_hz: float = 3e9
    subcarrier_spacing_hz: float = 6e3
    delay_bins: int = 128
    doppler_bins: int = 30
    tx_antennas: int = 64
    beam_error_deg: float = 1.0
    comm_snr_db: float = 12.0
    sensing_snr_100m_db: float = 20.0


def sensing_parameters(s: Scenario) -> dict[str, float]:
    """Return range, angle, round-trip sensing delay/Doppler and DD resolutions."""
    distance = math.hypot(s.x_m, s.y_m)
    theta = math.asin(s.x_m / distance)
    gamma = 2.0 * distance / C
    # The vehicle velocity is along the road (the x axis).  theta is measured
    # from broadside (the y axis), hence the radial component is v*sin(theta).
    radial_speed = s.speed_mps * math.sin(theta)
    omega = 2.0 * radial_speed * s.carrier_hz / C
    frame_duration = s.doppler_bins / s.subcarrier_spacing_hz
    delay_bin = gamma * s.delay_bins * s.subcarrier_spacing_hz
    doppler_bin = omega * frame_duration
    range_resolution = C / (2.0 * s.delay_bins * s.subcarrier_spacing_hz)
    doppler_resolution = s.subcarrier_spacing_hz / s.doppler_bins
    velocity_resolution = C * doppler_resolution / (2.0 * s.carrier_hz * max(abs(math.sin(theta)), 1e-12))
    return {
        "range_m": distance,
        "angle_deg": math.degrees(theta),
        "round_trip_delay_s": gamma,
        "radar_doppler_hz": omega,
        "delay_bin": delay_bin,
        "doppler_bin": doppler_bin,
        "range_resolution_m": range_resolution,
        "doppler_resolution_hz": doppler_resolution,
        "velocity_resolution_mps": velocity_resolution,
        "frame_duration_s": frame_duration,
    }


def beamforming_gain_db(s: Scenario) -> float:
    """Normalized half-wavelength ULA gain for a predicted beam direction."""
    p = sensing_parameters(s)
    theta = math.radians(p["angle_deg"])
    predicted = theta + math.radians(s.beam_error_deg)
    elements = np.arange(s.tx_antennas)
    array_sum = np.exp(1j * math.pi * elements * (math.sin(theta) - math.sin(predicted))).sum()
    return float(10.0 * math.log10(max(abs(array_sum) ** 2 / s.tx_antennas, 1e-15)))


def qpsk_grid(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    bits = rng.integers(0, 2, size=(n, m, 2))
    return ((2 * bits[..., 0] - 1) + 1j * (2 * bits[..., 1] - 1)) / math.sqrt(2)


def dd_channel(tx: np.ndarray, delay_bin: int, doppler_bin: int, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Integer-delay/integer-Doppler circular DD channel with unit complex gain."""
    shifted = np.roll(np.roll(tx, doppler_bin, axis=0), delay_bin, axis=1)
    noise_sigma = math.sqrt(1.0 / (2.0 * 10 ** (snr_db / 10.0)))
    noise = noise_sigma * (rng.standard_normal(tx.shape) + 1j * rng.standard_normal(tx.shape))
    return shifted + noise


def qpsk_detect(rx: np.ndarray) -> np.ndarray:
    return (np.where(rx.real >= 0, 1, -1) + 1j * np.where(rx.imag >= 0, 1, -1)) / math.sqrt(2)


def simulate(scenario: Scenario = Scenario(), seed: int = 7) -> dict[str, Any]:
    """Run a one-frame QPSK OTFS DD-domain experiment and return JSON-ready results."""
    rng = np.random.default_rng(seed)
    sensing = sensing_parameters(scenario)
    delay_index = int(round(sensing["delay_bin"])) % scenario.delay_bins
    doppler_index = int(round(sensing["doppler_bin"])) % scenario.doppler_bins
    tx = qpsk_grid(scenario.doppler_bins, scenario.delay_bins, rng)
    rx = dd_channel(tx, delay_index, doppler_index, scenario.comm_snr_db, rng)
    equalized = np.roll(np.roll(rx, -doppler_index, axis=0), -delay_index, axis=1)
    detected = qpsk_detect(equalized)
    bit_errors = int((detected.real != tx.real).sum() + (detected.imag != tx.imag).sum())
    total_bits = 2 * tx.size
    gain_db = beamforming_gain_db(scenario)
    echo_snr_db = scenario.sensing_snr_100m_db + gain_db - 40.0 * math.log10(sensing["range_m"] / 100.0)
    return {
        "scenario": asdict(scenario),
        "sensing": sensing,
        "channel": {"delay_index": delay_index, "doppler_index": doppler_index, "model": "single-path integer-bin DD + AWGN"},
        "communications": {"modulation": "QPSK", "bit_errors": bit_errors, "total_bits": total_bits, "ber": bit_errors / total_bits},
        "beamforming_gain_db": gain_db,
        "predicted_echo_snr_db": echo_snr_db,
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
