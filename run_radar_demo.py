"""Run a reproducible two-target OTFS range-velocity estimation demonstration."""
from __future__ import annotations

from otfs_radar import RadarTarget, apply_targets, bins_to_physical, matched_filter_profile, strongest_peaks
from otfs_waveform import qpsk
import numpy as np

M, N, DELTA_F, FC = 128, 30, 6e3, 3e9
rng = np.random.default_rng(12)
tx = qpsk((M, N), rng)
# Values are deliberately grid-aligned: delay bins 2/5 and Doppler bins 2/-3.
targets = [RadarTarget(390.35, 19.99, 1.0 + 0j), RadarTarget(975.89, -29.98, 0.7j)]
rx = apply_targets(tx, targets, DELTA_F, FC, snr_db=18, rng=rng)
profile = matched_filter_profile(tx, rx)

print("Estimated OTFS radar peaks")
for delay_bin, doppler_bin, power in strongest_peaks(profile, count=2):
    range_m, velocity_mps = bins_to_physical(delay_bin, doppler_bin, M, N, DELTA_F, FC)
    print(f"  delay={delay_bin:3d}, doppler={doppler_bin:3d}: range={range_m:7.2f} m, radial velocity={velocity_mps:6.2f} m/s, power={power:.1f}")
