# OTFS-ISAC Vehicular Simulator

Open `index.html` in any modern browser. It is an offline, zero-dependency interactive simulator.

The calculations implement the paper's monostatic sensing relations: range-to-delay, velocity-to-round-trip Doppler, OTFS delay-Doppler bin placement, and half-wavelength ULA predictive beamforming gain.

## Python reference model

`otfs_isac.py` contains a reproducible single-path, integer-bin delay-Doppler QPSK simulation with AWGN. It can be used as a starting point for multi-path or fractional-Doppler research experiments.

```powershell
python -m pip install -r requirements.txt
python run_demo.py
```

The browser and Python versions intentionally share the same sensing formulas and a single-path DD-channel assumption.
