"""Run the default OTFS-ISAC scenario and print the result as JSON."""
import json

from otfs_isac import Scenario, simulate


if __name__ == "__main__":
    result = simulate(Scenario(x_m=20, y_m=60, speed_mps=15, comm_snr_db=12), seed=42)
    print(json.dumps(result, indent=2))
