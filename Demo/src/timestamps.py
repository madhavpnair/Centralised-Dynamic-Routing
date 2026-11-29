# Timestamps of the dataset.
import h5py
import pandas as pd

from .paths import SENSOR_PATH


def load_timestamps():
    with h5py.File(SENSOR_PATH, "r") as f:
        times = f["metadata/times"][:]
        times = pd.to_datetime([t.decode() for t in times])

    print("Total timestamps:", len(times))
    print("First timestamps:")
    print(times[:5])

    print("\nTest timestamps (assuming chronological 80/10/20 split):")
    print("First:", times[int(len(times) * 0.8) + int(len(times) * 0.1)])
    print("Last:", times[-1])
    return times
