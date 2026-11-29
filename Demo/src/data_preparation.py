# Data preparation: weather features, road features, final dataset, normalisation.

import gc
import shutil

import h5py
import numpy as np
import requests

from .paths import (
    RAW_PATH, WEATHER_PATH, ROAD_PATH, FINAL_PATH, OUTPUT_DIR, SCALER_PATH,
    SEQ_LEN, TARGET_FEATURE,
)


def add_weather_features():
    """Get weather features from API or pre-existing h5 file in path."""
    # Check the dimensions of the original full traffic dataset.
    with h5py.File(RAW_PATH, "r") as f:
        traffic_shape = f["data/values"].shape
        TIMESTAMPS, MAX_NODES, TRAFFIC_FEATURES = traffic_shape
        old_features = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in f["metadata/features"][:]
        ]
        node_ids = f["metadata/nodes"][:]

    print("Original traffic shape:", traffic_shape)
    print("Number of timestamps:", TIMESTAMPS)
    print("Number of nodes:", MAX_NODES)
    print("Traffic features:", TRAFFIC_FEATURES)

    # Check for an existing weather-enriched dataset

    use_existing_weather = False
    if WEATHER_PATH.exists():
        with h5py.File(WEATHER_PATH, "r") as f:
            existing_shape = f["data/values"].shape
            existing_features = [
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in f["metadata/features"][:]
            ]
            existing_nodes = f["metadata/nodes"][:]
            use_existing_weather = (
                existing_shape == (TIMESTAMPS, MAX_NODES, TRAFFIC_FEATURES + 3)
                and len(existing_features) == TRAFFIC_FEATURES + 3
                and np.array_equal(existing_nodes, node_ids)
            )

    # Reuse existing weather data or download it
    if use_existing_weather:
        print("Reusing existing weather-enriched dataset.")
        with h5py.File(WEATHER_PATH, "r") as f:
            weather_features = [
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in f["metadata/features"][:]
            ]
    else:
        print("Weather-enriched dataset not found.")
        print("Downloading historical weather data...")
        # Fetch hourly weather observations for Madrid.
        response = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": 40.4168,
                "longitude": -3.7038,
                "start_date": "2024-08-01",
                "end_date": "2024-08-31",
                "hourly": (
                    "temperature_2m,"
                    "relative_humidity_2m,"
                    "precipitation"
                ),
                "timezone": "Europe/Madrid",
            },
            timeout=120,
        )
        response.raise_for_status()
        hourly = response.json()["hourly"]

        # Construct the hourly weather feature matrix.
        weather_hourly = np.column_stack([
            hourly["temperature_2m"],
            hourly["relative_humidity_2m"],
            hourly["precipitation"],
        ]).astype(np.float32)

        # Convert hourly observations into 15-minute intervals.
        # Each hourly observation is repeated four times.
        weather_15min = np.repeat(weather_hourly, 4, axis=0)
        assert len(weather_15min) == TIMESTAMPS, (
            f"Weather timestamps: {len(weather_15min)}, "
            f"Traffic timestamps: {TIMESTAMPS}"
        )

        # Broadcast the regional weather observations across all sensors.
        # Weather is shared across nodes at the same timestamp.
        weather_all_sensors = np.broadcast_to(
            weather_15min[:, None, :],
            (TIMESTAMPS, MAX_NODES, 3)
        )

        weather_features = old_features + [
            "temperature_2m_C",
            "relative_humidity_2m_percent",
            "precipitation_mm",
        ]

        # Copy the original dataset to preserve its metadata and structure.
        shutil.copy2(RAW_PATH, WEATHER_PATH)
        # Replace the original traffic values with traffic + weather.
        with h5py.File(WEATHER_PATH, "r+") as f:
            attrs = dict(f["data/values"].attrs)
            del f["data/values"]
            new_values = f["data"].create_dataset(
                "values",
                shape=(TIMESTAMPS, MAX_NODES, TRAFFIC_FEATURES + 3),
                dtype=np.float32,
                chunks=(min(64, TIMESTAMPS), MAX_NODES, TRAFFIC_FEATURES + 3),
                compression="gzip",
                compression_opts=4,
            )

            # Write the enriched data in temporal chunks.
            for start in range(0, TIMESTAMPS, 64):
                end = min(start + 64, TIMESTAMPS)
                with h5py.File(RAW_PATH, "r") as raw:
                    traffic_chunk = raw["data/values"][start:end].astype(
                        np.float32
                    )
                new_values[start:end] = np.concatenate(
                    [
                        traffic_chunk,
                        weather_all_sensors[start:end]
                    ],
                    axis=2
                )
            # Preserve the original dataset attributes.
            for key, value in attrs.items():
                new_values.attrs[key] = value
            # Update feature metadata.
            del f["metadata/features"]
            f["metadata"].create_dataset(
                "features",
                data=np.asarray(
                    weather_features,
                    dtype=h5py.string_dtype("utf-8")
                )
            )

    print("Weather preprocessing complete.")
    print("Weather dataset:", WEATHER_PATH)
    print("Weather features:", len(weather_features))
    return weather_features


# Convert node identifiers into a consistent format for matching.
def node_key(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).strip()


def add_road_features():
    # Load road information
    with h5py.File(ROAD_PATH, "r") as f:
        road_values = f["data/values"][:].astype(np.float32)
        road_nodes = f["metadata/nodes"][:]
        road_features = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in f["metadata/features"][:]
        ]

    # Load the weather-enriched dataset metadata.
    with h5py.File(WEATHER_PATH, "r") as f:
        traffic_nodes = f["metadata/nodes"][:]
        traffic_features = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in f["metadata/features"][:]
        ]
        traffic_shape = f["data/values"].shape
        T, N, F = traffic_shape

    # Match road records to traffic sensors
    # Create a mapping from sensor ID to its corresponding road row.
    road_row_by_id = {
        node_key(node): i
        for i, node in enumerate(road_nodes)
    }

    # Identify traffic sensors without corresponding road records.
    missing = [
        node for node in traffic_nodes
        if node_key(node) not in road_row_by_id
    ]

    print("Traffic sensors:", len(traffic_nodes))
    print("Road sensors:", len(road_nodes))
    print("Unmatched sensors:", len(missing))

    if missing:
        raise ValueError(
            f"Missing road information for sensors: {missing[:5]}"
        )

    # Reorder road records to match the traffic sensor ordering.
    row_indices = [
        road_row_by_id[node_key(node)]
        for node in traffic_nodes
    ]

    road_aligned = road_values[row_indices]
    print("Aligned road feature shape:", road_aligned.shape)

    # Construct final feature metadata
    features = traffic_features + [
        f"road_{name}" for name in road_features
    ]
    EXPECTED_FEATURES = 49
    assert len(features) == EXPECTED_FEATURES, (
        f"Expected {EXPECTED_FEATURES} features, got {len(features)}"
    )
    print("Final feature count:", len(features))

    # Save the complete dataset
    shutil.copy2(WEATHER_PATH, FINAL_PATH)
    CHUNK_SIZE = 64
    with h5py.File(FINAL_PATH, "r+") as f:
        attrs = dict(f["data/values"].attrs)
        # Remove the previous traffic + weather dataset.
        del f["data/values"]
        # Create the final dataset with room for road features.
        new_values = f["data"].create_dataset(
            "values",
            shape=(T, N, len(features)),
            dtype=np.float32,
            chunks=(min(CHUNK_SIZE, T), N, len(features)),
            compression="gzip",
            compression_opts=4,
        )
        # Append static road information to each temporal chunk.
        with h5py.File(WEATHER_PATH, "r") as weather_file:
            weather_data = weather_file["data/values"]
            for start in range(0, T, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, T)
                # Read traffic and weather observations.
                traffic_weather_chunk = weather_data[start:end]
                # Broadcast static road features across this time chunk.
                road_chunk = np.broadcast_to(
                    road_aligned[None, :, :],
                    (end - start, N, road_aligned.shape[1])
                )
                # Concatenate all features.
                new_values[start:end] = np.concatenate(
                    [traffic_weather_chunk, road_chunk],
                    axis=2
                )
        # Preserve the original HDF5 dataset attributes.
        for key, value in attrs.items():
            new_values.attrs[key] = value
        # Update feature metadata.
        del f["metadata/features"]
        f["metadata"].create_dataset(
            "features",
            data=np.asarray(
                features,
                dtype=h5py.string_dtype("utf-8")
            )
        )

    print("\nFinal dataset saved:", FINAL_PATH)
    print("Final shape:", (T, N, len(features)))
    print("Timestamps:", T)
    print("Nodes:", N)
    print("Features:", len(features))


def load_final_dataset():
    # Read the final dataset dimensions and metadata.
    with h5py.File(FINAL_PATH, "r") as f:
        dataset = f["data/values"]
        T, N, F = dataset.shape
        node_ids = f["metadata/nodes"][:]
        features = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in f["metadata/features"][:]
        ]
        # Load the dataset into memory in temporal chunks.
        values = np.empty((T, N, F), dtype=np.float32)
        CHUNK_SIZE = 64
        for start in range(0, T, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, T)
            values[start:end] = dataset[start:end]

    # Verify dataset dimensions and feature configuration.
    print("Final dataset shape:", values.shape)
    print("Timestamps:", T)
    print("Nodes:", N)
    print("Features:", F)

    assert N == 2780, f"Expected 2780 nodes, got {N}"
    assert F == 49, f"Expected 49 features, got {F}"
    assert SEQ_LEN == 12
    assert features[TARGET_FEATURE] == "conges_levl"

    print("\nDataset loaded and validated successfully!")
    return values, node_ids, features, T, N, F


def preprocess(values, features, node_ids, T, N, F):
    """Imputes and normalises `values` IN PLACE (as the notebook did) and returns
    (normalized, split) where split = (train_start, train_stop, val_start, val_stop,
    test_start, test_stop)."""
    gc.collect()

    # Chronological split boundaries
    train_end = int(T * 0.70)
    val_end = int(T * 0.80)
    CHUNK_SIZE = 64

    print("Training timestamps:", train_end)
    print("Validation boundary:", val_end)
    print("Total timestamps:", T)

    assert F == 49, f"Expected 49 features, but found {F}."
    assert N == 2780, f"Expected 2780 nodes, but found {N}."

    # Feature groups:
    # 0–2  : Traffic
    # 3–5  : Weather
    # 6–48 : Road

    TRAFFIC_FEATURES = slice(0, 3)
    WEATHER_FEATURES = slice(3, 6)
    ROAD_FEATURES = slice(6, 49)

    # Invalid data points imputation methods

    # Per-node, per-feature
    sums = np.zeros((N, F), dtype=np.float64)
    counts = np.zeros((N, F), dtype=np.int64)

    # Global, per-feature
    global_sums = np.zeros(F, dtype=np.float64)
    global_counts = np.zeros(F, dtype=np.int64)

    for start in range(0, train_end, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, train_end)
        chunk = values[start:end]
        finite_mask = np.isfinite(chunk)
        sums += np.sum(
            chunk,
            axis=0,
            where=finite_mask,
            dtype=np.float64
        )
        counts += finite_mask.sum(axis=0)
        global_sums += np.sum(
            chunk,
            axis=(0, 1),
            where=finite_mask,
            dtype=np.float64
        )
        global_counts += finite_mask.sum(axis=(0, 1))

    # Global
    global_means = np.divide(
        global_sums,
        global_counts,
        out=np.zeros(F, dtype=np.float64),
        where=global_counts > 0
    )

    # Calculate per-node means
    node_means = np.divide(
        sums,
        counts,
        out=np.broadcast_to(
            global_means[None, :],
            (N, F)
        ).copy(),
        where=counts > 0
    ).astype(np.float32)

    node_means[:, WEATHER_FEATURES] = (
        global_means[WEATHER_FEATURES].astype(np.float32)
    )

    del sums, counts, global_sums, global_counts, global_means
    gc.collect()

    target_values = values[:, :, TARGET_FEATURE]
    finite_target = target_values[np.isfinite(target_values)]

    assert finite_target.size > 0, "No valid target values found."

    print("\nTarget feature:", features[TARGET_FEATURE])
    print("Target minimum:", finite_target.min())
    print("Target maximum:", finite_target.max())
    print("Target mean:", finite_target.mean())
    print("Negative target values:", (finite_target < 0).sum())

    del target_values, finite_target
    gc.collect()

    # Impute NaN and infinite values

    # Traffic and road features use node-specific means
    # Weather features use global means shared across nodes

    for start in range(0, T, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, T)
        chunk = values[start:end]
        bad_mask = ~np.isfinite(chunk)
        if bad_mask.any():
            np.copyto(
                chunk,
                node_means[None, :, :],
                where=bad_mask
            )
    del node_means
    gc.collect()

    # impputation check
    invalid_count = 0

    for start in range(0, T, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, T)
        invalid_count += int(
            (~np.isfinite(values[start:end])).sum()
        )
    print("\nRemaining invalid values:", invalid_count)
    assert invalid_count == 0, (
        "Invalid values remain after imputation!"
    )

    # road features are static
    road_reference = values[0, :, ROAD_FEATURES]
    road_is_static = True
    for start in range(0, T, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, T)
        if not np.allclose(
            values[start:end, :, ROAD_FEATURES],
            road_reference[None, :, :],
            rtol=1e-5,
            atol=1e-6
        ):
            road_is_static = False
            break

    assert road_is_static, (
        "Road features are not static across timestamps. "
        "Do not calculate their normalization statistics "
        "using only one timestamp."
    )

    print("Road features verified: static across timestamps.")

    # Initialize normalization arrays.
    mean = np.zeros((N, F), dtype=np.float64)
    std = np.ones((N, F), dtype=np.float64)

    # Traffic - per node
    traffic_sums = np.zeros((N, 3), dtype=np.float64)
    traffic_sq_sums = np.zeros((N, 3), dtype=np.float64)

    for start in range(0, train_end, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, train_end)
        traffic = values[start:end, :, TRAFFIC_FEATURES].astype(
            np.float64,
            copy=False
        )
        traffic_sums += traffic.sum(axis=0)
        traffic_sq_sums += np.square(traffic).sum(axis=0)

    traffic_mean = traffic_sums / train_end
    traffic_variance = np.maximum(
        (traffic_sq_sums / train_end) - np.square(traffic_mean),
        0.0
    )
    traffic_std = np.sqrt(traffic_variance)
    mean[:, TRAFFIC_FEATURES] = traffic_mean
    std[:, TRAFFIC_FEATURES] = traffic_std

    # Weather - global
    weather_sums = np.zeros(3, dtype=np.float64)
    weather_sq_sums = np.zeros(3, dtype=np.float64)
    weather_count = train_end * N

    for start in range(0, train_end, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, train_end)
        weather = values[start:end, :, WEATHER_FEATURES].astype(
            np.float64,
            copy=False
        )
        weather_sums += weather.sum(axis=(0, 1))
        weather_sq_sums += np.square(weather).sum(axis=(0, 1))

    weather_mean = weather_sums / weather_count
    weather_variance = np.maximum(
        (weather_sq_sums / weather_count) - np.square(weather_mean),
        0.0
    )
    weather_std = np.sqrt(weather_variance)

    # Assign the same weather statistics to every node.
    mean[:, WEATHER_FEATURES] = weather_mean[None, :]
    std[:, WEATHER_FEATURES] = weather_std[None, :]

    # Road - global statistics across nodes
    road_data = values[0, :, ROAD_FEATURES].astype(
        np.float64,
        copy=False
    )

    road_mean = road_data.mean(axis=0)
    road_std = road_data.std(axis=0)

    mean[:, ROAD_FEATURES] = road_mean[None, :]
    std[:, ROAD_FEATURES] = road_std[None, :]
    std[std < 1e-6] = 1.0

    # Save
    np.savez(
        SCALER_PATH,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        node_ids=node_ids
    )

    print("\nNormalization statistics saved.")

    # Normalize complete dataset
    mean = mean.astype(np.float32)
    std = std.astype(np.float32)

    for start in range(0, T, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, T)
        values[start:end] -= mean[None, :, :]
        values[start:end] /= std[None, :, :]

    normalized = values

    assert np.isfinite(normalized).all(), (
        "Normalization produced invalid values!"
    )

    print("\nNormalization complete.")
    print("Normalized shape:", normalized.shape)

    # DATASET SPLITTING
    train_start, train_stop = 0, train_end - SEQ_LEN
    val_start, val_stop = train_end - SEQ_LEN, val_end - SEQ_LEN
    test_start, test_stop = val_end - SEQ_LEN, T - SEQ_LEN

    print("\nDataset split complete.")
    print("Training samples:", train_stop - train_start)
    print("Validation samples:", val_stop - val_start)
    print("Testing samples:", test_stop - test_start)

    split = (train_start, train_stop, val_start, val_stop, test_start, test_stop)
    return normalized, split
