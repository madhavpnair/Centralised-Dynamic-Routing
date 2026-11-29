# Congestion to travel time on the OSM graph.
import h5py
import numpy as np
import pandas as pd
import osmnx as ox

from .paths import (
    SENSOR_PATH, GRAPH_PATH, PREDICTIONS_PATH, DYNAMIC_WEIGHTS_PATH, OUTPUT_DIR,
    TARGET_FEATURE, BETA, SAMPLE_IDX,
)


def inspect_congestion_scale(matches, matched_predictions_real):
    DATA_PATH = SENSOR_PATH

    with h5py.File(DATA_PATH, "r") as f:
        features = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in f["metadata/features"][:]
        ]

        raw_values = f["data/values"][:, :, TARGET_FEATURE]

        if "README" in f:
            readme = f["README"].asstr()[()]
            print("Dataset README:")
            print(readme[:3000])

    print("Target feature:", features[TARGET_FEATURE])
    print("Raw target shape:", raw_values.shape)

    print("\nOriginal target distribution:")
    print(pd.Series(raw_values.flatten()).describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ))

    gwn_indices = matches["gwn_index"].to_numpy(dtype=int)

    actual_matched = raw_values[:, gwn_indices]

    print("Actual matched sensor distribution:")
    print(pd.Series(actual_matched.flatten()).describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ))

    print("\nPredicted matched sensor distribution:")
    print(pd.Series(matched_predictions_real.flatten()).describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ))


def compute_dynamic_weights():
    G = ox.load_graphml(GRAPH_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    print("Graph nodes:", G.number_of_nodes())
    print("Graph edges:", G.number_of_edges())
    print("Prediction rows:", len(predictions))
    print("Prediction samples:", predictions["sample_idx"].nunique())
    print("Matched sensors:", predictions["sensor_id"].nunique())

    # ---- cell 90
    required_columns = {
        "sample_idx",
        "sensor_id",
        "predicted_congestion",
        "u",
        "v",
        "key"
    }

    missing = required_columns - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    predictions["u"] = predictions["u"].astype(int)
    predictions["v"] = predictions["v"].astype(int)
    predictions["key"] = predictions["key"].astype(int)

    matched_edges = (
        predictions[["u", "v", "key"]]
        .drop_duplicates()
    )

    missing_edges = []

    for row in matched_edges.itertuples(index=False):
        if not G.has_edge(row.u, row.v, row.key):
            missing_edges.append((row.u, row.v, row.key))

    print("Unique matched edges:", len(matched_edges))
    print("Edges missing from OSM graph:", len(missing_edges))

    if missing_edges:
        raise ValueError(f"Some mapped edges are absent from the graph: {missing_edges[:5]}")

    free_flow_times = {}

    for u, v, key, data in G.edges(keys=True, data=True):
        edge_id = (int(u), int(v), int(key))

        if "travel_time" in data:
            free_flow_time = float(data["travel_time"])

        elif "length" in data and "speed_kph" in data:
            length_m = float(data["length"])
            speed_mps = float(data["speed_kph"]) / 3.6

            if speed_mps <= 0:
                raise ValueError(f"Invalid speed for edge {edge_id}")

            free_flow_time = length_m / speed_mps

        else:
            raise ValueError(f"Missing travel-time information for edge {edge_id}")

        if not np.isfinite(free_flow_time) or free_flow_time <= 0:
            raise ValueError(f"Invalid free-flow travel time for edge {edge_id}")

        free_flow_times[edge_id] = free_flow_time

    predictions["edge_id"] = list(zip(
        predictions["u"],
        predictions["v"],
        predictions["key"]
    ))

    predictions["free_flow_time"] = predictions["edge_id"].map(free_flow_times)

    if predictions["free_flow_time"].isna().any():
        raise ValueError("Some prediction rows could not be assigned a free-flow time.")

    print("Free-flow travel times loaded.")
    print(predictions["free_flow_time"].describe())

    if not 0 <= BETA < 1:
        raise ValueError("BETA must be between 0 (inclusive) and 1 (exclusive).")

    predictions["congestion_clipped"] = predictions[
        "predicted_congestion"
    ].clip(0, 100)

    predictions["speed_fraction"] = (
        1 - BETA * predictions["congestion_clipped"] / 100
    )

    predictions["dynamic_travel_time"] = (
        predictions["free_flow_time"] / predictions["speed_fraction"]
    )

    predictions["travel_time_multiplier"] = (
        predictions["dynamic_travel_time"] / predictions["free_flow_time"]
    )

    print("Dynamic travel-time statistics:")
    print(predictions["dynamic_travel_time"].describe())

    print("\nTravel-time multiplier statistics:")
    print(predictions["travel_time_multiplier"].describe())

    print("\nAny invalid costs:",
          (~np.isfinite(predictions["dynamic_travel_time"])).any())

    print("Any costs below free-flow:",
          (predictions["dynamic_travel_time"] < predictions["free_flow_time"]).any())

    output_columns = [
        "sample_idx",
        "sensor_id",
        "u",
        "v",
        "key",
        "predicted_congestion",
        "congestion_clipped",
        "free_flow_time",
        "dynamic_travel_time",
        "travel_time_multiplier"
    ]

    dynamic_weights = predictions[output_columns].copy()

    output_path = DYNAMIC_WEIGHTS_PATH
    dynamic_weights.to_csv(output_path, index=False)

    print("Saved:", output_path)
    print("Rows:", len(dynamic_weights))
    print(dynamic_weights.head())

    return G, predictions, free_flow_times


def build_dynamic_graph(G, predictions, free_flow_times, sample_idx=SAMPLE_IDX):
    SAMPLE_IDX = sample_idx

    sample = predictions[
        predictions["sample_idx"] == SAMPLE_IDX
    ].copy()

    if sample.empty:
        raise ValueError(f"No predictions found for sample {SAMPLE_IDX}")

    if sample["edge_id"].duplicated().any():
        raise ValueError("Duplicate sensor predictions for an edge in this sample.")

    # Start with a copy of the original OSM graph.
    G_dynamic = G.copy()

    # Initially, every road retains its free-flow travel time.
    for u, v, key, data in G_dynamic.edges(keys=True, data=True):
        edge_id = (int(u), int(v), int(key))
        data["travel_time_dynamic"] = free_flow_times[edge_id]

    # Replace costs only for roads with GWN predictions.
    updated_count = 0

    for row in sample.itertuples(index=False):
        G_dynamic[row.u][row.v][row.key]["travel_time_dynamic"] = (
            row.dynamic_travel_time
        )
        updated_count += 1

    print("Prediction sample:", SAMPLE_IDX)
    print("Matched edges updated:", updated_count)
    print("Total graph edges:", G_dynamic.number_of_edges())

    # ---- cell 95
    baseline_costs = []
    dynamic_costs = []

    for u, v, key, data in G_dynamic.edges(keys=True, data=True):
        edge_id = (int(u), int(v), int(key))

        baseline_costs.append(free_flow_times[edge_id])
        dynamic_costs.append(data["travel_time_dynamic"])

    print("Baseline total edge travel time:",
          round(sum(baseline_costs), 2), "seconds")

    print("Dynamic total edge travel time:",
          round(sum(dynamic_costs), 2), "seconds")

    print("Edges with increased travel time:",
          sum(d > b for b, d in zip(baseline_costs, dynamic_costs)))

    print("Edges with unchanged travel time:",
          sum(np.isclose(d, b) for b, d in zip(baseline_costs, dynamic_costs)))

    # ---- cell 96
    dynamic_graph_path = OUTPUT_DIR / f"demo_graph_dynamic_sample_{SAMPLE_IDX}.graphml"

    ox.save_graphml(G_dynamic, dynamic_graph_path)

    print("Saved dynamic graph:", dynamic_graph_path)
    return G_dynamic
