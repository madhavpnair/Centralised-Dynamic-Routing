
# Driver: runs the complete Graph WaveNet + dynamic routing pipeline.

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]  # Demo/
PROJECT_ROOT = ROOT.parent                  # Repository root

# Make Demo/ importable when running as a script.
sys.path.insert(0, str(ROOT))

from src import data_preparation as dp
from src import traffic_forecaster as tf
from src import routing
from src import sensor_mapping
from src import congestion_travel_time as ctt
from src import timestamps

def step_data():
    print("\n========== DATA PREPARATION ==========")

    dp.add_weather_features()
    dp.add_road_features()


def step_train():
    print("\n========== MODEL SETUP ==========")

    values, node_ids, features, T, N, F = dp.load_final_dataset()

    normalized, split = dp.preprocess(
        values, features, node_ids, T, N, F
    )

    device = tf.get_device()

    train_loader, val_loader, test_loader = tf.make_loaders(
        normalized, split, device
    )

    dist = tf.load_distance_matrix(node_ids)
    supports = tf.build_supports(dist, device)

    model = tf.build_model(supports, features, device)

    return model, train_loader, val_loader, test_loader, features, device


def step_graph():
    print("\n========== ROUTING GRAPH ==========")

    routing.build_routing_graph()


def step_match():
    print("\n========== SENSOR MAPPING ==========")

    sensor_mapping.match_sensors_to_osm()
    sensor_mapping.map_to_gwn_index()


def step_predict():
    print("\n========== GRAPH WAVENET PREDICTION ==========")

    values, node_ids, features, T, N, F = dp.load_final_dataset()

    normalized, split = dp.preprocess(
        values, features, node_ids, T, N, F
    )

    device = tf.get_device()

    train_loader, val_loader, test_loader = tf.make_loaders(
        normalized, split, device
    )

    dist = tf.load_distance_matrix(node_ids)
    supports = tf.build_supports(dist, device)

    model = tf.build_model(supports, features, device)

    model, checkpoint, target_mean, target_std = (
        tf.load_trained_model(model, device)
    )

    predictions, predictions_real = tf.predict_test_set(
        model,
        test_loader,
        target_mean,
        target_std,
        device
    )

    tf.extract_matched_predictions(
        predictions,
        predictions_real
    )


def step_weights():
    print("\n========== DYNAMIC TRAVEL-TIME WEIGHTS ==========")

    G, predictions, free_flow_times = ctt.compute_dynamic_weights()

    ctt.build_dynamic_graph(
        G,
        predictions,
        free_flow_times
    )

    timestamps.load_timestamps()


def step_route():
    print("\n========== SEQUENTIAL SWSF-FP ROUTING ==========")

    script_path = ROOT / "app" / "run_sequential_swsf.py"

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        check=True
    )


STEPS = {
    "data": step_data,
    "graph": step_graph,
    "match": step_match,
    "predict": step_predict,
    "weights": step_weights,
    "route": step_route
}


def main():

    parser = argparse.ArgumentParser(
        description="Graph WaveNet + Dynamic SWSF-FP Routing Pipeline"
    )

    parser.add_argument(
        "--step",
        default="all",
        choices=list(STEPS) + ["train", "all"],
        help="Pipeline step to execute"
    )

    args = parser.parse_args()

    if args.step == "train":

        step_train()

    elif args.step == "all":

        pipeline_order = [
            "graph",
            "match",
            "predict",
            "weights",
            "route"
        ]

        for name in pipeline_order:

            print(f"\n\nStarting step: {name}")

            STEPS[name]()

        print("\n========== COMPLETE PIPELINE FINISHED ==========")

    else:

        STEPS[args.step]()


if __name__ == "__main__":
    main()
