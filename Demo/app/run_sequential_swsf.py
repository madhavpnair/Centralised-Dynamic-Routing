
from pathlib import Path
import sys
import time
import json
import argparse

import networkx as nx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Algorithms.DynamicSWSF_FP import DynamicSWSF_FP


GRAPH_PATH = PROJECT_ROOT / "Demo/data/processed/demo_graph.graphml"

CSV_PATH = PROJECT_ROOT / "Demo/data/processed/gwn_osm_dynamic_weights.csv"

OUTPUT_PATH = PROJECT_ROOT / "Demo/data/processed/sequential_swsf_results.csv"

ROUTES_OUTPUT_PATH = PROJECT_ROOT / "Demo/data/processed/vehicle_routes.csv"

SINK_OSM_ID = "414253841"

TOLERANCE = 1e-6
STOP_ON_ERROR = True


def clean_id(value):
    value = str(value).strip()

    try:
        return str(int(float(value)))
    except ValueError:
        return value


def clean_key(value):
    value = str(value).strip()

    try:
        return int(float(value))
    except ValueError:
        return value


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="GWN + congestion-aware SWSF-FP routing"
    )

    parser.add_argument(
        "--vehicles",
        nargs="+",
        required=True,
        help="Source OSM node IDs for all vehicles"
    )

    parser.add_argument(
        "--lambda",
        dest="penalty",
        type=float,
        default=3.0,
        help="Congestion penalty in seconds per vehicle"
    )

    args = parser.parse_args()

    if args.penalty < 0:
        parser.error("Congestion penalty cannot be negative.")

    if not args.vehicles:
        parser.error("At least one vehicle source is required.")

    return args


def build_adjacency(graph, nodes, node_to_idx):

    N = list(range(len(nodes)))

    E = {u: [] for u in N}
    Pred = {u: [] for u in N}

    min_edges = {}

    for u, v, key, data in graph.edges(
        keys=True, data=True
    ):

        ui = node_to_idx[clean_id(u)]
        vi = node_to_idx[clean_id(v)]

        weight = float(data["travel_time"])

        pair = (ui, vi)

        if (
            pair not in min_edges
            or weight < min_edges[pair]
        ):
            min_edges[pair] = weight

    for (u, v), weight in min_edges.items():

        E[u].append((v, weight))
        Pred[v].append((u, weight))

    return N, E, Pred


def update_swsf(
    graph,
    nodes,
    node_to_idx,
    U,
    d_swsf,
    sink_idx
):

    if not U:
        return d_swsf, 0.0

    N, E, Pred = build_adjacency(
        graph, nodes, node_to_idx
    )

    start = time.perf_counter()

    result = DynamicSWSF_FP(
        N,
        E,
        Pred,
        list(U),
        d_swsf,
        sink_idx
    )

    elapsed = time.perf_counter() - start

    if result is not None:
        d_swsf = result

    return d_swsf, elapsed


def reconstruct_route(
    graph,
    source_id,
    sink_id,
    nodes,
    node_to_idx,
    distances
):

    source = next(
        (
            node for node in nodes
            if clean_id(node) == clean_id(source_id)
        ),
        None
    )

    if source is None:
        return None

    current = source

    route_nodes = [clean_id(current)]
    route_edges = []

    visited = {current}

    while clean_id(current) != clean_id(sink_id):

        choices = []

        for _, v, key, data in graph.out_edges(
            current, keys=True, data=True
        ):

            if v in visited:
                continue

            v_idx = node_to_idx[clean_id(v)]
            remaining_distance = distances[v_idx]

            if remaining_distance == float("inf"):
                continue

            weight = float(data["travel_time"])

            total_cost = weight + remaining_distance

            choices.append((
                total_cost,
                clean_id(v),
                str(key),
                v,
                key,
                weight
            ))

        if not choices:
            return None

        best = min(
            choices,
            key=lambda x: (x[0], x[1], x[2])
        )

        _, _, _, next_node, key, weight = best

        route_edges.append({
            "u": clean_id(current),
            "v": clean_id(next_node),
            "key": str(key),
            "travel_time": weight
        })

        current = next_node

        visited.add(current)
        route_nodes.append(clean_id(current))

        if len(route_nodes) > len(nodes):
            return None

    return {
        "route_nodes": route_nodes,
        "route_edges": route_edges,
        "travel_time": sum(
            edge["travel_time"] for edge in route_edges
        )
    }


def compare_distances(d_swsf, d_dijkstra, nodes):

    max_error = 0.0
    mismatches = 0

    for i, node in enumerate(nodes):

        expected = d_dijkstra.get(
            node, float("inf")
        )

        actual = d_swsf[i]

        if (
            expected == float("inf")
            and actual == float("inf")
        ):
            continue

        if (
            expected == float("inf")
            or actual == float("inf")
        ):
            mismatches += 1
            continue

        error = abs(expected - actual)

        max_error = max(max_error, error)

        if error > TOLERANCE:
            mismatches += 1

    return mismatches, max_error


args = parse_arguments()

vehicle_sources = [
    clean_id(source) for source in args.vehicles
]

LAMBDA = args.penalty

VEHICLES = {
    f"V{i + 1}": source
    for i, source in enumerate(vehicle_sources)
}


print("Loading original Madrid graph...")

G = nx.read_graphml(GRAPH_PATH)

if not G.is_directed():
    raise ValueError("Expected a directed road graph.")

if not isinstance(G, nx.MultiDiGraph):
    G = nx.MultiDiGraph(G)

nodes = list(G.nodes())

node_to_idx = {
    clean_id(node): i
    for i, node in enumerate(nodes)
}

if clean_id(SINK_OSM_ID) not in node_to_idx:
    raise ValueError(
        f"Sink {SINK_OSM_ID} not found in graph."
    )

sink_idx = node_to_idx[clean_id(SINK_OSM_ID)]

for vehicle, source_id in VEHICLES.items():

    if source_id not in node_to_idx:
        raise ValueError(
            f"Source for {vehicle} not found: {source_id}"
        )

    if source_id == clean_id(SINK_OSM_ID):
        raise ValueError(
            f"{vehicle} source is already the sink."
        )


for u, v, key, data in G.edges(
    keys=True, data=True
):

    if "travel_time" not in data:
        raise ValueError(
            f"Missing travel_time for {u} -> {v}"
        )

    data["travel_time"] = float(
        data["travel_time"]
    )


print("Nodes:", len(nodes))
print("Edges:", G.number_of_edges())
print("Sink:", SINK_OSM_ID)
print("Vehicles:", len(VEHICLES))
print("Vehicle sources:", VEHICLES)
print("Congestion penalty:", LAMBDA)


edge_lookup = {}
static_weights = {}

for u, v, key, data in G.edges(
    keys=True, data=True
):

    edge_key = (u, v, key)

    static_weights[edge_key] = float(
        data["travel_time"]
    )

    lookup_key = (
        clean_id(u),
        clean_id(v),
        clean_key(key)
    )

    edge_lookup[lookup_key] = edge_key


print("\nCalculating initial shortest paths...")

G_reverse = G.reverse(copy=False)

initial_distances = nx.single_source_dijkstra_path_length(
    G_reverse,
    SINK_OSM_ID,
    weight="travel_time"
)

d_swsf = [float("inf")] * len(nodes)

for node, distance in initial_distances.items():

    d_swsf[node_to_idx[clean_id(node)]] = distance

print("Initially reachable nodes:", len(initial_distances))
print(
    "Initially unreachable nodes:",
    len(nodes) - len(initial_distances)
)


print("\nLoading GWN predictions...")

df = pd.read_csv(CSV_PATH)

required_columns = {
    "sample_idx",
    "u",
    "v",
    "key",
    "dynamic_travel_time"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing CSV columns: {missing}"
    )

df["sample_idx"] = df["sample_idx"].astype(int)

samples = sorted(df["sample_idx"].unique())

print("Number of timestamps:", len(samples))
print("Total predicted edge records:", len(df))


results = []
route_records = []

total_swsf_time = 0.0
total_dijkstra_time = 0.0
total_pipeline_time = 0.0

successful_samples = 0

print("\nStarting GWN + congestion-aware routing...\n")


for sample_idx, sample in df.groupby(
    "sample_idx", sort=True
):

    start_pipeline = time.perf_counter()

    # Reset to original weights at the beginning of each sample.
    base_weights = static_weights.copy()

    # Apply the current sample's GWN predictions.
    for row in sample.itertuples(index=False):

        lookup_key = (
            clean_id(row.u),
            clean_id(row.v),
            clean_key(row.key)
        )

        if lookup_key not in edge_lookup:
            raise ValueError(
                f"Edge not found: {lookup_key}"
            )

        edge_key = edge_lookup[lookup_key]

        new_weight = float(row.dynamic_travel_time)

        if new_weight <= 0:
            raise ValueError(
                f"Invalid travel time: {new_weight}"
            )

        base_weights[edge_key] = new_weight


    # Update the graph with the current GWN weights.
    U = set()
    affected_vertices = set()
    base_updated_edges = 0

    for edge_key, new_weight in base_weights.items():

        u, v, key = edge_key

        old_weight = float(
            G[u][v][key]["travel_time"]
        )

        if abs(new_weight - old_weight) > 1e-12:

            G[u][v][key]["travel_time"] = new_weight

            ui = node_to_idx[clean_id(u)]

            U.add(ui)
            affected_vertices.add(ui)

            base_updated_edges += 1


    # Update shortest-path distances after GWN changes.
    d_swsf, swsf_time = update_swsf(
        G,
        nodes,
        node_to_idx,
        U,
        d_swsf,
        sink_idx
    )


    # Reset vehicle penalties for this sample.
    vehicle_count = {}

    penalty_updated_edges = 0
    vehicles_assigned = 0


    # Assign vehicles sequentially.
    for vehicle, source_id in VEHICLES.items():

        route = reconstruct_route(
            G,
            source_id,
            SINK_OSM_ID,
            nodes,
            node_to_idx,
            d_swsf
        )

        if route is None:

            route_records.append({
                "sample_idx": sample_idx,
                "vehicle": vehicle,
                "source": source_id,
                "sink": SINK_OSM_ID,
                "route_found": False,
                "gnn_only_travel_time": None,
                "travel_time_before_own_penalty": None,
                "travel_time_after_own_penalty": None,
                "route_nodes": json.dumps([]),
                "route_edges": json.dumps([])
            })

            continue


        vehicles_assigned += 1


        # Travel time using GWN weights only.
        # This is the cost of the selected route without penalties.
        base_travel_time = sum(
            base_weights[
                edge_lookup[
                    (
                        edge["u"],
                        edge["v"],
                        clean_key(edge["key"])
                    )
                ]
            ]
            for edge in route["route_edges"]
        )


        # Travel time before applying this vehicle's own penalty.
        # This includes penalties from previously assigned vehicles.
        travel_time_before_penalty = route["travel_time"]


        U_penalty = set()


        # Apply this vehicle's congestion penalty.
        for edge in route["route_edges"]:

            edge_key = edge_lookup[
                (
                    edge["u"],
                    edge["v"],
                    clean_key(edge["key"])
                )
            ]

            vehicle_count[edge_key] = (
                vehicle_count.get(edge_key, 0) + 1
            )

            new_weight = (
                base_weights[edge_key]
                + LAMBDA * vehicle_count[edge_key]
            )

            u, v, key = edge_key

            old_weight = float(
                G[u][v][key]["travel_time"]
            )

            if abs(new_weight - old_weight) > 1e-12:

                G[u][v][key]["travel_time"] = new_weight

                ui = node_to_idx[clean_id(u)]

                U_penalty.add(ui)
                affected_vertices.add(ui)

                penalty_updated_edges += 1


        # Travel time of the same route after its own penalty.
        travel_time_after_penalty = sum(
            G[u][v][key]["travel_time"]
            for u, v, key in [
                edge_lookup[
                    (
                        edge["u"],
                        edge["v"],
                        clean_key(edge["key"])
                    )
                ]
                for edge in route["route_edges"]
            ]
        )


        # Record the vehicle's travel times and route.
        route_records.append({

            "sample_idx": sample_idx,

            "vehicle": vehicle,

            "source": source_id,

            "sink": SINK_OSM_ID,

            "route_found": True,

            "gnn_only_travel_time": base_travel_time,

            "travel_time_before_own_penalty": travel_time_before_penalty,

            "travel_time_after_own_penalty": travel_time_after_penalty,

            "route_nodes": json.dumps(
                route["route_nodes"]
            ),

            "route_edges": json.dumps(
                route["route_edges"]
            )
        })


        # Update shortest paths before assigning the next vehicle.
        d_swsf, penalty_time = update_swsf(
            G,
            nodes,
            node_to_idx,
            U_penalty,
            d_swsf,
            sink_idx
        )

        swsf_time += penalty_time


    # Validate final distances after all vehicles are assigned.
    start = time.perf_counter()

    d_dijkstra = nx.single_source_dijkstra_path_length(
        G.reverse(copy=False),
        SINK_OSM_ID,
        weight="travel_time"
    )

    dijkstra_time = time.perf_counter() - start

    mismatches, max_error = compare_distances(
        d_swsf,
        d_dijkstra,
        nodes
    )

    correct = mismatches == 0

    pipeline_time = (
        time.perf_counter() - start_pipeline
    )


    results.append({

        "sample_idx": sample_idx,

        "predicted_edges": len(sample),

        "base_updated_edges": base_updated_edges,

        "penalty_updated_edges": penalty_updated_edges,

        "affected_vertices": len(affected_vertices),

        "vehicles_assigned": vehicles_assigned,

        "swsf_time_ms": swsf_time * 1000,

        "dijkstra_time_ms": dijkstra_time * 1000,

        "pipeline_time_ms": pipeline_time * 1000,

        "max_error": max_error,

        "mismatches": mismatches,

        "correct": correct

    })


    total_swsf_time += swsf_time
    total_dijkstra_time += dijkstra_time
    total_pipeline_time += pipeline_time

    if correct:
        successful_samples += 1


    if sample_idx % 25 == 0 or not correct:

        print(
            f"Sample {sample_idx:3d} | "
            f"Base updates: {base_updated_edges:3d} | "
            f"Penalty updates: {penalty_updated_edges:3d} | "
            f"Vehicles: {vehicles_assigned} | "
            f"SWSF-FP: {swsf_time * 1000:8.3f} ms | "
            f"Dijkstra: {dijkstra_time * 1000:8.3f} ms | "
            f"Error: {max_error:.8f} | "
            f"Correct: {correct}"
        )


    if not correct and STOP_ON_ERROR:

        print("\nERROR: Distance mismatch detected.")
        print("Stopping at sample:", sample_idx)

        break


# Save results.
results_df = pd.DataFrame(results)
routes_df = pd.DataFrame(route_records)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

routes_df.to_csv(
    ROUTES_OUTPUT_PATH,
    index=False
)


processed_samples = len(results)

print("\n" + "=" * 60)
print("GWN + CONGESTION-AWARE SWSF-FP RESULTS")
print("=" * 60)

print("Total timestamps:", len(samples))
print("Processed timestamps:", processed_samples)

print(
    "Successful timestamps:",
    successful_samples
)

print(
    "Failed timestamps:",
    processed_samples - successful_samples
)

print(
    "Total vehicle routes recorded:",
    len(route_records)
)


if processed_samples > 0:

    print("\nAverage execution times:")

    print(
        f"SWSF-FP: "
        f"{total_swsf_time / processed_samples * 1000:.3f} ms"
    )

    print(
        f"Dijkstra: "
        f"{total_dijkstra_time / processed_samples * 1000:.3f} ms"
    )

    print(
        f"Full pipeline: "
        f"{total_pipeline_time / processed_samples * 1000:.3f} ms"
    )

    if total_swsf_time > 0:

        print(
            f"\nSWSF-FP vs Dijkstra speedup: "
            f"{total_dijkstra_time / total_swsf_time:.3f}x"
        )

    print(
        "\nMaximum distance error:",
        results_df["max_error"].max()
    )


print("\nResults saved to:")
print(OUTPUT_PATH)
print(ROUTES_OUTPUT_PATH)

print("=" * 60)
