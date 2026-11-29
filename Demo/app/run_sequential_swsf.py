
from pathlib import Path
import sys
import time

import networkx as nx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Algorithms.DynamicSWSF_FP import DynamicSWSF_FP


GRAPH_PATH = PROJECT_ROOT / "Demo/data/processed/demo_graph.graphml"

CSV_PATH = (
    PROJECT_ROOT
    / "Demo/data/processed/gwn_osm_dynamic_weights.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "Demo/data/processed/sequential_swsf_results.csv"
)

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


def build_adjacency(graph, nodes, node_to_idx):

    N = list(range(len(nodes)))

    E = {u: [] for u in N}
    Pred = {u: [] for u in N}

    # Keep the minimum weight among parallel edges.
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

if SINK_OSM_ID not in node_to_idx:
    raise ValueError(
        f"Sink {SINK_OSM_ID} not found in graph."
    )

sink_idx = node_to_idx[SINK_OSM_ID]

# Convert GraphML travel times to floats.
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


edge_lookup = {}

for u, v, key in G.edges(keys=True):

    lookup_key = (
        clean_id(u),
        clean_id(v),
        clean_key(key)
    )

    edge_lookup[lookup_key] = (u, v, key)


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

total_swsf_time = 0.0
total_dijkstra_time = 0.0
total_pipeline_time = 0.0

successful_samples = 0

print("\nStarting sequential experiment...\n")


for sample_idx, sample in df.groupby(
    "sample_idx", sort=True
):

    start_pipeline = time.perf_counter()

    U = set()
    updated_edges = 0

    for row in sample.itertuples(index=False):

        u_id = clean_id(row.u)
        v_id = clean_id(row.v)
        key_id = clean_key(row.key)

        lookup_key = (u_id, v_id, key_id)

        if lookup_key not in edge_lookup:
            raise ValueError(
                f"Edge not found: {lookup_key}"
            )

        u, v, key = edge_lookup[lookup_key]

        new_weight = float(
            row.dynamic_travel_time
        )

        if new_weight <= 0:
            raise ValueError(
                f"Invalid travel time: {new_weight}"
            )

        old_weight = float(
            G[u][v][key]["travel_time"]
        )

        # Only update edges whose weights changed.
        if abs(new_weight - old_weight) > 1e-12:

            G[u][v][key]["travel_time"] = new_weight

            # SWSF-FP must reconsider the edge's source.
            U.add(node_to_idx[u_id])

            updated_edges += 1


    N, E, Pred = build_adjacency(
        G, nodes, node_to_idx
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

    swsf_time = time.perf_counter() - start

    if result is not None:
        d_swsf = result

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

        "updated_edges": updated_edges,

        "affected_vertices": len(U),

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
            f"Updated edges: {updated_edges:3d} | "
            f"Affected vertices: {len(U):3d} | "
            f"SWSF-FP: {swsf_time * 1000:8.3f} ms | "
            f"Dijkstra: {dijkstra_time * 1000:8.3f} ms | "
            f"Error: {max_error:.8f} | "
            f"Correct: {correct}"
        )

    if not correct and STOP_ON_ERROR:

        print("\nERROR: Distance mismatch detected.")
        print("Stopping at sample:", sample_idx)

        break


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


processed_samples = len(results)

print("\n" + "=" * 60)
print("SEQUENTIAL GWN + SWSF-FP INTEGRATION RESULTS")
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
        f"Full incremental pipeline: "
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

print("=" * 60)
