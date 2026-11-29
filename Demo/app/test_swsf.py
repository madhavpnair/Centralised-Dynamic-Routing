
from pathlib import Path
import sys
import time

import networkx as nx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Algorithms.DynamicSWSF_FP import DynamicSWSF_FP


GRAPH_PATH = PROJECT_ROOT / "Demo/data/processed/demo_graph.graphml"

CSV_PATH = PROJECT_ROOT / "Demo/data/processed/gwn_osm_dynamic_weights.csv"

SINK_OSM_ID = "414253841"

SAMPLE_IDX = 0



def clean_id(value):
    """Convert numeric IDs read by pandas/GraphML to consistent strings."""
    value = str(value).strip()

    try:
        return str(int(float(value)))
    except ValueError:
        return value


def clean_key(value):
    """Normalise GraphML and CSV edge keys."""
    value = str(value).strip()

    try:
        return int(float(value))
    except ValueError:
        return value



print("Loading original Madrid graph...")

G = nx.read_graphml(GRAPH_PATH)

if not G.is_directed():
    raise ValueError("Expected a directed road graph.")

if not isinstance(G, nx.MultiDiGraph):
    G = nx.MultiDiGraph(G)

nodes = list(G.nodes())
node_to_idx = {node: i for i, node in enumerate(nodes)}

if SINK_OSM_ID not in node_to_idx:
    raise ValueError(f"Sink {SINK_OSM_ID} not found in graph.")

sink_idx = node_to_idx[SINK_OSM_ID]

# Convert edge travel times to floats
for u, v, key, data in G.edges(keys=True, data=True):
    data["travel_time"] = float(data["travel_time"])

print("Nodes:", len(nodes))
print("Edges:", G.number_of_edges())
print("Sink:", SINK_OSM_ID)


def build_adjacency(graph):

    N = list(range(len(nodes)))
    E = {u: [] for u in N}
    Pred = {u: [] for u in N}

    # Keep minimum weight among parallel edges
    min_edges = {}

    for u, v, key, data in graph.edges(keys=True, data=True):

        ui = node_to_idx[u]
        vi = node_to_idx[v]
        weight = float(data["travel_time"])

        pair = (ui, vi)

        if pair not in min_edges or weight < min_edges[pair]:
            min_edges[pair] = weight

    for (u, v), weight in min_edges.items():
        E[u].append((v, weight))
        Pred[v].append((u, weight))

    return N, E, Pred



print("\nCalculating baseline shortest paths...")

G_reverse = G.reverse(copy=False)

baseline_distances = nx.single_source_dijkstra_path_length(
    G_reverse,
    SINK_OSM_ID,
    weight="travel_time"
)

d_base = [float("inf")] * len(nodes)

for node, distance in baseline_distances.items():
    d_base[node_to_idx[node]] = distance

print("Reachable nodes:", len(baseline_distances))
print("Unreachable nodes:", len(nodes) - len(baseline_distances))



print("\nLoading GWN dynamic weights...")

df = pd.read_csv(CSV_PATH)

sample = df[df["sample_idx"] == SAMPLE_IDX].copy()

if sample.empty:
    raise ValueError(f"No predictions found for sample_idx={SAMPLE_IDX}")

print("Sample:", SAMPLE_IDX)
print("Predicted edge updates:", len(sample))



G_dynamic = G.copy()
U = set()

updated_edges = 0

for _, row in sample.iterrows():

    u = clean_id(row["u"])
    v = clean_id(row["v"])
    key = clean_key(row["key"])

    new_weight = float(row["dynamic_travel_time"])

    if u not in G_dynamic or v not in G_dynamic[u]:
        raise ValueError(f"Edge {u} -> {v} not found in graph.")

    # Find the exact parallel edge
    matching_key = None

    for graph_key in G_dynamic[u][v]:
        if clean_key(graph_key) == key:
            matching_key = graph_key
            break

    if matching_key is None:
        raise ValueError(
            f"Edge key {key} not found for {u} -> {v}"
        )

    G_dynamic[u][v][matching_key]["travel_time"] = new_weight

    U.add(node_to_idx[u])
    updated_edges += 1


print("Successfully updated edges:", updated_edges)
print("Affected source vertices:", len(U))



N, E_dynamic, Pred_dynamic = build_adjacency(G_dynamic)


print("\nRunning SWSF-FP...")

d_swsf = d_base.copy()

start = time.perf_counter()

result = DynamicSWSF_FP(
    N,
    E_dynamic,
    Pred_dynamic,
    list(U),
    d_swsf,
    sink_idx
)

swsf_time = time.perf_counter() - start

if result is not None:
    d_swsf = result


print("Running fresh Dijkstra...")

start = time.perf_counter()

d_dijkstra = nx.single_source_dijkstra_path_length(
    G_dynamic.reverse(copy=False),
    SINK_OSM_ID,
    weight="travel_time"
)

dijkstra_time = time.perf_counter() - start



print("\nComparing results...")

correct = True
max_error = 0.0
mismatches = 0

for i, node in enumerate(nodes):

    expected = d_dijkstra.get(node, float("inf"))
    actual = d_swsf[i]

    if expected == float("inf") and actual == float("inf"):
        continue

    if expected == float("inf") or actual == float("inf"):
        correct = False
        mismatches += 1
        continue

    error = abs(expected - actual)
    max_error = max(max_error, error)

    if error > 1e-6:
        correct = False
        mismatches += 1



print("\n" + "=" * 50)
print("GWN + SWSF-FP INTEGRATION TEST")
print("=" * 50)

print("Graph nodes:", len(nodes))
print("Graph edges:", G.number_of_edges())
print("GWN sample:", SAMPLE_IDX)
print("Updated edges:", updated_edges)
print("Affected vertices:", len(U))

print(f"\nSWSF-FP time: {swsf_time * 1000:.3f} ms")
print(f"Dijkstra time: {dijkstra_time * 1000:.3f} ms")

print(f"\nMaximum distance error: {max_error:.10f}")
print("Mismatched nodes:", mismatches)
print("Correct:", correct)

if swsf_time > 0:
    print(f"Speedup: {dijkstra_time / swsf_time:.3f}x")

print("=" * 50)
