
from pathlib import Path
import osmnx as ox
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "Demo/data/processed"

OSM_XML = DATA_DIR / "madrid-roads.osm"
OUTPUT = DATA_DIR / "madrid_large.graphml"

print("Loading local Madrid road data...")

G = ox.graph_from_xml(
    OSM_XML,
    bidirectional=False,
    simplify=True,
    retain_all=False
)

print("Calculating edge speeds...")
G = ox.routing.add_edge_speeds(G)

print("Calculating travel times...")
G = ox.routing.add_edge_travel_times(G)

# Ensure all travel times are numeric
for u, v, key, data in G.edges(keys=True, data=True):
    data["travel_time"] = float(data["travel_time"])

ox.save_graphml(G, OUTPUT)

print("\nGraph created successfully!")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Output:", OUTPUT)
