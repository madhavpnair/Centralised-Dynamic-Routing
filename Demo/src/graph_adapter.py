
import networkx as nx


def load_routing_graph(graph_path, sink_osm_id):
    G = nx.read_graphml(graph_path)

    if not G.is_directed():
        raise ValueError("Expected a directed OSM graph.")

    nodes = list(G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}

    if str(sink_osm_id) not in node_to_idx:
        raise ValueError(f"Sink {sink_osm_id} not found in graph.")

    N = list(range(len(nodes)))
    sink = node_to_idx[str(sink_osm_id)]

    # Collapse parallel edges, retaining minimum travel time.
    edge_weights = {}

    for u, v, key, data in G.edges(keys=True, data=True):
        weight = data.get("travel_time")

        if weight is None:
            weight = data.get("weight")

        if weight is None:
            raise ValueError(
                f"Missing travel_time/weight for edge {u} -> {v}"
            )

        u_idx = node_to_idx[u]
        v_idx = node_to_idx[v]

        pair = (u_idx, v_idx)
        weight = float(weight)

        if pair not in edge_weights or weight < edge_weights[pair]:
            edge_weights[pair] = weight

    E = {u: [] for u in N}
    Pred = {u: [] for u in N}

    for (u, v), weight in edge_weights.items():
        E[u].append((v, weight))
        Pred[v].append((u, weight))

    return G, nodes, node_to_idx, N, E, Pred, sink
