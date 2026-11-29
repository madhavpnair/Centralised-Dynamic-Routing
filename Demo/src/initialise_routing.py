
import networkx as nx


def initialise_distances(G, nodes, node_to_idx, sink_idx):
    sink_osm = nodes[sink_idx]

    reverse_graph = G.reverse(copy=False)

    distances = nx.single_source_dijkstra_path_length(
        reverse_graph,
        sink_osm,
        weight="travel_time"
    )

    d = [float("inf")] * len(nodes)

    for osm_node, distance in distances.items():
        d[node_to_idx[osm_node]] = distance

    return d
