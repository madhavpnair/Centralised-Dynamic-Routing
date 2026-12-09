"""Configure the shared destination from the validated physical road profile."""
import networkx as nx


def configure_shared_sink(graph, mapping, display_graph):
    configured = display_graph.graph.get("shared_destination")
    if configured is None:
        raise ValueError("The selected road profile must specify its shared destination. Reload the demo to refresh the network profile.")
    sink = dict(configured)
    node = str(sink["node"])
    if node not in display_graph or node != display_graph.graph["shared_sink_node"]:
        raise ValueError("The shared destination is absent from the validated network.")
    if any(not nx.has_path(display_graph,row.u,node) for row in mapping.itertuples(index=False)):
        raise ValueError("Every selected source must reach the shared destination.")
    # Display the exact saved road-junction coordinates, not a synthetic POI.
    sink["x"] = float(graph.nodes[node]["x"])
    sink["y"] = float(graph.nodes[node]["y"])
    return sink, display_graph

