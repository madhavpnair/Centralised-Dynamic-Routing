"""Select a compact group of sensor roads connected by real OSM street segments."""
import itertools
import json
from pathlib import Path

import networkx as nx
import numpy as np
from shapely import wkt


def edge_coordinates(graph, u, v, key):
    data = graph[u][v][key]
    geometry = data.get("geometry")
    if isinstance(geometry, str):
        geometry = wkt.loads(geometry)
    endpoints = [(float(graph.nodes[n]["x"]), float(graph.nodes[n]["y"])) for n in (u,v)]
    if geometry is not None and hasattr(geometry, "coords"):
        coords = list(geometry.coords)
        squared = lambda a,b: (a[0]-b[0])**2+(a[1]-b[1])**2
        if squared(coords[0],endpoints[0])+squared(coords[-1],endpoints[1]) > squared(coords[-1],endpoints[0])+squared(coords[0],endpoints[1]):
            coords.reverse()
        return coords
    return endpoints


def select_neighborhood(graph, mapping, count=15):
    """Return count exact sensor matches plus actual streets connecting them."""
    profile = Path(__file__).resolve().parents[1] / "configs" / f"road_neighborhood_{count}.json"
    if profile.exists():
        return _load_selected_neighborhood(graph, mapping, profile, count)
    if len(mapping) < count:
        raise ValueError(f"Need {count} mapped roads, found {len(mapping)}.")
    physical = nx.Graph()
    for u, v, key, data in graph.edges(keys=True, data=True):
        length = float(data.get("length", 1))
        if not physical.has_edge(u, v) or length < physical[u][v]["length"]:
            physical.add_edge(u, v, length=length, original=(u, v, key))
    largest = max(nx.connected_components(physical), key=len)
    candidates = mapping[
        mapping["u"].isin(largest) & mapping["v"].isin(largest)
    ].reset_index(drop=True)
    if len(candidates) < count:
        raise ValueError("Too few sensor roads in the main physical component.")
    centers = np.array([
        [(float(graph.nodes[r.u][a]) + float(graph.nodes[r.v][a])) / 2 for a in ("x", "y")]
        for r in candidates.itertuples()
    ])
    distances = ((centers[:, None] - centers[None, :]) ** 2).sum(axis=2)
    seed = int(np.argmin(np.partition(distances, count-1, axis=1)[:, count-1]))
    selected = [seed]
    row = candidates.iloc[seed]
    selected_nodes = {row.u, row.v}
    streets = set()

    def original_key(row):
        return next(k for k in graph[row.u][row.v] if str(k) == str(row.key))

    streets.add((row.u, row.v, original_key(row)))
    while len(selected) < count:
        costs, paths = nx.multi_source_dijkstra(physical, selected_nodes, weight="length")
        options = []
        for i, road in candidates.iterrows():
            if i in selected:
                continue
            end = min((road.u, road.v), key=lambda n: costs.get(n, float("inf")))
            options.append((costs.get(end, float("inf")), i, end))
        _, index, endpoint = min(options)
        if endpoint not in paths:
            raise ValueError("Could not connect the selected roads.")
        path = paths[endpoint]
        for a, b in zip(path, path[1:]):
            streets.add(physical[a][b]["original"])
        road = candidates.iloc[index]
        streets.add((road.u, road.v, original_key(road)))
        selected_nodes.update(path)
        selected_nodes.update((road.u, road.v))
        selected.append(index)
    view = nx.MultiDiGraph()
    view.graph.update(graph.graph)
    for u, v, key in streets:
        view.add_node(u, **graph.nodes[u])
        view.add_node(v, **graph.nodes[v])
        view.add_edge(u, v, key=key, **graph[u][v][key])
    if not nx.is_weakly_connected(view):
        raise ValueError("The selected street neighborhood is disconnected.")
    return candidates.iloc[selected].reset_index(drop=True), view



def _load_selected_neighborhood(graph, mapping, profile, count):
    """Load the measured selection; validate each sensor and physical OSM edge."""
    selection = json.loads(profile.read_text(encoding="utf-8-sig"))
    ids = [str(value) for value in selection["sensor_ids"]]
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"The road profile must identify {count} distinct sensor roads.")
    by_sensor = mapping.assign(sensor_id=mapping["sensor_id"].astype(str)).set_index("sensor_id",drop=False)
    missing = set(ids)-set(by_sensor.index)
    if missing:
        raise ValueError(f"Selected MMTD sensor roads are missing: {sorted(missing)}")
    chosen = by_sensor.loc[ids].reset_index(drop=True)
    view = nx.MultiDiGraph()
    view.graph.update(graph.graph)
    for u,v,key_text in selection["edges"]:
        if not graph.has_edge(u,v):
            raise ValueError(f"Selected OSM connection {u} → {v} is missing.")
        key = next((k for k in graph[u][v] if str(k)==str(key_text)),None)
        if key is None:
            raise ValueError(f"Selected OSM edge key {u}, {v}, {key_text} is missing.")
        view.add_node(u,**graph.nodes[u])
        view.add_node(v,**graph.nodes[v])
        view.add_edge(u,v,key=key,**graph[u][v][key])
    for row in chosen.itertuples(index=False):
        if not view.has_edge(row.u,row.v) or not any(str(k)==str(row.key) for k in view[row.u][row.v]):
            raise ValueError(f"Selected sensor {row.sensor_id} has no matching displayed road.")
    if not nx.is_weakly_connected(view):
        raise ValueError("The selected roads are disconnected in the saved OSM graph.")
    if selection.get("restrict_routing_to_profile"):
        sink = str(selection["sink_node"])
        simple = nx.DiGraph(view)
        counts = {}
        for row in chosen.itertuples(index=False):
            try:
                counts[str(row.sensor_id)] = sum(1 for _ in itertools.islice(
                    nx.shortest_simple_paths(simple,row.v,sink),3))
            except (nx.NetworkXNoPath,nx.NodeNotFound):
                counts[str(row.sensor_id)] = 0
        if any(value < 1 for value in counts.values()):
            raise ValueError("Every selected road must reach the destination from its downstream end.")
        view.graph["routing_scope"] = "displayed"
        view.graph["shared_sink_node"] = sink
        view.graph["shared_destination"] = selection.get("destination")
        view.graph["route_option_counts"] = counts
        view.graph["selection_metrics"] = selection["metrics"]
    return chosen, view
