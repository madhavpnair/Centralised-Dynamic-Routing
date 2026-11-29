# Routing network: select the demo region, download the OSM road graph, add speeds and
# free-flow travel times, save/load the graph.
import h5py
import numpy as np
import osmnx as ox

from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform

from .paths import (
    DATA_DIR, ROAD_PATH, FINAL_PATH, OUTPUT_DIR, GRAPH_PATH, REGION_PATH,
    WINDOW_M, BUFFER_M, CRS,
)


def select_region():
    print("Road data:", ROAD_PATH)
    print("Output directory:", OUTPUT_DIR)

    with h5py.File(ROAD_PATH, "r") as f:
        road_values = f["data/values"][:].astype(np.float32)

        road_nodes = f["metadata/nodes"][:]

        road_features = [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in f["metadata/features"][:]
        ]

    sensor_path = DATA_DIR / "fixed_sensor_weather_road.h5"

    if not sensor_path.exists():
        sensor_path = FINAL_PATH

    with h5py.File(sensor_path, "r") as f:
        sensor_nodes = f["metadata/nodes"][:]

    road_row_by_id = {
        str(int(node)): i
        for i, node in enumerate(road_nodes)
    }

    row_indices = [
        road_row_by_id[str(int(node))]
        for node in sensor_nodes
    ]

    sensor_road_values = road_values[row_indices]

    x = sensor_road_values[:, road_features.index("x")]
    y = sensor_road_values[:, road_features.index("y")]

    print("Sensor nodes:", len(sensor_nodes))
    print("Road feature shape:", sensor_road_values.shape)
    print("Coordinate shape:", x.shape)

    tree = cKDTree(np.column_stack([x, y]))

    counts = np.array([
        len(tree.query_ball_point(
            [xi, yi],
            WINDOW_M / 2,
            p=np.inf
        ))
        for xi, yi in zip(x, y)
    ])

    best = int(np.argmax(counts))

    cx, cy = x[best], y[best]

    half = WINDOW_M / 2

    x0 = cx - half
    x1 = cx + half
    y0 = cy - half
    y1 = cy + half

    in_window = (
        (x >= x0) & (x <= x1) &
        (y >= y0) & (y <= y1)
    )

    print("Selected region centre:", cx, cy)
    print("Sensors in region:", in_window.sum())
    print("Total sensors:", len(sensor_nodes))

    return dict(x=x, y=y, sensor_nodes=sensor_nodes, in_window=in_window,
                cx=cx, cy=cy, x0=x0, x1=x1, y0=y0, y1=y1)


def download_graph(region):
    cx, cy = region["cx"], region["cy"]
    x0, x1, y0, y1 = region["x0"], region["x1"], region["y0"], region["y1"]

    to_latlon = Transformer.from_crs(
        CRS,
        "EPSG:4326",
        always_xy=True
    )

    cx_lon, cx_lat = to_latlon.transform(cx, cy)

    window = box(x0, y0, x1, y1)
    download_area = window.buffer(BUFFER_M)

    polygon_latlon = transform(
        to_latlon.transform,
        download_area
    )

    print("Centre latitude:", cx_lat)
    print("Centre longitude:", cx_lon)

    if not (
        40.0 <= cx_lat <= 41.0 and
        -4.5 <= cx_lon <= -3.0
    ):
        raise ValueError("Transformed coordinates are not in the expected Madrid region.")

    G = ox.graph.graph_from_polygon(
        polygon_latlon,
        network_type="drive",
        simplify=True,
        retain_all=True,
        truncate_by_edge=True
    )

    print("OSM graph downloaded")
    print("Nodes:", G.number_of_nodes())
    print("Directed edges:", G.number_of_edges())

    Gp = ox.projection.project_graph(
        G,
        to_crs=CRS
    )

    print("Projected CRS:", Gp.graph["crs"])
    print("Nodes:", Gp.number_of_nodes())
    print("Directed edges:", Gp.number_of_edges())

    Gp = ox.routing.add_edge_speeds(Gp)

    Gp = ox.routing.add_edge_travel_times(Gp)

    edges = ox.convert.graph_to_gdfs(
        Gp,
        nodes=False
    )

    print("Edge statistics")
    print("Total edges:", len(edges))
    print("Total road length:", edges["length"].sum() / 1000, "km")
    print("Median edge length:", edges["length"].median(), "m")
    print("Median speed:", edges["speed_kph"].median(), "km/h")
    print("Median travel time:", edges["travel_time"].median(), "seconds")

    return G, Gp


def save_region(Gp, region):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ox.io.save_graphml(Gp, GRAPH_PATH)

    np.savez(
        REGION_PATH,
        sensor_ids=region["sensor_nodes"][region["in_window"]],
        sensor_x=region["x"][region["in_window"]],
        sensor_y=region["y"][region["in_window"]],
        centre_x=region["cx"],
        centre_y=region["cy"],
        window_bounds=np.array([region["x0"], region["y0"], region["x1"], region["y1"]])
    )

    print("Graph saved:", GRAPH_PATH)
    print("Region saved:", REGION_PATH)


def build_routing_graph():
    """Cells 57-64 end to end. Returns the projected graph with speeds and travel times."""
    region = select_region()
    G, Gp = download_graph(region)
    save_region(Gp, region)
    return Gp


def load_graph(path=GRAPH_PATH):
    Gp = ox.io.load_graphml(path)

    print("Graph loaded")
    print("Nodes:", Gp.number_of_nodes())
    print("Edges:", Gp.number_of_edges())
    return Gp
