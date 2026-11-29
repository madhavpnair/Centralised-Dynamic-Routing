# Match MMTD sensors to OSM road edges, and map sensors to Graph WaveNet node indices.
import h5py
import numpy as np
import pandas as pd
import osmnx as ox

from shapely.geometry import Point

from .paths import (
    ROAD_PATH, SENSOR_PATH, GRAPH_PATH, REGION_PATH, MATCH_PATH, MAPPING_PATH,
    MATCH_RADIUS, HEADING_THRESHOLD,
)


def get_bearing(line):
    coords = list(line.coords)

    dx = coords[-1][0] - coords[0][0]
    dy = coords[-1][1] - coords[0][1]

    return np.degrees(np.arctan2(dx, dy)) % 360


def angular_difference(a, b):
    return abs((a - b + 180) % 360 - 180)


def match_sensors_to_osm(Gp=None):
    if Gp is None:
        Gp = ox.io.load_graphml(str(GRAPH_PATH))

        print("Graph loaded")
        print("Nodes:", Gp.number_of_nodes())
        print("Edges:", Gp.number_of_edges())

    with h5py.File(ROAD_PATH, "r") as f:
        road_ids = f["metadata/nodes"][:]
        features = [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in f["metadata/features"][:]
        ]
        road_values = f["data/values"][:]

    with h5py.File(SENSOR_PATH, "r") as f:
        sensor_ids = f["metadata/nodes"][:]

    road_pos = {
        int(node): i
        for i, node in enumerate(road_ids)
    }

    sensor_indices = np.array([
        road_pos[int(node)] for node in sensor_ids
    ])

    sensor_data = road_values[sensor_indices]

    sensor_df = pd.DataFrame(
        sensor_data,
        columns=features,
        index=sensor_ids
    )

    region = np.load(REGION_PATH)

    selected_ids = region["sensor_ids"]

    selected_df = sensor_df.loc[selected_ids].copy()

    print("Selected sensors:", len(selected_df))
    print(selected_df[
        ["x", "y", "Length", "RoadType", "Oneway", "Heading"]
    ].head())

    nodes_gdf, edges_gdf = ox.convert.graph_to_gdfs(
        Gp,
        nodes=True,
        edges=True
    )

    edges_gdf = edges_gdf.reset_index()

    if "geometry" not in edges_gdf.columns:
        raise ValueError("OSM edge geometries are missing.")

    print("OSM edges:", len(edges_gdf))
    print("Spatial index available:", edges_gdf.sindex is not None)

    edges_gdf["bearing"] = edges_gdf["geometry"].apply(get_bearing)

    print("Edge headings calculated")
    print(edges_gdf[["u", "v", "key", "bearing"]].head())

    spatial_index = edges_gdf.sindex

    candidates = []

    for sensor_id, row in selected_df.iterrows():

        point = Point(row["x"], row["y"])

        nearby_indices = spatial_index.query(
            point.buffer(MATCH_RADIUS)
        )

        sensor_candidates = []

        for idx in nearby_indices:

            edge = edges_gdf.iloc[idx]
            distance = edge.geometry.distance(point)

            if distance <= MATCH_RADIUS:

                sensor_candidates.append({
                    "sensor_id": int(sensor_id),
                    "edge_index": int(idx),
                    "distance": float(distance),
                    "bearing": float(edge["bearing"]),
                    "u": edge["u"],
                    "v": edge["v"],
                    "key": edge["key"]
                })

        candidates.append(sensor_candidates)

    print("Sensors examined:", len(candidates))
    print("Sensors with nearby edges:",
          sum(len(c) > 0 for c in candidates))

    print("Total candidate matches:",
          sum(len(c) for c in candidates))

    nearest_candidates = []

    for i, sensor_candidates in enumerate(candidates):

        if not sensor_candidates:
            continue

        nearest = min(
            sensor_candidates,
            key=lambda x: x["distance"]
        )

        heading = float(selected_df.iloc[i]["Heading"])

        nearest_candidates.append((heading, nearest["bearing"]))

    if not nearest_candidates:
        raise ValueError("No nearby OSM edges found.")

    heading_values = np.array([x[0] for x in nearest_candidates])
    bearing_values = np.array([x[1] for x in nearest_candidates])

    errors_cw = np.array([
        angular_difference(h, b)
        for h, b in zip(heading_values, bearing_values)
    ])

    errors_ccw = np.array([
        angular_difference(h, (90 - b) % 360)
        for h, b in zip(heading_values, bearing_values)
    ])

    median_cw = np.median(errors_cw)
    median_ccw = np.median(errors_ccw)

    heading_convention = (
        "cw_from_north"
        if median_cw <= median_ccw
        else "ccw_from_east"
    )

    print("Median heading error, clockwise from north:",
          round(median_cw, 2))

    print("Median heading error, counterclockwise from east:",
          round(median_ccw, 2))

    print("Selected convention:", heading_convention)

    matches = []

    for sensor_id, row in selected_df.iterrows():

        point_heading = float(row["Heading"])

        valid = []

        for candidate in candidates[len(matches)]:

            osm_bearing = candidate["bearing"]

            if heading_convention == "cw_from_north":
                expected_bearing = osm_bearing
            else:
                expected_bearing = (90 - osm_bearing) % 360

            heading_error = angular_difference(
                point_heading,
                expected_bearing
            )

            if heading_error <= HEADING_THRESHOLD:

                valid.append((
                    candidate["distance"],
                    heading_error,
                    candidate
                ))

        if valid:

            distance, heading_error, best = min(
                valid,
                key=lambda x: x[0]
            )

            matches.append({
                "sensor_id": int(sensor_id),
                "u": best["u"],
                "v": best["v"],
                "key": best["key"],
                "distance_m": distance,
                "heading_error": heading_error,
                "mmtd_length": float(row["Length"]),
                "mmtd_road_type": float(row["RoadType"]),
                "mmtd_oneway": float(row["Oneway"]),
                "mmtd_heading": point_heading
            })

        else:

            matches.append({
                "sensor_id": int(sensor_id),
                "u": None,
                "v": None,
                "key": None,
                "distance_m": np.nan,
                "heading_error": np.nan,
                "mmtd_length": float(row["Length"]),
                "mmtd_road_type": float(row["RoadType"]),
                "mmtd_oneway": float(row["Oneway"]),
                "mmtd_heading": point_heading
            })

    matches_df = pd.DataFrame(matches)

    matched = matches_df["u"].notna().sum()

    print("Total sensors:", len(matches_df))
    print("Successfully matched:", matched)
    print("Unmatched:", len(matches_df) - matched)
    print("Match percentage:", round(100 * matched / len(matches_df), 2))

    valid_matches = matches_df.dropna(subset=["distance_m"]).copy()

    print("Distance statistics (metres)")
    print(valid_matches["distance_m"].describe())

    print("\nHeading error statistics (degrees)")
    print(valid_matches["heading_error"].describe())

    print("\nFirst 20 matches")
    print(valid_matches.head(20).to_string(index=False))

    valid_matches["edge_id"] = list(zip(
        valid_matches["u"],
        valid_matches["v"],
        valid_matches["key"]
    ))

    edge_counts = valid_matches.groupby("edge_id")["sensor_id"].count()

    print("Unique matched OSM edges:", len(edge_counts))
    print("Matched sensors:", len(valid_matches))
    print("Edges with multiple sensors:", (edge_counts > 1).sum())

    print("\nMost frequently matched edges")
    print(edge_counts.sort_values(ascending=False).head(10))

    matches_df.to_csv(MATCH_PATH, index=False)

    print("Mapping saved:", MATCH_PATH)
    return matches_df


def map_to_gwn_index():
    matches = pd.read_csv(MATCH_PATH)

    print("Matched sensors:", len(matches))
    print(matches.head())

    with h5py.File(SENSOR_PATH, "r") as f:
        gwn_sensor_nodes = f["metadata/nodes"][:]

    gwn_sensor_nodes = np.array([
        x.decode("utf-8") if isinstance(x, bytes) else str(x)
        for x in gwn_sensor_nodes
    ])

    print("GWN nodes:", len(gwn_sensor_nodes))
    print("Unique GWN nodes:", len(np.unique(gwn_sensor_nodes)))

    matches["sensor_id"] = matches["sensor_id"].astype(str)

    sensor_to_index = {
        sensor_id: i
        for i, sensor_id in enumerate(gwn_sensor_nodes)
    }

    matches["gwn_index"] = matches["sensor_id"].map(sensor_to_index)

    print("Successfully mapped:", matches["gwn_index"].notna().sum())
    print("Missing:", matches["gwn_index"].isna().sum())

    assert matches["gwn_index"].notna().all()
    assert len(matches) == 178

    matches["gwn_index"] = matches["gwn_index"].astype(int)

    matches = matches.sort_values("gwn_index").reset_index(drop=True)

    print(matches[["sensor_id", "gwn_index", "u", "v", "key"]].head(10))

    matches.to_csv(MAPPING_PATH, index=False)

    print("Saved:", MAPPING_PATH)
    return matches
