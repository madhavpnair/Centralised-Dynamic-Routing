"""In-memory 15-road traffic scenario backed by trained Graph WaveNet."""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import h5py
import networkx as nx
import numpy as np
import pandas as pd
import torch

DEMO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DEMO_ROOT.parent
for path in (DEMO_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src import traffic_forecaster as tf
from src.paths import BETA, CHECKPOINT_PATH, FINAL_PATH, GRAPH_PATH, MAPPING_PATH, MAX_NODES, SCALER_PATH, SEQ_LEN, TARGET_FEATURE

ROAD_COUNT = 15
VOLUME_FEATURE, OCCUPANCY_FEATURE = 0, 1
WEATHER_FEATURES = (3, 4, 5)
VEHICLE_VOLUME_DELTA = 5.0
VEHICLE_OCCUPANCY_DELTA = 2.0
VEHICLE_CONGESTION_DELTA = 3.2
TRAFFIC_STATE_VERSION = 4
DEMO_TIMEZONE = ZoneInfo("Asia/Kolkata")


def load_demo_bundle():
    """Load the model and a connected neighborhood of 15 MMTD-matched roads."""
    for path in (FINAL_PATH, SCALER_PATH, CHECKPOINT_PATH, GRAPH_PATH, MAPPING_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required artifact is missing: {path}")
    with h5py.File(FINAL_PATH, "r") as file:
        values = file["data/values"]
        if values.shape[1:] != (MAX_NODES, 49):
            raise ValueError(f"Expected MMTD tensor (*, {MAX_NODES}, 49), found {values.shape}")
        history = values[-SEQ_LEN:].astype(np.float32)
        nodes = file["metadata/nodes"][:]
        times = pd.to_datetime([x.decode() if isinstance(x, bytes) else str(x) for x in file["metadata/times"][:]])
        features = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in file["metadata/features"][:]]
    if len(features) != 49 or features[TARGET_FEATURE] != "conges_levl":
        raise ValueError("Feature order does not match the trained GWN v4 model.")
    scaler = np.load(SCALER_PATH)
    mean, std = scaler["mean"].astype(np.float32), scaler["std"].astype(np.float32)
    if mean.shape != (MAX_NODES, 49) or std.shape != mean.shape:
        raise ValueError(f"Scaler shape mismatch: mean {mean.shape}, std {std.shape}")
    std[std < 1e-6] = 1.0
    # Match training preprocessing: impute missing sensor values with the fitted mean.
    history = np.where(np.isfinite(history), history, mean[None, :, :]).astype(np.float32)

    mapping = pd.read_csv(MAPPING_PATH)
    graph = nx.MultiDiGraph(nx.read_graphml(GRAPH_PATH))
    graph_nodes = set(graph.nodes)
    for col in ("sensor_id", "u", "v", "key"):
        mapping[col] = mapping[col].astype(str)
    mapping["gwn_index"] = pd.to_numeric(mapping["gwn_index"], errors="coerce")
    mapping = mapping.dropna(subset=["gwn_index", "u", "v"]).copy()
    mapping["gwn_index"] = mapping["gwn_index"].astype(int)
    rows = []
    for _, row in mapping.iterrows():
        if row["u"] in graph_nodes and row["v"] in graph_nodes and graph.has_edge(row["u"], row["v"]) and any(str(k) == row["key"] for k in graph[row["u"]][row["v"]]):
            rows.append(row)
    mapping = pd.DataFrame(rows).sort_values("gwn_index").drop_duplicates(
        subset=["u", "v", "key"], keep="first"
    ).reset_index(drop=True)
    from road_neighborhood import select_neighborhood
    mapping, display_graph = select_neighborhood(graph, mapping, ROAD_COUNT)
    if len(mapping) != ROAD_COUNT:
        raise ValueError(f"Expected {ROAD_COUNT} distinct matched roads; found {len(mapping)}.")
    mapping.insert(0, "road_id", [str(i + 1) for i in range(ROAD_COUNT)])
    mapping["label"] = mapping.apply(lambda row: _road_label(graph, row), axis=1)

    from shared_destination import configure_shared_sink
    sink, display_graph = configure_shared_sink(graph, mapping, display_graph)
    if display_graph.graph.get("routing_scope") == "displayed":
        if sink["node"] != display_graph.graph["shared_sink_node"]:
            raise ValueError("The shared destination does not match the validated route network.")
        # Route on exactly the real streets drawn on the map, including alternative corridors.
        graph = display_graph.copy()

    device = tf.get_device()
    supports = tf.build_supports(tf.load_distance_matrix(nodes), device)
    model = tf.build_model(supports, features, device)
    model, checkpoint, _, _ = tf.load_trained_model(model, device)
    return {
        "history": history, "mean": mean, "std": std, "features": features,
        "mapping": mapping, "graph": graph, "display_graph": display_graph, "model": model, "device": device,
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)), "times": times, "sink": sink,
        "route_option_counts": {
            str(row.road_id): display_graph.graph.get("route_option_counts", {}).get(str(row.sensor_id),0)
            for row in mapping.itertuples(index=False)
        },
        "network_metrics": display_graph.graph.get("selection_metrics",{}),
    }


def _road_label(graph, row):
    return f"Road {row['road_id']}"


def new_scenario(bundle):
    # Retain required road/weather features, but start every trained sensor with zero traffic.
    history = bundle["history"].copy()
    history[:, :, :3] = 0.0
    now = datetime.now(DEMO_TIMEZONE).replace(second=0,microsecond=0)
    return {
        "history": history, "vehicles": {}, "weather": {}, "sink": dict(bundle["sink"]),
        "traffic_state_version": TRAFFIC_STATE_VERSION,
        "traffic_base": np.zeros((history.shape[1],3),dtype=np.float32),
        "raw_gnn_prediction": None, "current_congestion_rule": "prediction_plus_active_vehicles",
        "simulation_time": now, "next_vehicle_id": 1,
        "road_sensor_ids": tuple(bundle["mapping"]["sensor_id"].astype(str)),
        "last_prediction": None, "observed_congestion": None, "prediction_time": None, "cycle": 0,
        "last_gnn_input": None, "last_gnn_input_end": None,
        "next_due": datetime.now().astimezone()+timedelta(minutes=15),
        "routes": {}, "routes_pending": True, "route_policy": "gnn_first",
        "route_generation": 0, "inference_seconds": None,
        "last_prediction_changes": {}, "_applied_counts": {},
        "edits_since_forecast": {}, "last_forecast_run": None,
        "vehicle_journeys": {}, "last_forecast_arrivals": [],
        "journey_clock_offset": 0.0, "last_forecast_journey_clock": None,
    }


def _record_vehicle_edit(scenario, road_id, action, count):
    if count:
        roads = scenario.setdefault("edits_since_forecast", {}).setdefault("roads", {})
        road = roads.setdefault(str(road_id), {"added": 0, "removed": 0})
        road[action] = road.get(action,0) + count


def add_vehicles(scenario, source_row, count):
    source = source_row.iloc[0]
    added_at = scenario["simulation_time"]
    added_clock = _journey_clock(scenario)
    ids = []
    for _ in range(count):
        vehicle_id = str(scenario["next_vehicle_id"])
        scenario["next_vehicle_id"] += 1
        scenario["vehicles"][vehicle_id] = {
            "road_id": source["road_id"], "sensor_id": str(source["sensor_id"]),
            "sensor_index": int(source["gwn_index"]), "origin": str(source["v"]),
            "current_edge": (str(source["u"]),str(source["v"]),str(source["key"])),
            "destination_road": scenario["sink"]["name"], "destination": scenario["sink"]["node"],
            "route": [], "travel_seconds": None,
            "journey_started_at": added_at,
            "journey_started_monotonic": added_clock,
            "journey_timestamp_basis": "simulation",
        }
        ids.append(vehicle_id)
    _sync_live_traffic(scenario)
    invalidate_routes(scenario)
    _record_vehicle_edit(scenario,source["road_id"],"added",len(ids))
    return ids


def remove_vehicle(scenario, vehicle_id):
    removed = scenario["vehicles"].pop(vehicle_id, None)
    if removed:
        _archive_vehicle_journey(scenario,vehicle_id,removed,"Removed")
        _record_vehicle_edit(scenario,removed["road_id"],"removed",1)
    scenario["routes"].pop(vehicle_id, None)
    _sync_live_traffic(scenario)
    invalidate_routes(scenario)


def remove_vehicles_from_road(scenario, road_id, count=None):
    """Remove the most recently added vehicles on a road, or all when count is None."""
    matching = [vid for vid,vehicle in scenario["vehicles"].items()
                if str(vehicle["road_id"]) == str(road_id)]
    if count is not None:
        if isinstance(count,bool) or int(count) != count or count < 1:
            raise ValueError("Choose a positive whole number of vehicles to remove.")
        if count > len(matching):
            raise ValueError(f"Road {road_id} has only {len(matching)} vehicle(s).")
    removed = matching if count is None else matching[-int(count):]
    for vid in removed:
        vehicle = scenario["vehicles"].pop(vid)
        _archive_vehicle_journey(scenario,vid,vehicle,"Removed")
        scenario["routes"].pop(vid,None)
    _sync_live_traffic(scenario)
    invalidate_routes(scenario)
    _record_vehicle_edit(scenario,road_id,"removed",len(removed))
    return removed



def _journey_clock(scenario, now=None):
    now = time.monotonic() if now is None else now
    return now + scenario.get("journey_clock_offset",0.0)


def _advance_journey_clock(scenario, now=None):
    """A forecast advances at least 15 minutes, without recounting elapsed real time."""
    now = time.monotonic() if now is None else now
    current = _journey_clock(scenario,now)
    previous = scenario.get("last_forecast_journey_clock")
    target = max(current,previous+15*60) if previous is not None else current
    scenario["journey_clock_offset"] = target-now
    scenario["last_forecast_journey_clock"] = target
    return target


def schedule_vehicle_arrival(vehicle, travel_seconds, now=None, wall_time=None):
    """Use each raw solver-time number as demo minutes (14.35 becomes 14.35 min)."""
    if travel_seconds is None or not np.isfinite(travel_seconds) or travel_seconds < 0:
        return
    now = time.monotonic() if now is None else now
    if vehicle.get("journey_started_monotonic") is None:
        vehicle["journey_started_monotonic"] = now
    if vehicle.get("journey_started_at") is None:
        supplied_clock = wall_time is not None
        wall_time = datetime.now(DEMO_TIMEZONE) if wall_time is None else wall_time
        vehicle["journey_started_at"] = wall_time - timedelta(seconds=max(0,now-vehicle["journey_started_monotonic"]))
        if supplied_clock:
            vehicle["journey_timestamp_basis"] = "simulation"
    vehicle["journey_time_unit"] = "minutes"
    vehicle["journey_travel_minutes"] = float(travel_seconds)
    vehicle["journey_travel_seconds"] = float(travel_seconds)*60
    vehicle["arrival_deadline_monotonic"] = vehicle["journey_started_monotonic"] + vehicle["journey_travel_seconds"]


def _ensure_journey_timing(vehicle, now=None, wall_time=None):
    """Upgrade existing active timers to minute-based durations exactly once."""
    start = vehicle.get("journey_started_monotonic")
    deadline = vehicle.get("arrival_deadline_monotonic")
    if start is None or deadline is None:
        return
    if vehicle.get("journey_time_unit") != "minutes":
        value = vehicle.get("journey_travel_seconds",deadline-start)
        if value is None:
            value = deadline-start
        schedule_vehicle_arrival(vehicle,value,now,wall_time)
    elif vehicle.get("journey_started_at") is None or vehicle.get("journey_travel_minutes") is None:
        schedule_vehicle_arrival(vehicle,(deadline-start)/60,now,wall_time)


def _sync_vehicle_demo_clock(scenario, vehicle, now=None):
    """Anchor active journeys to the displayed forecast clock, never local wall time."""
    start = vehicle.get("journey_started_monotonic")
    if start is None or vehicle.get("journey_timestamp_basis") == "simulation":
        return
    now = _journey_clock(scenario) if now is None else now
    anchor = scenario.get("last_forecast_journey_clock")
    anchor = now if anchor is None else anchor
    vehicle["journey_started_at"] = scenario["simulation_time"] + timedelta(seconds=start-anchor)
    vehicle["journey_timestamp_basis"] = "simulation"


def expire_arrived_vehicles(scenario, now=None, wall_time=None):
    """Remove arrivals reached by elapsed time or a forecast's journey-clock advance."""
    now = _journey_clock(scenario,now)
    # Establish a baseline for sessions that already forecast before this clock existed.
    if "last_forecast_journey_clock" not in scenario:
        scenario["last_forecast_journey_clock"] = now if scenario.get("cycle",0) else None
    arrived = []
    for vid, vehicle in scenario["vehicles"].items():
        if vehicle.get("arrival_deadline_monotonic") is None:
            schedule_vehicle_arrival(vehicle,vehicle.get("travel_seconds"),now,scenario["simulation_time"])
        _ensure_journey_timing(vehicle,now,wall_time)
        _sync_vehicle_demo_clock(scenario,vehicle,now)
        # A forecast advances the displayed clock even for vehicles awaiting their first route.
        start_time = vehicle.get("journey_started_at")
        start_clock = vehicle.get("journey_started_monotonic")
        if start_time is not None and start_clock is not None:
            demo_elapsed = max(0,(scenario["simulation_time"]-start_time).total_seconds())
            if now-start_clock < demo_elapsed:
                vehicle["journey_started_monotonic"] = now-demo_elapsed
                if vehicle.get("journey_travel_seconds") is not None:
                    vehicle["arrival_deadline_monotonic"] = now-demo_elapsed+vehicle["journey_travel_seconds"]
        deadline = vehicle.get("arrival_deadline_monotonic")
        if deadline is not None and now >= deadline:
            arrived.append(vid)
    if not arrived:
        return []
    detected_at = datetime.now(DEMO_TIMEZONE) if wall_time is None else wall_time
    for vid in arrived:
        vehicle = scenario["vehicles"].pop(vid)
        completed_at = vehicle["journey_started_at"] + timedelta(seconds=vehicle["journey_travel_seconds"])
        _archive_vehicle_journey(scenario,vid,vehicle,"Arrived",completed_at)
        scenario["vehicle_journeys"][str(vid)]["detected_at"] = detected_at
        scenario["routes"].pop(vid,None)
        _record_vehicle_edit(scenario,vehicle["road_id"],"arrived",1)
    _sync_live_traffic(scenario)
    invalidate_routes(scenario)
    return arrived


def _archive_vehicle_journey(scenario, vehicle_id, vehicle, status, arrived_at=None):
    """Keep departed vehicles in the session timing log after deleting map markers."""
    _ensure_journey_timing(vehicle,_journey_clock(scenario))
    _sync_vehicle_demo_clock(scenario,vehicle)
    scenario.setdefault("vehicle_journeys", {})[str(vehicle_id)] = {
        "vehicle_id": str(vehicle_id), "road_id": str(vehicle["road_id"]),
        "status": status, "started_at": vehicle.get("journey_started_at"),
        "travel_seconds": vehicle.get("journey_travel_seconds"),
        "travel_minutes": vehicle.get("journey_travel_minutes"),
        "timestamp_basis": "simulation",
        "arrived_at": arrived_at if status == "Arrived" else None,
    }


def vehicle_journey_table(scenario):
    records = dict(scenario.get("vehicle_journeys", {}))
    for vid, vehicle in scenario["vehicles"].items():
        _ensure_journey_timing(vehicle,_journey_clock(scenario))
        _sync_vehicle_demo_clock(scenario,vehicle)
        records[str(vid)] = {
            "vehicle_id": str(vid), "road_id": str(vehicle["road_id"]),
            "status": "Travelling" if vehicle.get("journey_travel_minutes") is not None else "Awaiting forecast / route",
            "started_at": vehicle.get("journey_started_at"),
            "travel_seconds": vehicle.get("journey_travel_seconds"),
            "travel_minutes": vehicle.get("journey_travel_minutes"), "arrived_at": None,
        }
    def timestamp(value):
        return value.astimezone(DEMO_TIMEZONE).strftime("%Y-%m-%d %H:%M:%S") if value is not None else None
    rows = [{
        "Vehicle": row["vehicle_id"], "Road": row["road_id"], "Status": "Removed" if row["status"] == "Manually removed" else row["status"],
        "Start time (IST)": timestamp(row["started_at"]),
        "Travel time (min)": row.get("travel_minutes",row["travel_seconds"]/60 if row["travel_seconds"] is not None else None),
        "Arrival time (IST)": timestamp(row["arrived_at"]),
    } for _,row in sorted(records.items(),key=lambda item:int(item[0]))]
    return pd.DataFrame(rows, columns=["Vehicle","Road","Status","Start time (IST)","Travel time (min)","Arrival time (IST)"])


def _sync_live_traffic(scenario):
    """Rebuild current traffic from the latest prediction plus active vehicle load."""
    latest = scenario["history"][-1]
    base = scenario["traffic_base"]
    counts = defaultdict(int)
    for vehicle in scenario["vehicles"].values():
        counts[int(vehicle["sensor_index"])] += 1
    prediction = scenario["last_prediction"]
    predicted = np.zeros(latest.shape[0],dtype=np.float32) if prediction is None else prediction
    latest[:,TARGET_FEATURE] = np.clip(predicted,0,100)
    affected = set(scenario.get("_applied_counts",{})) | set(counts)
    for index in affected:
        count = counts.get(index,0)
        latest[index,VOLUME_FEATURE] = max(0.0,float(base[index,VOLUME_FEATURE])+VEHICLE_VOLUME_DELTA*count)
        latest[index,OCCUPANCY_FEATURE] = np.clip(float(base[index,OCCUPANCY_FEATURE])+VEHICLE_OCCUPANCY_DELTA*count,0,100)
        latest[index,TARGET_FEATURE] = np.clip(float(predicted[index])+VEHICLE_CONGESTION_DELTA*count,0,100)
    scenario["_applied_counts"] = dict(counts)
    scenario["current_congestion_rule"] = "prediction_plus_active_vehicles"


def ensure_current_congestion_rule(bundle,scenario):
    """Upgrade current state without clearing vehicles or rewriting older records."""
    if scenario.get("current_congestion_rule") == "prediction_plus_active_vehicles":
        return
    _sync_live_traffic(scenario)
    invalidate_routes(scenario)


def invalidate_routes(scenario):
    """Input edits invalidate every route because they can affect every vehicle."""
    scenario["routes_pending"] = True
    scenario["routes"] = {}
    for vehicle in scenario["vehicles"].values():
        vehicle.update(route=[],travel_seconds=None,route_generation=None)


def ensure_gnn_first_routes(scenario):
    """Upgrade a running session without discarding its vehicles or history."""
    if scenario.get("route_policy") != "gnn_first":
        invalidate_routes(scenario)
        scenario["route_policy"] = "gnn_first"


def update_weather(scenario, road_row, temperature, humidity, precipitation):
    index = int(road_row["gwn_index"])
    values = (float(temperature), float(humidity), float(precipitation))
    scenario["weather"][index] = values
    scenario["history"][-1, index, list(WEATHER_FEATURES)] = values
    invalidate_routes(scenario)


def update_global_weather(scenario, temperature, humidity, precipitation):
    values = np.asarray([temperature,humidity,precipitation],dtype=np.float32)
    if not np.isfinite(values).all() or not 0<=humidity<=100 or precipitation<0:
        raise ValueError("Weather values must be finite; humidity must be 0–100 and precipitation nonnegative.")
    previous = scenario.get("global_weather")
    if previous is not None and not np.array_equal(np.asarray(previous,dtype=np.float32),values):
        scenario.setdefault("edits_since_forecast", {})["weather"] = tuple(map(float,values))
    scenario["global_weather"] = tuple(map(float,values))
    scenario["weather"] = {}
    scenario["history"][-1,:,3:6] = values[None,:]
    invalidate_routes(scenario)


def predict_and_advance(bundle, scenario):
    """Infer the next 15-minute congestion values and update the in-memory state."""
    arrivals_before = {vid for vid,row in scenario.get("vehicle_journeys",{}).items() if row["status"]=="Arrived"}
    forecast_clock_time = scenario["simulation_time"]
    started = time.perf_counter()
    expire_arrived_vehicles(scenario)
    invalidate_routes(scenario)
    # Use the stored latest record and previous 11 records exactly as they are.
    hist = scenario["history"]
    if hist.shape != (SEQ_LEN,MAX_NODES,len(bundle["features"])):
        raise ValueError("Expected exactly 12 stored records for every trained sensor node.")
    if not np.isfinite(hist).all():
        raise ValueError("The stored history contains non-finite input values.")
    x = (hist - bundle["mean"][None, :, :]) / bundle["std"][None, :, :]
    x = torch.from_numpy(x).to(bundle["device"]).permute(2, 1, 0).unsqueeze(0).contiguous()
    bundle["model"].eval()
    with torch.no_grad():
        output = bundle["model"](x)
        predicted_norm = output[:, :, :, -1].squeeze(0).squeeze(0).cpu().numpy()
    prediction = predicted_norm * bundle["std"][:, TARGET_FEATURE] + bundle["mean"][:, TARGET_FEATURE]
    if not np.isfinite(prediction).all():
        raise ValueError("The GNN produced non-finite congestion values.")
    # Preserve the actual denormalized output: no vehicle floor or clipping.
    prediction = prediction.astype(np.float32)
    scenario["last_gnn_input"] = hist.copy()
    scenario["last_gnn_input_end"] = scenario["simulation_time"]
    scenario["raw_gnn_prediction"] = prediction.copy()
    previous = scenario["last_prediction"]
    scenario["last_prediction_changes"] = {
        str(row.sensor_id): (float(prediction[int(row.gwn_index)] - previous[int(row.gwn_index)]) if previous is not None else 0.0)
        for row in bundle["mapping"].itertuples(index=False)
    }
    scenario["observed_congestion"] = hist[-1, :, TARGET_FEATURE].copy()
    # Keep raw predictions separate; the next current state adds the active load once.
    next_slice = hist[-1].copy()
    if scenario.get("global_weather") is not None:
        next_slice[:,3:6] = np.asarray(scenario["global_weather"],dtype=np.float32)[None,:]
    for index, weather_values in scenario["weather"].items():
        next_slice[index, list(WEATHER_FEATURES)] = weather_values
    scenario["history"] = np.concatenate((hist[1:], next_slice[None]), axis=0)
    scenario["last_prediction"] = prediction
    _sync_live_traffic(scenario)
    _advance_journey_clock(scenario)
    scenario["cycle"] += 1
    scenario["simulation_time"] += timedelta(minutes=15)
    scenario["inference_seconds"] = time.perf_counter() - started
    scenario["prediction_time"] = datetime.now().astimezone()
    scenario["next_due"] = datetime.now().astimezone() + timedelta(minutes=15)
    expire_arrived_vehicles(scenario)
    try:
        # The first route can reveal an arrival within this forecast's 15-minute step.
        # Remove those vehicles and solve again for survivors until routes are current.
        while True:
            scenario["routes_pending"] = False
            refresh_routes(bundle, scenario)
            if not expire_arrived_vehicles(scenario):
                break
    except Exception:
        invalidate_routes(scenario)
        raise
    scenario["last_forecast_run"] = forecast_clock_time
    scenario["last_forecast_run_clock_basis"] = "simulation"
    scenario["edits_since_forecast"] = {}
    scenario["last_forecast_arrivals"] = sorted(
        (vid for vid,row in scenario.get("vehicle_journeys",{}).items()
         if row["status"]=="Arrived" and vid not in arrivals_before),key=int)
    return prediction



def forecast_completion_notice(scenario):
    count = len(scenario.get("last_forecast_arrivals",()))
    if count:
        return f"Forecast complete. {count} vehicle(s) arrived at Destination and were removed."
    return "Forecast complete. Routes are ready."


def _free_flow_seconds(data):
    if data.get("travel_time") not in (None, ""):
        value = float(data["travel_time"])
    else:
        value = float(data.get("length", 1.0)) / max(float(data.get("speed_kph", 30.0)) / 3.6, 0.1)
    return max(value, 0.001)


def _dynamic_adjacency(bundle, prediction):
    mapped = {
        (str(row.u), str(row.v), str(row.key)): float(prediction[int(row.gwn_index)])
        for row in bundle["mapping"].itertuples(index=False)
    }
    graph = bundle["graph"]
    adjacency = {str(node): {} for node in graph.nodes}
    for u, v, key, data in graph.edges(keys=True, data=True):
        cost = _free_flow_seconds(data)
        congestion = mapped.get((str(u), str(v), str(key)))
        if congestion is not None:
            cost /= max(0.2, 1 - BETA * min(max(congestion, 0), 100) / 100)
        u, v = str(u), str(v)
        if v not in adjacency[u] or cost < adjacency[u][v]:
            adjacency[u][v] = cost
    return adjacency


def _path_from_solver(solver, source, sink):
    if source not in solver.dist or not np.isfinite(solver.dist[source]):
        return []
    result, seen, current = [source], {source}, source
    while current != sink:
        options = sorted(solver.sp.get(current, ()))
        if not options or options[0] in seen:
            return []
        current = options[0]
        result.append(current)
        seen.add(current)
    return result


def refresh_routes(bundle, scenario):
    """Calculate weights and routes only after a successful GNN forecast."""
    if scenario.get("routes_pending",True) or scenario["last_prediction"] is None:
        invalidate_routes(scenario)
        return
    if not scenario["vehicles"]:
        scenario["routes"] = {}
        return
    from Algorithms.DynamicSSSP import DynamicSSSP
    from road_presentation import route_edges, road_numbers
    # Route using the combined current congestion, including active vehicles.
    prediction = scenario["history"][-1,:,TARGET_FEATURE]
    adjacency = _dynamic_adjacency(bundle, prediction)
    # One sink and one shortest-path tree serve all vehicles.
    sink = scenario["sink"]["node"]
    solver = DynamicSSSP(adjacency, sink)
    numbers = road_numbers(bundle)
    cached = {}
    road_rows = {str(row.road_id): row for row in bundle["mapping"].itertuples(index=False)}
    grouped = defaultdict(list)
    for vid,vehicle in scenario["vehicles"].items():
        grouped[str(vehicle["road_id"])].append(vid)
    positions = {
        vid: (i+1)/(len(ids)+1)
        for ids in grouped.values() for i,vid in enumerate(ids)
    }
    for vehicle_id, vehicle in scenario["vehicles"].items():
        row = road_rows[str(vehicle["road_id"])]
        current = (str(row.u),str(row.v),str(row.key))
        vehicle["origin"] = str(row.v)
        vehicle["current_edge"] = current
        vehicle["position_fraction"] = positions[vehicle_id]
        vehicle["destination"] = sink
        vehicle["destination_road"] = scenario["sink"]["name"]
        # A vehicle already on u -> v must finish that edge before choosing a turn.
        tail = _path_from_solver(solver,str(row.v),sink)
        path = [str(row.u)] + tail if tail else []
        edges = [current] + route_edges(bundle,tail,prediction) if tail else []
        key = next(k for k in bundle["graph"][str(row.u)][str(row.v)] if str(k)==str(row.key))
        data = bundle["graph"][str(row.u)][str(row.v)][key]
        congestion = float(prediction[int(row.gwn_index)])
        current_cost = _free_flow_seconds(data)/max(.2,1-BETA*min(max(congestion,0),100)/100)
        seconds = ((1-positions[vehicle_id])*current_cost + float(solver.dist[str(row.v)])) if tail else float("inf")
        vehicle.update(route=path, travel_seconds=seconds, route_generation=scenario["cycle"])
        cached[vehicle_id] = {
            "vehicle_id": vehicle_id, "road_id": vehicle["road_id"],
            "destination_road": scenario["sink"]["name"], "sink_node": sink, "nodes": path,
            "travel_seconds": seconds, "route_generation": scenario["cycle"],
            "edges": edges, "current_road_included": True,
            "position_fraction": positions[vehicle_id],
        }
        cached[vehicle_id]["road_numbers"] = [numbers[edge] for edge in cached[vehicle_id]["edges"]]
    scenario["routes"] = cached
    scenario["route_generation"] = scenario["cycle"]
    departure_now = _journey_clock(scenario)
    for vehicle_id, route in cached.items():
        vehicle = scenario["vehicles"][vehicle_id]
        _sync_vehicle_demo_clock(scenario,vehicle,departure_now)
        schedule_vehicle_arrival(vehicle,route["travel_seconds"],departure_now,scenario["simulation_time"])


def road_display_table(bundle, scenario):
    prediction = scenario["last_prediction"]
    result = []
    for row in bundle["mapping"].itertuples(index=False):
        index = int(row.gwn_index)
        live = scenario["history"][-1, index]
        forecast = float(prediction[index]) if prediction is not None else None
        current = float(live[TARGET_FEATURE])
        count = sum(v["sensor_id"] == str(row.sensor_id) for v in scenario["vehicles"].values())
        result.append({
            "Road": row.road_id, "Road label": row.label,
            "Vehicles": count,
            "Vehicle congestion": round(count*VEHICLE_CONGESTION_DELTA,2),
            "Volume": round(float(live[0]), 2), "Occupancy": round(float(live[1]), 2),
            "Temperature °C": round(float(live[3]), 1), "Humidity %": round(float(live[4]), 1),
            "Precipitation mm": round(float(live[5]), 2),
            "Current congestion": round(current, 2),
            "Predicted +15m": round(forecast, 2) if forecast is not None else None,
            "Change": round(scenario["last_prediction_changes"].get(str(row.sensor_id), 0.0), 2),
            "sensor_id": str(row.sensor_id),
        })
    return pd.DataFrame(result)








def change_simulation_time(bundle, scenario, timestamp):
    """Change the clock while retaining prediction, current traffic and vehicle state."""
    chosen = pd.Timestamp(timestamp).to_pydatetime()
    if chosen.tzinfo is None:
        chosen = chosen.replace(tzinfo=DEMO_TIMEZONE)
    else:
        chosen = chosen.astimezone(DEMO_TIMEZONE)
    scenario["simulation_time"] = chosen.replace(second=0,microsecond=0)
    scenario["next_due"] = datetime.now().astimezone()+timedelta(minutes=15)


def simplify_display_numbers(scenario):
    """Upgrade existing session IDs while retaining vehicles, routes and history."""
    def number(value, prefix):
        text = str(value)
        if text.startswith(prefix):
            text = text[len(prefix):]
        return str(int(text))

    vehicles = {}
    for old_id, vehicle in scenario["vehicles"].items():
        vehicle["road_id"] = number(vehicle["road_id"], "R")
        vehicles[number(old_id, "V")] = vehicle
    routes = {}
    for old_id, route in scenario["routes"].items():
        vehicle_id = number(old_id, "V")
        route["vehicle_id"] = vehicle_id
        route["road_id"] = number(route["road_id"], "R")
        routes[vehicle_id] = route
    scenario["vehicles"], scenario["routes"] = vehicles, routes
