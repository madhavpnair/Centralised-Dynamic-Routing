"""Vehicle marker positions and friendly road numbers for cached routes."""
from shapely.geometry import LineString
from shapely.ops import substring

from road_neighborhood import edge_coordinates


def vehicle_points(coords, vehicle_ids):
    """Put one marker per vehicle along the original physical road geometry."""
    line = LineString(coords)
    count = len(vehicle_ids)
    points = [line.interpolate((i+1)/(count+1), normalized=True) for i in range(count)]
    return [p.x for p in points], [p.y for p in points], list(vehicle_ids)


def road_numbers(bundle):
    """Reserve the displayed sensor-road numbers; number supporting street edges."""
    numbers = {}
    for row in bundle["mapping"].itertuples(index=False):
        numbers[(str(row.u),str(row.v),str(row.key))] = str(row.road_id)
    next_number = max(map(int,numbers.values()),default=0)+1
    for graph in (bundle["display_graph"],bundle["graph"]):
        for u,v,key in sorted(graph.edges(keys=True),key=lambda edge: tuple(map(str,edge))):
            edge = (str(u),str(v),str(key))
            if edge not in numbers:
                numbers[edge] = str(next_number)
                next_number += 1
    return numbers


def route_edges(bundle, nodes, prediction):
    """Choose the physical parallel edge with the routing algorithm's current cost."""
    from src.paths import BETA
    predicted = {
        (str(r.u),str(r.v),str(r.key)):float(prediction[int(r.gwn_index)])
        for r in bundle["mapping"].itertuples(index=False)
    }
    result = []
    for u,v in zip(nodes,nodes[1:]):
        def cost(key):
            data = bundle["graph"][u][v][key]
            if data.get("travel_time") not in (None,""):
                value = float(data["travel_time"])
            else:
                value = float(data.get("length",1))/max(float(data.get("speed_kph",30))/3.6,.1)
            value = max(value,.001)
            congestion = predicted.get((str(u),str(v),str(key)))
            if congestion is not None:
                value /= max(.2,1-BETA*min(max(congestion,0),100)/100)
            return value
        key = min(bundle["graph"][u][v],key=lambda k:(cost(k),str(k)))
        result.append((str(u),str(v),str(key)))
    return result


def route_road_labels(bundle, route):
    numbers = road_numbers(bundle)
    return [numbers[tuple(map(str,edge))] for edge in route.get("edges",[])]



def sensor_route_text(bundle, route):
    """Show only the displayed sensor-road numbers; retain full route data internally."""
    if not route or not route.get("nodes"):
        return "No route available"
    sensor_ids = set(bundle["mapping"]["road_id"].astype(str))
    visible = [str(number) for number in route.get("road_numbers", []) if str(number) in sensor_ids]
    return " → ".join(visible + [bundle.get("sink", {}).get("short_label", "Destination")])


def remaining_road_coordinates(coords, fraction):
    geometry = substring(LineString(coords),float(fraction),1.0,normalized=True)
    return list(geometry.coords)
