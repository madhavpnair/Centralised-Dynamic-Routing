"""Native SVG road-map component with right-click vehicle controls."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256

import streamlit.components.v2 as components
from shapely.geometry import LineString

from road_neighborhood import edge_coordinates
from road_presentation import vehicle_points, remaining_road_coordinates
from map_layout import place_road_labels



def map_payload(bundle, scenario, route_id=None, fit_revision=0, session_token=""):
    graph, view = bundle["graph"], bundle["display_graph"]
    edges = [(u,v,key,edge_coordinates(graph,u,v,key)) for u,v,key in view.edges(keys=True)]
    points = [p for _,_,_,coords in edges for p in coords]
    xmin,xmax = min(p[0] for p in points),max(p[0] for p in points)
    ymin,ymax = min(p[1] for p in points),max(p[1] for p in points)
    width,height,padding = 1100,720,58
    scale = min((width-2*padding)/max(xmax-xmin,1),(height-2*padding)/max(ymax-ymin,1))
    ox,oy = (width-(xmax-xmin)*scale)/2,(height-(ymax-ymin)*scale)/2
    project = lambda p: [float(ox+(p[0]-xmin)*scale),float(oy+(ymax-p[1])*scale)]
    prediction = scenario["last_prediction"]
    roads,anchors = [],[]
    for row in bundle["mapping"].itertuples(index=False):
        key = next(k for k in graph[row.u][row.v] if str(k)==str(row.key))
        coords = edge_coordinates(graph,row.u,row.v,key)
        index = int(row.gwn_index)
        traffic = scenario["history"][-1,index]
        vehicle_ids = [vid for vid,v in scenario["vehicles"].items() if v["road_id"]==row.road_id]
        xs,ys,ids = vehicle_points(coords,vehicle_ids)
        middle = LineString(coords).interpolate(.5,normalized=True)
        anchor = project((middle.x,middle.y))
        anchors.append((float(middle.x),float(middle.y),str(row.road_id)))
        roads.append({
            "id":str(row.road_id),"points":[project(p) for p in coords],
            "anchor":anchor,"label":anchor[:],"count":len(ids),
            "volume":float(traffic[0]),"occupancy":float(traffic[1]),
            "congestion":float(traffic[2]),
            "prediction":float(prediction[index]) if prediction is not None else None,
            "choices":int(bundle["route_option_counts"].get(str(row.road_id),0)),
            "vehicles":[{"id":vid,"point":project((x,y))} for x,y,vid in zip(xs,ys,ids)],
        })
    # Road shapes stay physical; only the badge positions are separated.
    world_bounds=(xmin-(padding/scale),xmax+(padding/scale),
                  ymin-(padding/scale),ymax+(padding/scale))
    shifts = place_road_labels(anchors,world_bounds,width=width,height=height)
    for road,(dx,dy) in zip(roads,shifts):
        road["label"]=[road["anchor"][0]+float(dx),road["anchor"][1]-float(dy)-24]
    route=[]
    if route_id in scenario["routes"]:
        cached=scenario["routes"][route_id]
        for i,(u,v,key_text) in enumerate(cached["edges"]):
            key=next(k for k in graph[u][v] if str(k)==str(key_text))
            coords=edge_coordinates(graph,u,v,key)
            if i==0:
                coords=remaining_road_coordinates(coords,cached["position_fraction"])
            route.append([project(p) for p in coords])
    sink=scenario["sink"]
    return {
        "width":width,"height":height,
        "streets":[[project(p) for p in coords] for _,_,_,coords in edges],
        "roads":roads,"route":route,"destination":project((sink["x"],sink["y"])),
        "fit_revision":int(fit_revision),"session_token":session_token,
        "route_id":route_id or "", "pending":bool(scenario.get("routes_pending",True)),
    }


def _frontend_sources():
    frontend = Path(__file__).resolve().parent / "map_frontend"
    sources = []
    for name in ("index.html","styles.css","app.js"):
        path = frontend / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing map frontend asset: {path}. Restore Demo/app/map_frontend.")
        sources.append(path.read_text(encoding="utf-8"))
    return tuple(sources)


@lru_cache(maxsize=4)
def _map_renderer(html, css, javascript):
    """Inline v2 assets use Streamlit's own transport, without component iframe URLs."""
    version = sha256((html+css+javascript).encode("utf-8")).hexdigest()[:16]
    return components.component("traffic_road_map_v2_"+version,
        html=html,css=css,js=javascript,isolate_styles=True)


def render_map(payload, key="interactive_road_map"):
    renderer = _map_renderer(*_frontend_sources())
    result = renderer(data=payload,key=key+"_v2",on_action_change=lambda: None,
        width="stretch",height="content")
    return result.action
