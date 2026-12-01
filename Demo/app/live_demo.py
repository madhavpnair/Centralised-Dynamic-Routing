"""Map-first traffic demo with road-specific weather controls and right-click vehicle actions."""
from datetime import datetime,timedelta
from pathlib import Path
from uuid import uuid4
import sys
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

APP_DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(APP_DIR))
from runtime_loader import refresh_demo_modules
SOURCE_REVISION=refresh_demo_modules(APP_DIR)
from live_backend import (
    ROAD_COUNT,TRAFFIC_STATE_VERSION,DEMO_TIMEZONE,new_scenario,load_demo_bundle,
    predict_and_advance,ensure_current_congestion_rule,ensure_gnn_first_routes,
    invalidate_routes,update_weather,expire_arrived_vehicles,
    road_display_table,simplify_display_numbers,vehicle_journey_table,forecast_completion_notice,
)
from map_component import map_payload,render_map
from map_actions import process_map_action
from road_presentation import sensor_route_text

st.set_page_config(page_title="Centralised Dynamic Routing",page_icon="🚦",layout="wide")
st.markdown("""
<style>
.block-container{max-width:1600px;padding:1.35rem 2.2rem 3rem}
h1,h2,h3{letter-spacing:-.5px}h3{font-size:1.05rem!important}
[data-testid="stVerticalBlockBorderWrapper"]>div{border-radius:16px!important}
[data-testid="stMetricLabel"]{font-size:.73rem}[data-testid="stMetricValue"]{font-size:1.55rem}
.stButton button{border-radius:10px;transition:background .15s,border-color .15s}
.stButton button[kind="primary"]{background:#187f7c;border-color:#187f7c;color:white}
[data-testid="stAppDeployButton"],[data-testid="stDeployButton"],.stAppDeployButton{display:none!important}
.brand-title{color:inherit;font-size:27px;font-weight:750;line-height:1.2;letter-spacing:-1px;margin:0}
.brand-sub{font-size:11px;opacity:.7;margin:7px 0 0}
.clock-display{display:flex;align-items:center;justify-content:center;gap:8px;padding:10px 12px;border:1px solid color-mix(in srgb,currentColor 20%,transparent);border-radius:10px;background:color-mix(in srgb,currentColor 3%,transparent);font-size:16px;white-space:nowrap}.clock-zone{font-size:10px;opacity:.7}
.section-tag{font-size:10px;letter-spacing:1.7px;opacity:.7;font-weight:750}
.pending-pill,.ready-pill{display:inline-block;padding:6px 10px;border-radius:8px;font-size:10px;font-weight:650;border:1px solid color-mix(in srgb,currentColor 20%,transparent)}
.pending-pill{background:#c7972720}.ready-pill{background:#279a7920}
.route-line{font-size:16px;line-height:1.9;font-weight:600}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden}
@media(max-width:800px){.block-container{padding:1rem}.brand-title{font-size:23px}}
/* Countdown shares the toast's three-second lifetime and native hover/focus pause. */
[data-testid="stToast"]{position:relative;overflow:hidden;padding-bottom:14px}
[data-testid="stToast"]::after{content:"";position:absolute;left:0;right:0;bottom:0;height:3px;background:#21a99d;transform-origin:left;animation:notification-countdown 3s linear forwards;pointer-events:none}
@keyframes notification-countdown{from{transform:scaleX(1)}to{transform:scaleX(0)}}
body:has([data-testid="stToast"]:hover) [data-testid="stToast"]::after,
body:has([data-testid="stToast"]:focus-within) [data-testid="stToast"]::after,
[aria-label="Notifications"]:is(:hover,:focus-within) [data-testid="stToast"]::after{animation-play-state:paused}
</style>
""",unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_bundle(version,source_revision):
    return load_demo_bundle()

try:
    with st.spinner("Loading the road network and trained GNN…"):
        bundle=get_bundle("map-first-v1",SOURCE_REVISION)
except Exception as exc:
    st.error(f"Could not load the demo: {exc}")
    st.stop()
ids=tuple(bundle["mapping"]["sensor_id"].astype(str))
if ("scenario20" not in st.session_state or
    st.session_state.scenario20.get("road_sensor_ids")!=ids or
    st.session_state.scenario20.get("traffic_state_version")!=TRAFFIC_STATE_VERSION):
    st.session_state.scenario20=new_scenario(bundle)
    st.session_state.map_session_token=str(uuid4())
    for k in ("weather_road_id","road_temperature","road_humidity","road_rain"):
        st.session_state.pop(k,None)
scenario=st.session_state.scenario20
mapping=bundle["mapping"]
simplify_display_numbers(scenario)
if scenario.get("sink")!=bundle["sink"]:
    scenario["sink"]=dict(bundle["sink"]);invalidate_routes(scenario)
ensure_current_congestion_rule(bundle,scenario)
ensure_gnn_first_routes(scenario)
if "map_session_token" not in st.session_state:
    st.session_state.map_session_token=str(uuid4())
def select_weather_road():
    row=mapping[mapping.road_id==st.session_state.weather_road_id].iloc[0]
    raw=st.session_state.scenario20["history"][-1,int(row.gwn_index),3:6]
    for key,value,low,high in zip(("road_temperature","road_humidity","road_rain"),raw,(-30,0,0),(55,100,100)):
        st.session_state[key]=float(np.clip(value,low,high))


if st.session_state.get("weather_road_id") not in mapping.road_id.tolist():
    st.session_state.weather_road_id=mapping.road_id.iloc[0]
    select_weather_road()
elif any(key not in st.session_state for key in ("road_temperature","road_humidity","road_rain")):
    select_weather_road()


def weather_changed():
    road_id=st.session_state.weather_road_id
    row=mapping[mapping.road_id==road_id].iloc[0]
    if update_weather(st.session_state.scenario20,row,
        st.session_state.road_temperature,st.session_state.road_humidity,
        st.session_state.road_rain):
        st.session_state.notice=f"Weather updated for Road {road_id}. Run Forecast to update routes."


def reset_demo():
    st.session_state.scenario20=new_scenario(bundle)
    st.session_state.map_session_token=str(uuid4())
    for key in ("weather_road_id","road_temperature","road_humidity","road_rain"):
        st.session_state.pop(key,None)

@st.fragment(run_every=1 if scenario["vehicles"] else None)
def monitor_vehicle_arrivals():
    arrived=expire_arrived_vehicles(st.session_state.scenario20)
    if arrived:
        st.session_state.notice=f"{len(arrived)} vehicle(s) reached Destination and were removed."
        st.rerun()

brand,clock,forecast=st.columns([5,1.6,2.2],vertical_alignment="center")
with brand:
    st.markdown('<h1 class="brand-title">Centralised Dynamic Routing</h1><div class="brand-sub">Shape the traffic. Forecast congestion. Find the next route.</div>',unsafe_allow_html=True)
with clock:
    st.markdown('<div class="clock-display" role="timer" aria-label="Simulation clock">🕒 <time>'+scenario["simulation_time"].strftime("%H:%M")+'</time><span class="clock-zone">IST</span></div>',unsafe_allow_html=True)
with forecast:
    if st.button("Forecast · +15 min",type="primary",width="stretch"):
        try:
            with st.spinner("Running GNN → edge weights → shortest routes…"):
                predict_and_advance(bundle,scenario)
            st.session_state.notice=forecast_completion_notice(scenario)
            st.rerun()
        except Exception as exc:
            st.error(f"Forecast failed: {exc}")
st.write("")
with st.container(border=True):
    weather_title,weather_note=st.columns([1,3])
    weather_title.markdown('<span class="section-tag">ROAD WEATHER</span>',unsafe_allow_html=True)
    weather_note.caption("Select a road · changes only its latest GNN input record")
    road,t,h,p=st.columns([1,1.4,1.4,1.4],gap="large")
    road.selectbox("Weather road",mapping.road_id.tolist(),key="weather_road_id",
        format_func=lambda road_id:f"Road {road_id}",on_change=select_weather_road)
    t.slider("☀ Temperature (°C)",-30.0,55.0,step=.5,key="road_temperature",on_change=weather_changed)
    h.slider("◉ Humidity (%)",0.0,100.0,step=1.0,key="road_humidity",on_change=weather_changed)
    p.slider("☂ Precipitation (mm)",0.0,100.0,step=.1,key="road_rain",on_change=weather_changed)

metrics=st.columns([1,1,1,1,1.4],vertical_alignment="center")
metrics[0].metric("NUMBERED ROADS",ROAD_COUNT)
metrics[1].metric("ACTIVE VEHICLES",len(scenario["vehicles"]))
metrics[2].metric("INPUT WINDOW","12 records")
metrics[3].metric("FORECAST CYCLES",scenario["cycle"])
with metrics[4]:
    options,reset=st.columns([1.5,1])
    auto=options.toggle("Auto · 15 min",value=False)
    if reset.button("Reset",width="stretch"):
        reset_demo();st.rerun()
if auto:
    st_autorefresh(interval=30_000,key="global_auto_clock")
    if datetime.now().astimezone()>=scenario["next_due"]:
        try:
            predict_and_advance(bundle,scenario)
            st.session_state.notice=forecast_completion_notice(scenario)
            st.rerun()
        except Exception as exc:
            st.error(f"Forecast failed: {exc}")
if "notice" in st.session_state:
    st.toast(st.session_state.pop("notice"),duration=3)

map_col,inspector=st.columns([3.7,1],gap="large")
route_to_show=None
with inspector:
    with st.container(border=True):
        st.markdown('<span class="section-tag">ROUTE INSPECTOR</span>',unsafe_allow_html=True)
        pending=scenario.get("routes_pending",True)
        if pending:
            st.markdown('<p class="pending-pill">Awaiting forecast</p>',unsafe_allow_html=True)
            st.caption("Traffic inputs changed. Run Forecast to calculate fresh routes.")
        else:
            st.markdown('<p class="ready-pill">Routes ready</p>',unsafe_allow_html=True)
        if scenario["routes"]:
            chosen=st.selectbox("Show vehicle route",["None"]+list(scenario["routes"]),
                format_func=lambda vid:"Choose a vehicle" if vid=="None" else f"Vehicle {vid} · Road {scenario['routes'][vid]['road_id']}")
            if chosen!="None":
                route_to_show=chosen
                st.markdown("**Vehicle "+chosen+"**")
                st.markdown('<div class="route-line">'+sensor_route_text(bundle,scenario["routes"][chosen])+'</div>',unsafe_allow_html=True)
                st.caption("Only numbered sensor roads appear in this route text.")
        elif not scenario["vehicles"]:
            st.caption("Right-click any numbered road to add your first vehicle.")
    with st.container(border=True):
        st.markdown('<span class="section-tag">LAST FORECAST RUN</span>',unsafe_allow_html=True)
        last_run=(scenario.get("last_forecast_run")
            if scenario.get("last_forecast_run_clock_basis")=="simulation"
            else scenario.get("last_gnn_input_end"))
        if last_run is None:
            st.caption("Not run yet")
        else:
            clock_run=last_run.astimezone(DEMO_TIMEZONE)
            st.markdown("### "+clock_run.strftime("%H:%M")+" IST")
            st.caption(clock_run.strftime("%d %b %Y"))
    with st.container(border=True):
        st.markdown('<span class="section-tag">EDITS SINCE LAST FORECAST</span>',unsafe_allow_html=True)
        edits=scenario.get("edits_since_forecast",{})
        if not edits:
            st.caption("No edits recorded.")
        for road_id,counts in edits.get("roads",{}).items():
            row=mapping[mapping.road_id==road_id]
            if row.empty:
                continue
            current=scenario["history"][-1,int(row.iloc[0].gwn_index)]
            st.markdown("**Road "+road_id+"**")
            st.caption(f"Added {counts['added']} · Removed {counts['removed']} · Arrived {counts.get('arrived',0)} vehicles")
            st.caption(f"Volume {current[0]:.0f} · Occupancy {current[1]:.1f} · Congestion {current[2]:.1f}")
        for road_id,weather_values in edits.get("weather_roads",{}).items():
            temp,humidity,rain=weather_values
            st.markdown("**Weather · Road "+road_id+"**")
            st.caption(f"{temp:g} °C · Humidity {humidity:g}% · Rain {rain:g} mm")

with map_col:
    payload=map_payload(bundle,scenario,route_to_show,
        st.session_state.get("map_fit_revision",0),st.session_state.map_session_token)
    event=render_map(payload)
    try:
        message=process_map_action(bundle,scenario,event,st.session_state)
        if message:
            st.session_state.notice=message
            st.rerun()
    except ValueError as exc:
        st.error(str(exc))

st.markdown("### Vehicle journey timings")
st.dataframe(vehicle_journey_table(scenario),hide_index=True,width="stretch",
    column_config={"Travel time (min)":st.column_config.NumberColumn(format="%.2f")})

with st.expander("Vehicles & saved routes",expanded=False):
    if scenario["vehicles"]:
        rows=[{
            "Vehicle":vid,"Road":v["road_id"],
            "Route":"Awaiting forecast" if scenario.get("routes_pending",True) else sensor_route_text(bundle,scenario["routes"].get(vid)),
        } for vid,v in scenario["vehicles"].items()]
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    else:
        st.caption("No vehicles yet. Right-click a road to add them.")
with st.expander("Road conditions",expanded=False):
    table=road_display_table(bundle,scenario).drop(columns=["sensor_id","Road label","Predicted +15m","Change"])
    st.dataframe(table,hide_index=True,width="stretch")

with st.expander("Inspect GNN input: all 12 timestamps"):
    snapshot=scenario.get("last_gnn_input")
    if snapshot is None:
        st.info("Run Forecast to record the exact input window.")
    else:
        compare=st.multiselect("Compare road inputs",mapping.road_id.tolist(),default=["1","2"],key="audit_roads")
        rows=[]
        for rid in compare:
            index=int(mapping[mapping.road_id==rid].iloc[0].gwn_index)
            for step in range(12):
                record=snapshot[step,index]
                rows.append({"Road":rid,"Input record":step+1,
                    "Time":scenario["last_gnn_input_end"]-timedelta(minutes=15*(11-step)),
                    "Volume":float(record[0]),"Occupancy":float(record[1]),"Congestion":float(record[2]),
                    "Temperature":float(record[3]),"Humidity":float(record[4]),"Precipitation":float(record[5]),"Latest":step==11})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch",height=460)

with st.expander("How the pipeline works"):
    st.write("Vehicle and road-weather edits update only the latest stored timestamp and invalidate routes. Forecast runs the actual GNN, calculates edge weights, and then runs one DynamicSSSP for the updated real-world road network graph.")
    st.write("A new session starts with 12 zero-traffic records and today's local time. Current congestion is the raw prediction plus 3.2 points per active vehicle, bounded to 0–100. Volume adds 5 units per vehicle and occupancy adds 2 points, capped at 100.")
    st.write("The model's raw prediction is unchanged. The current state enters the next rolling window. Weather is specific to each road; the clock is shared.")
    st.write("Road geometry and direction rules come from the saved physical network. ")


# Register periodic work only after the map and its frontend have been mounted.
monitor_vehicle_arrivals()
