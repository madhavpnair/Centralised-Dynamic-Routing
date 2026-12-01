# Centralised Dynamic Routing

Run from the repository root:

    python -m pip install -r Demo/requirements.txt
    Demo/.venv/bin/python -m streamlit run Demo/app/live_demo.py

## Map controls

- Right-click a colored road, its number, or a vehicle dot. Enter a count in the popup and click Add vehicles. The same popup supports Remove count and Clear road.
- Select a road beside the three weather bars to set its temperature, humidity and precipitation at the latest timestamp. Other roads and the previous 11 records stay unchanged. Each road retains its own weather across forecasts; selecting a road loads its values without editing inputs.
- The read-only clock shows the shared simulation time in IST and advances 15 minutes after each forecast. There are no date or time editing controls.
- Click Forecast to run the real GNN and then refresh shortest routes. Select a vehicle in Route inspector to highlight its saved route. Drag the map to pan, scroll to zoom, or use the fit button.

The SVG map uses the existing physical road geometry and connections. It requires no external map service. Repeated Streamlit rerenders do not replay popup actions; a reset also discards stale map events.

## Appearance and notifications

Use the top-right menu's Theme choices: Light, Dark, or System. System follows your device appearance. The interface, road map, and right-click popup follow the selected theme.

Confirmation popups show a shrinking countdown bar underneath the message and dismiss after three seconds. Hovering over a notification or focusing its close button pauses both the countdown and dismissal. There is no duration slider. Display preferences do not change traffic inputs or trigger a forecast.

The Last forecast run card shows the demo clock time captured when the latest successful forecast starts, before its 15-minute advance. It does not show the local wall-clock completion time. Edits since last forecast summarizes vehicle additions/removals per road and the latest weather edit for each affected road. A successful forecast clears this summary; failed runs retain it. Reset clears both cards.

## Current congestion and predictions

The raw GNN output remains in Predicted +15m. Current congestion is calculated as:

    current = clip(latest GNN prediction + 3.2 * active vehicle count, 0, 100)

Before the first forecast, the prediction baseline is zero. For example, prediction 4 with eight active vehicles gives current congestion 29.6. Repeating a forecast or refreshing the UI uses the latest prediction plus that same active contribution once; it does not repeatedly add the contribution to the previous current value. Removing vehicles reduces their contribution. Removing all vehicles leaves the bounded predicted congestion.

Current congestion is used for route costs, map colors and the latest record of the next GNN input. The predicted column is never replaced with this combined value.

Forecast reads the previous 11 stored records and the latest current record exactly as stored, normalizes with the saved scaler, and evaluates Graph WaveNet with shape [1,49,2780,12]. The output is denormalized and preserved without a forced prediction floor or clipping. After advancing, the oldest record is dropped and the latest current record is rebuilt from the new prediction plus active vehicles.

## Startup and traffic controls

New sessions and Reset start at today's local time in IST with all 12 traffic records zero for every trained sensor. Required non-traffic road/weather features are retained. After forecasts, even roads with no vehicles can have current congestion equal to the model prediction.

Each active vehicle adds 5 volume units and 2 occupancy points above the zero background; occupancy is capped at 100. Its congestion contribution is 3.2 points. Right-click Add / Remove count uses that road and the entered count. Clear road clears only that road; excessive removal reports available count without changing state.

Adding/removing vehicles updates only the latest current record and marks routes as awaiting Forecast. Older history records remain unchanged. Vehicle dots are black, road labels are simple numbers, and numeric vehicle counts are not appended to map road labels.

Weather edits affect only the selected road's latest input and carry forward for that road. They show a Run Forecast notification, mark all routes Awaiting forecast, and are listed per road in Edits since last forecast. Editing weather does not run the model or solver; the next forecast uses the edited values with the previous 11 records. The read-only clock shows the shared simulation time. The checkpoint has no explicit date/hour input feature.

Forecast runs immediately and advances 15 simulated minutes. Auto-run performs it every 15 wall-clock minutes while the app is open.

## Neutral interface and routing

The interface uses Centralised Dynamic Routing, Road 1 through Road 15, and Destination. Geographic street names and source-dataset labels are not displayed. Original physical geometry, one-way connections, sensor mapping and model artifacts are retained internally.

The selected network contains 15 sensor-matched roads and 24 supporting directed street segments, forming nine independent undirected physical loops. Every selected road can reach the shared destination from its downstream end. Onward-route counts vary with direction rules.

Vehicles finish the remaining portion of their selected road before following the shortest onward path. The overlay starts at the vehicle's marker. One DynamicSSSP tree serves all vehicles. Internal travel-time weights use combined current congestion on sensor roads; supporting streets keep their free-flow costs. Travel duration is shown in the Vehicle journey timings table; route text and the map do not show ETAs.

Route text lists only sensor-road numbers followed by Destination. Supporting-road numbers remain hidden from route text. Supporting streets remain in the actual path and map overlay.

## Input audit and cache behavior

Inspect GNN input: all 12 timestamps shows a frozen copy of the exact last input before normalization. Record 12 is the latest. The model still evaluates all 2,780 trained sensor nodes, including the 15 displayed roads.

Local files and the network profile are fingerprinted to refresh changed modules and cached resources. Existing sessions are upgraded to the current formula without clearing vehicles or rewriting older records. A different road selection or incompatible old traffic-state version resets the session. Reset clears all session data.


## GNN-first route calculation

Vehicle additions, single/bulk removals and weather edits change inputs and invalidate every cached route. The GUI shows Awaiting forecast. It does not compute new congestion weights or invoke DynamicSSSP on these edits.

A successful Forecast executes this order: current stored 12-record history → real GNN output → current congestion (raw prediction plus active vehicle contribution) → dynamic edge weights → one shared DynamicSSSP tree → cached routes. Graph topology and static free-flow costs are loaded at startup, while dynamic weights and route solving occur only after inference. If inference fails, routes remain pending rather than showing stale results.

The internal route helper also refuses to calculate routes while input changes are pending or no prediction exists. Old running sessions are upgraded by clearing their old route cache without deleting vehicles or input history.


## Automatic vehicle arrivals and timing table

The demo treats each raw solver travel-time value as decimal minutes: a value of 14.35 means 14 minutes 21 seconds. Route selection still uses the existing relative weights; the journey countdown uses a 60-times scale. The demo-clock start time is captured at addition; the first valid route supplies its duration. Replanning retains the original departure time.

The open GUI checks arrivals every second. Each forecast after the first advances the journey clock by at least 15 minutes. Time already elapsed naturally since the previous forecast is not counted twice. A 14.35-minute journey is therefore removed automatically after that duration, or at the next forecast's 15-minute step. A 20-minute journey survives that step and has about five minutes left; it can finish by real time or the following forecast. Newly added vehicles receive a route during the next forecast and are removed in that same run if their travel duration fits the elapsed demo time. A failed model inference does not advance the journey clock.

Arrivals reduce volume, occupancy and vehicle-added congestion, invalidate stale routes, and remain in the session timing log. The table shows start time, decimal-minute duration, and completion time on the journey clock. A forecast may fast-forward completion ahead of the current wall clock; the actual detection time is stored separately in memory. Completed historical records created before minute-mode retain their actual original seconds, displayed as minutes. Reset or ending the session clears the log.

## Local map loading and mouse controls

The map uses Streamlit's native v2 component API with inline HTML, CSS, and JavaScript. It has no iframe, temporary frontend directory, custom /component URL, or postMessage handshake. Vehicle actions use native one-shot trigger events; Python validates each action and sends the updated road markers back to the map.

Road-number badges are offset from the road midpoint and vehicle dots render above labels. This keeps a single midpoint vehicle visible. The map preserves its pan/zoom state across updates. Light, Dark, and System themes use native Streamlit theme variables.

Keep Streamlit >=1.67 and the complete Demo/app/map_frontend directory. After changing from the old iframe implementation, stop Streamlit, start it again, and hard-refresh or close/reopen the preview so it does not retain the old iframe. Restart from the repository root with python -m streamlit run Demo/app/live_demo.py.


Vehicle start and arrival timestamps use the demo timeline. A vehicle added when the displayed clock is 09:15 starts at 09:15; a 14.35-minute journey completes at 09:29:21. Reforecasts preserve that start timestamp. Active journeys from older running sessions are anchored to the demo forecast clock once; previously archived records retain their historical timestamps. Local wall time is used only internally to record detection. The table's arrival timestamp is the journey's completion time, not the later forecast click time.


## Start at vehicle addition

Start time is captured from the demo clock as soon as vehicles are added, including before a route is available. The next successful forecast advances that clock by 15 minutes, calculates their travel durations, and removes vehicles whose duration fits the elapsed interval in that same run. For example, add at 09:00 with a 14.35-minute route: that forecast removes the vehicle, records arrival at 09:14:21, and shows an arrival-count popup. Survivors' routes are recalculated after arrivals without rerunning the GNN. Both manual and automatic forecasts show the popup. The journey table retains departed vehicles and their addition timestamps.
