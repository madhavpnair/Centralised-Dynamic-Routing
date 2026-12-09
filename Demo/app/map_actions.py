"""Validated, idempotent browser-map actions for the in-memory scenario."""


def process_map_action(bundle, scenario, event, ui_state):
    if not isinstance(event,dict) or not event.get("event_id"):
        return None
    event_id=str(event["event_id"])
    seen=ui_state.setdefault("map_event_ids",[])
    if event_id in seen:
        return None
    seen.append(event_id)
    del seen[:-256]
    if event.get("session_token") != ui_state.get("map_session_token"):
        return None
    road_id=str(event.get("road_id",""))
    row=bundle["mapping"][bundle["mapping"]["road_id"]==road_id]
    if row.empty:
        raise ValueError("Choose one of the numbered roads.")
    action=event.get("action")
    if action not in ("add","remove","clear"):
        raise ValueError("Unknown vehicle action.")
    count=event.get("count")
    if action!="clear":
        if isinstance(count,bool) or not isinstance(count,int) or not 1<=count<=1000:
            raise ValueError("Enter a whole vehicle count between 1 and 1000.")
    from live_backend import add_vehicles,remove_vehicles_from_road
    if action=="add":
        ids=add_vehicles(scenario,row,count)
        message=f"Added {len(ids)} vehicle(s) to Road {road_id}."
    else:
        ids=remove_vehicles_from_road(scenario,road_id,None if action=="clear" else count)
        message=f"Removed {len(ids)} vehicle(s) from Road {road_id}."
    ui_state["source20"]=road_id
    return message+" Run Forecast to update routes."

