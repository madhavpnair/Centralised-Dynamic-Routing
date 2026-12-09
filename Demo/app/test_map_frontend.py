"""Native map transport and vehicle-dot regression checks."""
import sys,math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import networkx as nx
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import map_component as m
import live_backend as b
from map_actions import process_map_action

class MapFrontendTests(unittest.TestCase):
    def setUp(self):
        m._map_renderer.cache_clear()
        graph=nx.MultiDiGraph()
        graph.add_node("u",x=0,y=0);graph.add_node("v",x=1000,y=0)
        graph.add_edge("u","v",key="0",length=1000,travel_time=60)
        mapping=pd.DataFrame([dict(road_id="1",sensor_id="sensor",gwn_index=0,u="u",v="v",key="0",label="Road 1")])
        self.bundle=dict(history=np.zeros((12,2780,49),dtype=np.float32),mapping=mapping,
            graph=graph,display_graph=graph,sink=dict(name="Destination",node="v",x=1000,y=0),route_option_counts={"1":1})
        self.s=b.new_scenario(self.bundle)

    def test_sources_use_native_events_and_inline_assets(self):
        html,css,js=m._frontend_sources()
        self.assertIn('<main id="map-shell"',html)
        self.assertNotIn('<script',html)
        self.assertNotIn('href=',html)
        self.assertIn('export default function(component)',js)
        self.assertIn('emit("action",{',js)
        self.assertNotIn('postMessage',js)
        self.assertNotIn('componentReady',js)
        self.assertIn('--st-background-color',css)

    def test_native_trigger_reaches_python_wrapper(self):
        event=dict(event_id="e",session_token="test",action="add",road_id="1",count=1)
        calls=[]
        def renderer(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(action=event)
        with patch.object(m.components,"component",return_value=renderer) as register:
            self.assertEqual(m.render_map({"session_token":"test"}),event)
            self.assertEqual(register.call_args.kwargs['isolate_styles'],True)
            self.assertIn('on_action_change',calls[0])
            self.assertEqual(calls[0]['data']["session_token"],"test")

    def test_single_vehicle_marker_does_not_hide_under_road_number(self):
        b.add_vehicles(self.s,self.bundle['mapping'],1)
        payload=m.map_payload(self.bundle,self.s,session_token="test")
        road=payload['roads'][0]
        self.assertEqual(road['count'],1)
        self.assertEqual(len(road['vehicles']),1)
        marker=road['vehicles'][0]['point']
        self.assertGreater(math.dist(marker,road['label']),14+4.5)

    def test_mouse_event_updates_backend_and_dot_payload_once(self):
        state={"map_session_token":"test"}
        event=dict(event_id="add",session_token="test",action="add",road_id="1",count=3)
        self.assertIsNotNone(process_map_action(self.bundle,self.s,event,state))
        self.assertIsNone(process_map_action(self.bundle,self.s,event,state))
        payload=m.map_payload(self.bundle,self.s,session_token="test")
        self.assertEqual(len(payload['roads'][0]['vehicles']),3)
        np.testing.assert_allclose(self.s['history'][-1,0,:3],[15,6,9.6])
        process_map_action(self.bundle,self.s,dict(event,event_id="remove",action="remove",count=2),state)
        self.assertEqual(len(m.map_payload(self.bundle,self.s)['roads'][0]['vehicles']),1)
        process_map_action(self.bundle,self.s,dict(event,event_id="clear",action="clear"),state)
        self.assertEqual(len(m.map_payload(self.bundle,self.s)['roads'][0]['vehicles']),0)

if __name__=="__main__":unittest.main()
