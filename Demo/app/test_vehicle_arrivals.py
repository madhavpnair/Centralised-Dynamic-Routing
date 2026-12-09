"""Run: python -m unittest discover -s Demo/app -p test_vehicle_arrivals.py"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
import live_backend as b

class VehicleArrivalTests(unittest.TestCase):
    def setUp(self):
        clock_patch=patch.object(b.time,"monotonic",return_value=100)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)
        graph=nx.MultiDiGraph()
        graph.add_edge("u","v",key="0",travel_time=100)
        graph.add_edge("v","sink",key="0",travel_time=40)
        mapping=pd.DataFrame([dict(road_id="1",sensor_id="sensor",gwn_index=0,u="u",v="v",key="0")])
        self.bundle=dict(history=np.zeros((12,2780,49),dtype=np.float32),mapping=mapping,
                         sink=dict(name="Destination",node="sink"),graph=graph,display_graph=graph)
        self.s=b.new_scenario(self.bundle)

    def route(self,now=100):
        self.s["last_prediction"]=np.zeros(2780,dtype=np.float32)
        self.s["routes_pending"]=False
        with patch.object(b.time,"monotonic",return_value=now):
            b.refresh_routes(self.bundle,self.s)

    def test_arrival_uses_solver_time_and_reduces_only_latest_features(self):
        ids=b.add_vehicles(self.s,self.bundle["mapping"],2)
        self.assertEqual(b.expire_arrived_vehicles(self.s,now=999),[])
        self.route()
        for vid in ids:
            vehicle=self.s["vehicles"][vid]
            self.assertAlmostEqual(vehicle["arrival_deadline_monotonic"],100+vehicle["journey_travel_seconds"])
        earliest=min(ids,key=lambda vid:self.s["vehicles"][vid]["arrival_deadline_monotonic"])
        deadline=self.s["vehicles"][earliest]["arrival_deadline_monotonic"]
        older=self.s["history"][:-1].copy()
        self.assertEqual(b.expire_arrived_vehicles(self.s,deadline-.001),[])
        self.assertEqual(b.expire_arrived_vehicles(self.s,deadline),[earliest])
        np.testing.assert_allclose(self.s["history"][-1,0,:3],[5,2,3.2])
        np.testing.assert_array_equal(self.s["history"][:-1],older)
        self.assertTrue(self.s["routes_pending"])
        self.assertFalse(self.s["routes"])
        self.assertEqual(self.s["edits_since_forecast"]["roads"]["1"]["arrived"],1)
        self.assertEqual(b.expire_arrived_vehicles(self.s,deadline),[])

    def test_input_edits_preserve_deadlines_and_reforecast_does_not_restart(self):
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        self.route()
        original=self.s["vehicles"][ids[0]]["arrival_deadline_monotonic"]
        b.update_weather(self.s,self.bundle["mapping"].iloc[0],20,60,0)
        self.assertEqual(self.s["vehicles"][ids[0]]["arrival_deadline_monotonic"],original)
        self.route(now=120)
        vehicle=self.s["vehicles"][ids[0]]
        self.assertEqual(vehicle["journey_started_monotonic"],100)
        self.assertAlmostEqual(vehicle["arrival_deadline_monotonic"],100+vehicle["journey_travel_seconds"])
        self.assertAlmostEqual(vehicle["arrival_deadline_monotonic"],original)
        b.remove_vehicles_from_road(self.s,"1")
        self.assertEqual(b.expire_arrived_vehicles(self.s,999),[])

    def test_unreachable_unrouted_and_legacy_vehicles(self):
        vehicle={}
        b.schedule_vehicle_arrival(vehicle,float("inf"),now=100)
        b.schedule_vehicle_arrival(vehicle,None,now=100)
        self.assertFalse(vehicle)
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        self.assertEqual(b.expire_arrived_vehicles(self.s,100),[])
        self.s["vehicles"][ids[0]]["travel_seconds"]=10
        self.assertEqual(b.expire_arrived_vehicles(self.s,100),[])
        self.assertEqual(b.expire_arrived_vehicles(self.s,700),ids)

    def test_expiry_before_forecast_removes_traffic_from_model_input(self):
        import torch
        class ZeroModel:
            def eval(self): pass
            def __call__(self,x): return torch.zeros((1,1,2780,1))
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        b.schedule_vehicle_arrival(self.s["vehicles"][ids[0]],5,now=100)
        self.bundle.update(features=list(range(49)),mean=np.zeros((2780,49),dtype=np.float32),
                           std=np.ones((2780,49),dtype=np.float32),device="cpu",model=ZeroModel())
        with patch.object(b.time,"monotonic",return_value=401):
            b.predict_and_advance(self.bundle,self.s)
        self.assertFalse(self.s["vehicles"])
        np.testing.assert_array_equal(self.s["last_gnn_input"][-1,0,:3],[0,0,0])
        self.assertFalse(self.s["edits_since_forecast"])
        self.assertIn(ids[0],self.s["vehicle_journeys"])
        self.assertEqual(b.vehicle_journey_table(self.s).iloc[0]["Status"],"Arrived")

    def test_journey_timing_survives_reroute_and_arrival(self):
        from datetime import datetime,timedelta
        start=datetime(2026,11,30,12,30,tzinfo=b.DEMO_TIMEZONE)
        self.s["simulation_time"]=start
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        pending=b.vehicle_journey_table(self.s).iloc[0]
        self.assertEqual(pending["Start time (IST)"],"2026-11-30 12:30:00")
        self.assertIsNone(pending["Arrival time (IST)"])
        vehicle=self.s["vehicles"][ids[0]]
        b.schedule_vehicle_arrival(vehicle,12.345,100,start)
        b.invalidate_routes(self.s)
        self.assertEqual(b.vehicle_journey_table(self.s).iloc[0]["Travel time (min)"],12.345)
        b.schedule_vehicle_arrival(vehicle,15,110,start+timedelta(seconds=10))
        self.assertEqual(vehicle["journey_started_at"],start)
        self.assertEqual(vehicle["arrival_deadline_monotonic"],1000)
        detected=start+timedelta(minutes=15,seconds=1)
        self.assertEqual(b.expire_arrived_vehicles(self.s,1001,detected),ids)
        row=b.vehicle_journey_table(self.s).iloc[0]
        self.assertEqual(row["Status"],"Arrived")
        self.assertEqual(row["Start time (IST)"],"2026-11-30 12:30:00")
        self.assertEqual(row["Travel time (min)"],15)
        self.assertEqual(row["Arrival time (IST)"],"2026-11-30 12:45:00")
        self.assertTrue(b.vehicle_journey_table(b.new_scenario(self.bundle)).empty)

    def test_manual_removals_are_retained_without_fake_arrivals(self):
        ids=b.add_vehicles(self.s,self.bundle["mapping"],2)
        self.route()
        started=self.s["vehicles"][ids[0]]["journey_started_at"]
        duration=self.s["vehicles"][ids[0]]["journey_travel_minutes"]
        b.remove_vehicle(self.s,ids[0])
        b.remove_vehicles_from_road(self.s,"1")
        table=b.vehicle_journey_table(self.s)
        self.assertEqual(len(table),2)
        self.assertTrue((table["Status"]=="Removed").all())
        self.assertTrue(table["Arrival time (IST)"].isna().all())
        self.assertEqual(self.s["vehicle_journeys"][ids[0]]["started_at"],started)
        self.assertEqual(table.iloc[0]["Travel time (min)"],duration)

    def test_existing_timer_metadata_is_recovered(self):
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        vehicle=self.s["vehicles"][ids[0]]
        now=b.time.monotonic()
        vehicle.update(journey_started_monotonic=now-10,arrival_deadline_monotonic=now+20)
        row=b.vehicle_journey_table(self.s).iloc[0]
        self.assertIsNotNone(row["Start time (IST)"])
        self.assertEqual(row["Travel time (min)"],30)
        self.assertEqual(row["Status"],"Travelling")

    def test_14_point_35_is_minutes_and_expires_at_861_seconds(self):
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        vehicle=self.s["vehicles"][ids[0]]
        b.schedule_vehicle_arrival(vehicle,14.35,now=100)
        self.assertEqual(b.vehicle_journey_table(self.s).iloc[0]["Travel time (min)"],14.35)
        self.assertEqual(vehicle["journey_travel_seconds"],861)
        self.assertEqual(b.expire_arrived_vehicles(self.s,960.999),[])
        self.assertEqual(b.expire_arrived_vehicles(self.s,961),ids)

    def test_forecast_step_removes_under_15_minutes_and_wall_time_finishes_remainder(self):
        ids=b.add_vehicles(self.s,self.bundle["mapping"],2)
        b._advance_journey_clock(self.s,now=100)
        b.schedule_vehicle_arrival(self.s["vehicles"][ids[0]],14.35,now=100)
        b.schedule_vehicle_arrival(self.s["vehicles"][ids[1]],20,now=100)
        self.assertEqual(b._advance_journey_clock(self.s,now=110),1000)
        self.assertEqual(b.expire_arrived_vehicles(self.s,now=110),[ids[0]])
        self.assertEqual(b.expire_arrived_vehicles(self.s,now=409.999),[])
        self.assertEqual(b.expire_arrived_vehicles(self.s,now=410),[ids[1]])

    def test_natural_15_minutes_are_not_counted_twice(self):
        b._advance_journey_clock(self.s,now=100)
        self.assertEqual(b._advance_journey_clock(self.s,now=1000),1000)
        self.assertEqual(self.s["journey_clock_offset"],0)
        self.assertEqual(b._journey_clock(self.s,now=1010),1010)

    def test_failed_forecast_does_not_advance_journey_clock(self):
        class FailedModel:
            def eval(self):pass
            def __call__(self,x):raise RuntimeError("inference failed")
        b._advance_journey_clock(self.s,now=100)
        self.bundle.update(features=list(range(49)),mean=np.zeros((2780,49),dtype=np.float32),
                           std=np.ones((2780,49),dtype=np.float32),device="cpu",model=FailedModel())
        with patch.object(b.time,"monotonic",return_value=101):
            with self.assertRaisesRegex(RuntimeError,"inference failed"):
                b.predict_and_advance(self.bundle,self.s)
        self.assertEqual(self.s["last_forecast_journey_clock"],100)
        self.assertEqual(self.s["journey_clock_offset"],0)

    def test_first_forecast_removes_short_trip_and_notifies(self):
        import torch
        from datetime import datetime,timedelta
        clock=datetime(2026,11,30,9,0,tzinfo=b.DEMO_TIMEZONE)
        self.s["simulation_time"]=clock
        class ZeroModel:
            def eval(self):pass
            def __call__(self,x):return torch.zeros((1,1,2780,1))
        self.bundle["graph"]["u"]["v"]["0"]["travel_time"]=10
        self.bundle["graph"]["v"]["sink"]["0"]["travel_time"]=5
        self.bundle.update(features=list(range(49)),mean=np.zeros((2780,49),dtype=np.float32),
                           std=np.ones((2780,49),dtype=np.float32),device="cpu",model=ZeroModel())
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        self.assertEqual(b.vehicle_journey_table(self.s).iloc[0]["Start time (IST)"],"2026-11-30 09:00:00")
        self.assertEqual(b.vehicle_journey_table(self.s).iloc[0]["Status"],"Awaiting forecast / route")
        b.predict_and_advance(self.bundle,self.s)
        self.assertEqual(self.s["last_forecast_run"],clock)
        self.assertEqual(self.s["simulation_time"],clock+timedelta(minutes=15))
        self.assertFalse(self.s["vehicles"])
        record=self.s["vehicle_journeys"][ids[0]]
        self.assertEqual(record["started_at"],clock)
        self.assertLess(record["travel_minutes"],15)
        self.assertEqual(record["arrived_at"],clock+timedelta(minutes=record["travel_minutes"]))
        self.assertEqual(self.s["last_forecast_arrivals"],ids)
        self.assertIn("1 vehicle(s) arrived",b.forecast_completion_notice(self.s))
        self.assertFalse(self.s["routes_pending"])
        np.testing.assert_array_equal(self.s["history"][-1,0,:2],[0,0])
        b.predict_and_advance(self.bundle,self.s)
        self.assertEqual(self.s["last_forecast_run"],clock+timedelta(minutes=15))
        self.assertEqual(self.s["simulation_time"],clock+timedelta(minutes=30))
        self.assertEqual(self.s["last_forecast_arrivals"],[])
        self.assertNotIn("arrived",b.forecast_completion_notice(self.s))

    def test_existing_active_start_uses_demo_clock_anchor(self):
        from datetime import datetime,timedelta
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        vehicle=self.s["vehicles"][ids[0]]
        b.schedule_vehicle_arrival(vehicle,20,now=100)
        vehicle.pop("journey_timestamp_basis",None)
        clock=datetime(2026,11,30,9,30,tzinfo=b.DEMO_TIMEZONE)
        self.s["simulation_time"]=clock
        self.s["last_forecast_journey_clock"]=1000
        b._sync_vehicle_demo_clock(self.s,vehicle,now=1010)
        self.assertEqual(vehicle["journey_started_at"],clock-timedelta(minutes=15))
        self.s["simulation_time"]+=timedelta(minutes=15)
        self.s["last_forecast_journey_clock"]=1900
        b._sync_vehicle_demo_clock(self.s,vehicle,now=1901)
        self.assertEqual(vehicle["journey_started_at"],clock-timedelta(minutes=15))

    def test_15_minute_forecast_keeps_long_trip_and_addition_time(self):
        import torch
        from datetime import datetime,timedelta
        clock=datetime(2026,11,30,10,0,tzinfo=b.DEMO_TIMEZONE)
        self.s["simulation_time"]=clock
        class ZeroModel:
            def eval(self):pass
            def __call__(self,x):return torch.zeros((1,1,2780,1))
        self.bundle.update(features=list(range(49)),mean=np.zeros((2780,49),dtype=np.float32),
                           std=np.ones((2780,49),dtype=np.float32),device="cpu",model=ZeroModel())
        ids=b.add_vehicles(self.s,self.bundle["mapping"],1)
        with patch.object(b.time,"monotonic",return_value=130):
            b.predict_and_advance(self.bundle,self.s)
        self.assertIn(ids[0],self.s["vehicles"])
        vehicle=self.s["vehicles"][ids[0]]
        self.assertEqual(vehicle["journey_started_at"],clock)
        self.assertGreater(vehicle["journey_travel_minutes"],15)
        self.assertAlmostEqual(b._journey_clock(self.s,130)-vehicle["journey_started_monotonic"],900)
        self.assertFalse(self.s["routes_pending"])
        self.assertIn(ids[0],self.s["routes"])

    def test_short_arrival_refreshes_survivor_route_without_another_inference(self):
        import torch
        class ZeroModel:
            calls=0
            def eval(self):pass
            def __call__(self,x):
                self.calls+=1
                return torch.zeros((1,1,2780,1))
        model=ZeroModel()
        self.bundle["graph"]["u"]["v"]["0"]["travel_time"]=20
        self.bundle["graph"]["v"]["sink"]["0"]["travel_time"]=5
        self.bundle.update(features=list(range(49)),mean=np.zeros((2780,49),dtype=np.float32),
                           std=np.ones((2780,49),dtype=np.float32),device="cpu",model=model)
        ids=b.add_vehicles(self.s,self.bundle["mapping"],2)
        b.predict_and_advance(self.bundle,self.s)
        self.assertEqual(model.calls,1)
        self.assertEqual(self.s["last_forecast_arrivals"],[ids[1]])
        self.assertEqual(list(self.s["vehicles"]),[ids[0]])
        self.assertEqual(list(self.s["routes"]),[ids[0]])
        self.assertFalse(self.s["routes_pending"])
        self.assertGreater(self.s["vehicles"][ids[0]]["journey_travel_minutes"],15)
        np.testing.assert_allclose(self.s["history"][-1,0,:3],[5,2,3.2])

if __name__=="__main__":
    unittest.main()
