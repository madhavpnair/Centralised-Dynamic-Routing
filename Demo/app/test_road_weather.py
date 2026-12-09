"""Road weather isolation, forecast input, pending routes and UI controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
import torch

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import live_backend as b


def weather_bundle():
    graph = nx.MultiDiGraph()
    graph.add_edge("u", "v", key="0", travel_time=60)
    graph.add_edge("v", "sink", key="0", travel_time=40)
    mapping = pd.DataFrame([
        dict(road_id="1", sensor_id="a", gwn_index=7, u="u", v="v", key="0", label="Road 1"),
        dict(road_id="2", sensor_id="b", gwn_index=21, u="v", v="sink", key="0", label="Road 2"),
    ])
    history = np.zeros((12, 2780, 49), dtype=np.float32)
    history[:, :, 3:6] = [18, 55, 0]
    history[:, 21, 3:6] = [22, 65, 1]
    return dict(history=history, mapping=mapping, graph=graph, display_graph=graph,
                sink=dict(name="Destination", node="sink"), features=list(range(49)),
                mean=np.full((2780, 49), 3, dtype=np.float32),
                std=np.full((2780, 49), 2, dtype=np.float32), device="cpu")


class RecordingModel:
    def __init__(self):
        self.inputs = []

    def eval(self):
        pass

    def __call__(self, x):
        self.inputs.append(x.detach().cpu().numpy().copy())
        return torch.zeros((1, 1, 2780, 1))


class RoadWeatherTests(unittest.TestCase):
    def setUp(self):
        self.bundle = weather_bundle()
        self.s = b.new_scenario(self.bundle)
        self.road1, self.road2 = (self.bundle["mapping"].iloc[i] for i in range(2))

    def test_edit_changes_only_selected_latest_weather_and_invalidates_routes(self):
        ids = b.add_vehicles(self.s, self.bundle["mapping"].iloc[:1], 2)
        before = self.s["history"].copy()
        vehicles = deepcopy(self.s["vehicles"])
        clock = self.s["simulation_time"]
        self.s.update(routes_pending=False, routes={ids[0]: {"route": ["u", "v"]}})
        self.assertTrue(b.update_weather(self.s, self.road1, 10, 90, 12))
        expected = before.copy()
        expected[-1, 7, 3:6] = [10, 90, 12]
        np.testing.assert_array_equal(self.s["history"], expected)
        self.assertEqual(self.s["edits_since_forecast"]["weather_roads"], {"1": (10, 90, 12)})
        self.assertEqual(self.s["edits_since_forecast"]["roads"]["1"]["added"], 2)
        self.assertTrue(self.s["routes_pending"])
        self.assertEqual(self.s["routes"], {})
        self.assertEqual(self.s["simulation_time"], clock)
        for vid in ids:
            self.assertEqual(self.s["vehicles"][vid]["journey_started_at"], vehicles[vid]["journey_started_at"])
        self.assertIsNone(self.s["last_gnn_input"])
        self.assertEqual(self.s["cycle"], 0)

    def test_each_road_reaches_model_and_carries_forward_without_global_broadcast(self):
        model = RecordingModel()
        self.bundle["model"] = model
        b.update_weather(self.s, self.road1, 10, 90, 12)
        b.update_weather(self.s, self.road2, 30, 40, 0.5)
        stored = self.s["history"].copy()
        b.predict_and_advance(self.bundle, self.s)
        expected = ((stored - self.bundle["mean"]) / self.bundle["std"]).transpose(2, 1, 0)[None]
        np.testing.assert_array_equal(model.inputs[0], expected)
        np.testing.assert_array_equal(self.s["last_gnn_input"], stored)
        np.testing.assert_array_equal(self.s["history"][-1, [7, 21], 3:6], [[10, 90, 12], [30, 40, 0.5]])
        np.testing.assert_array_equal(self.s["history"][-1, 0, 3:6], [18, 55, 0])
        self.assertFalse(self.s["routes_pending"])
        self.assertEqual(self.s["edits_since_forecast"], {})
        b.predict_and_advance(self.bundle, self.s)
        self.assertEqual(len(model.inputs), 2)
        np.testing.assert_array_equal(self.s["last_gnn_input"][-2:, 7, 3:6], [[10, 90, 12]] * 2)
        np.testing.assert_array_equal(self.s["history"][-1, 21, 3:6], [30, 40, 0.5])

    def test_unchanged_weather_does_not_invalidate_ready_routes(self):
        self.s.update(routes_pending=False, routes={"saved": {"route": ["u", "v"]}})
        self.assertFalse(b.update_weather(self.s, self.road1, 18, 55, 0))
        self.assertFalse(self.s["routes_pending"])
        self.assertIn("saved", self.s["routes"])
        self.assertFalse(self.s["edits_since_forecast"])

    def test_invalid_weather_does_not_mutate_history(self):
        before = self.s["history"].copy()
        for values in [(float("nan"), 50, 0), (20, -1, 0), (20, 101, 0), (20, 50, -1)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                b.update_weather(self.s, self.road1, *values)
        np.testing.assert_array_equal(self.s["history"], before)
        self.assertEqual(self.s["weather"], {})
        self.assertEqual(self.s["edits_since_forecast"], {})

    def test_failed_forecast_retains_weather_and_pending_edits(self):
        class FailedModel:
            def eval(self):
                pass
            def __call__(self, x):
                raise RuntimeError("inference failed")
        self.bundle["model"] = FailedModel()
        b.update_weather(self.s, self.road2, 12, 95, 20)
        before = self.s["history"].copy()
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            b.predict_and_advance(self.bundle, self.s)
        np.testing.assert_array_equal(self.s["history"], before)
        self.assertTrue(self.s["routes_pending"])
        self.assertIn("2", self.s["edits_since_forecast"]["weather_roads"])


class RoadWeatherUITests(unittest.TestCase):
    def test_selector_sliders_pending_notice_forecast_and_reset(self):
        from streamlit.testing.v1 import AppTest
        from runtime_loader import refresh_demo_modules
        refresh_demo_modules(APP_DIR)
        import live_backend
        import map_component
        bundle = weather_bundle()
        model = RecordingModel()
        bundle["model"] = model
        with patch.object(live_backend, "load_demo_bundle", return_value=bundle), \
             patch.object(map_component, "map_payload", return_value={}), \
             patch.object(map_component, "render_map", return_value=None):
            at = AppTest.from_file(str(APP_DIR / "live_demo.py"), default_timeout=90).run()
            self.assertEqual(len(at.exception), 0)
            at.selectbox(key="weather_road_id").select("2").run()
            self.assertEqual(at.slider(key="road_temperature").value, 22)
            self.assertEqual(at.slider(key="road_humidity").value, 65)
            self.assertEqual(at.slider(key="road_rain").value, 1)
            before = at.session_state.scenario20["history"].copy()
            self.assertEqual(at.session_state.scenario20["edits_since_forecast"], {})
            at.slider(key="road_temperature").set_value(12).run()
            at.slider(key="road_humidity").set_value(90).run()
            at.slider(key="road_rain").set_value(8).run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(at.session_state.scenario20["routes_pending"])
            self.assertEqual(len(model.inputs), 0)
            expected = before.copy()
            expected[-1, 21, 3:6] = [12, 90, 8]
            np.testing.assert_array_equal(at.session_state.scenario20["history"], expected)
            self.assertTrue(any("Run Forecast" in toast.value for toast in at.get("toast")))
            at.selectbox(key="weather_road_id").select("1").run()
            self.assertEqual(at.slider(key="road_temperature").value, 18)
            np.testing.assert_array_equal(at.session_state.scenario20["history"], expected)
            at.selectbox(key="weather_road_id").select("2").run()
            self.assertEqual(at.slider(key="road_temperature").value, 12)
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(model.inputs), 1)
            np.testing.assert_array_equal(at.session_state.scenario20["last_gnn_input"], expected)
            self.assertFalse(at.session_state.scenario20["routes_pending"])
            self.assertFalse(at.session_state.scenario20["edits_since_forecast"])
            next(button for button in at.button if button.label == "Reset").click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(at.selectbox(key="weather_road_id").value, "1")
            self.assertEqual(at.slider(key="road_temperature").value, 18)
            self.assertEqual(at.session_state.scenario20["weather"], {})


if __name__ == "__main__":
    unittest.main()
