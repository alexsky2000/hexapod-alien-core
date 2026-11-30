import unittest
from tools.track_benchmark import point_to_segment_distance, project_world_to_camera, run_circuit_benchmark


class TrackBenchmarkTests(unittest.TestCase):
    def test_point_to_segment_and_camera_fov(self):
        self.assertAlmostEqual(point_to_segment_distance(0.5, 0.3, 0.0, 0.0, 1.0, 0.0), 0.3)
        visible = project_world_to_camera((0.0, 0.0), 0.0, [{"x": 1.0, "y": 0.1, "label": "target"}], fov_deg=70.0)
        hidden = project_world_to_camera((0.0, 0.0), 0.0, [{"x": 0.2, "y": 1.0, "label": "target"}], fov_deg=70.0)
        self.assertEqual(len(visible), 1)
        self.assertEqual(len(hidden), 0)

    def test_run_circuit_benchmark_sim_to_real_pipeline(self):
        report = run_circuit_benchmark(model_path=None, steps=35, packet_drop_rate=1.0)
        self.assertFalse(report["disqualified"])
        self.assertGreater(report["watchdog_triggers"], 0)
        self.assertLessEqual(report["mean_torque_pct"], 84.5)
