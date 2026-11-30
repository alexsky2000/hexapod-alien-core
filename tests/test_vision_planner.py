import unittest
from src.hexapod_core.homelab.vision_planner import plan_homelab_command


class VisionPlannerTests(unittest.TestCase):
    def test_plan_homelab_command_bounds_velocity(self):
        self.assertEqual(plan_homelab_command([], 640, 480), (0.0, 0.0, 0.0, 1.0))
        detections = [
            {"label": "target", "confidence": 0.92, "bbox": (260, 180, 340, 300)},
            {"label": "obstacle", "confidence": 0.88, "bbox": (40, 260, 180, 440)},
        ]
        vx, vy, wz, step_scale = plan_homelab_command(detections, 640, 480, max_vx=0.35, max_wz=0.8)
        self.assertGreaterEqual(vx, 0.0)
        self.assertLessEqual(vx, 0.35)
        self.assertGreaterEqual(wz, -0.8)
        self.assertLessEqual(wz, 0.8)
        self.assertGreaterEqual(step_scale, 1.0)
