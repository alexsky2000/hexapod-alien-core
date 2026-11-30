import json
import tempfile
import unittest
from pathlib import Path
from tools.export_omni_pico import _forward_29_18, export_policy_weights


class ExportOmniPicoTests(unittest.TestCase):
    def test_export_policy_weights_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "mock_policy.json"
            header = root / "omni_policy.h"
            weights = [[0.01 * ((r + c) % 7 - 3) for c in range(29)] for r in range(18)]
            bias = [0.005 * (r - 8) for r in range(18)]
            ckpt.write_text(json.dumps({"weights": weights, "bias": bias}), encoding="utf-8")

            meta = export_policy_weights(str(ckpt), str(header), residual_scale=0.14)
            self.assertEqual(meta["input_dim"], 29)
            self.assertEqual(meta["output_dim"], 18)
            self.assertAlmostEqual(meta["max_torque_pct"], 84.5)

            obs = [0.1 * ((i % 5) - 2) for i in range(29)]
            expected = _forward_29_18(obs, weights, bias, 0.14)
            exported = _forward_29_18(obs, meta["weights"], meta["bias"], meta["residual_scale"])
            for exp_v, got_v in zip(expected, exported):
                self.assertAlmostEqual(exp_v, got_v, places=6)

            c_text = header.read_text(encoding="utf-8")
            self.assertIn("POLICY_W", c_text)
            self.assertNotIn("malloc", c_text)
