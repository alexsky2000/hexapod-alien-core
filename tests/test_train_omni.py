import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tools import train_omni_sanity as trainer


class FakeVecEnv:
    def __init__(self):
        self.seed_value = None
        self.closed = False

    def seed(self, seed):
        self.seed_value = seed

    def close(self):
        self.closed = True


class FakeVecNormalize:
    def __init__(self, env):
        self.env = env
        self.training = False
        self.saved_to = None
        self.closed = False

    @classmethod
    def load(cls, path, env):
        cls.loaded_from = path
        cls.instance = cls(env)
        return cls.instance

    def seed(self, seed):
        self.env.seed(seed)

    def save(self, path):
        self.saved_to = path
        Path(path).touch()

    def normalize_obs(self, observation):
        return observation

    def close(self):
        self.closed = True


def _trial(tracking_error, torque):
    return {
        "mean_abs_vx_error": tracking_error,
        "mean_abs_vy_error": tracking_error,
        "mean_abs_wz_error": tracking_error,
        "mean_torque_pct": torque,
    }


class TrainOmniTests(unittest.TestCase):
    def test_worker_and_device_auto_tuning(self):
        self.assertEqual(trainer._default_workers(16), 12)
        self.assertEqual(trainer._default_workers(8), 4)
        self.assertEqual(trainer._default_workers(32), 12)

        with patch.dict(
            sys.modules,
            {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))},
        ):
            self.assertEqual(trainer._select_device("auto"), "cuda")
        with patch.dict(
            sys.modules,
            {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))},
        ):
            self.assertEqual(trainer._select_device("auto"), "cpu")
        self.assertEqual(trainer._select_device("cpu"), "cpu")

    def test_rejects_unavailable_explicit_cuda(self):
        with patch.dict(
            sys.modules,
            {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))},
        ):
            with self.assertRaisesRegex(ValueError, "CUDA was requested"):
                trainer._select_device("cuda")

    def test_checkpoint_interval_rounds_up_for_vector_workers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "omni_v4.zip"
            with patch.object(trainer, "CheckpointCallback") as checkpoint_class:
                with patch.object(
                    trainer, "CallbackList", side_effect=lambda callbacks: callbacks
                ):
                    callbacks = trainer._build_callbacks(
                        workers=12,
                        checkpoint_every=250_000,
                        model_path=model_path,
                        total_steps=400_000,
                    )

        checkpoint_class.assert_called_once_with(
            save_freq=20_834,
            save_path=str(Path(temp_dir) / "omni_v4_checkpoints"),
            name_prefix="omni_v4",
            save_vecnormalize=True,
        )
        self.assertEqual(len(callbacks), 2)

    def test_finds_stable_baselines_checkpoint_vecnormalize_sidecar(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "omni_v4_250000_steps.zip"
            sidecar_path = Path(temp_dir) / "omni_v4_vecnormalize_250000_steps.pkl"
            checkpoint_path.touch()
            sidecar_path.touch()

            self.assertEqual(
                trainer._find_vecnormalize_path(checkpoint_path),
                sidecar_path,
            )

    def test_resume_preserves_vecnormalize_and_exports_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            resume_path = root / "omni_v3.zip"
            resume_path.touch()
            trainer._vecnormalize_path(resume_path).touch()
            output_path = root / "omni_v4.zip"
            raw_env = FakeVecEnv()
            model = Mock()
            model.num_timesteps = 20
            model.save.side_effect = lambda path: Path(f"{path}.zip").touch()
            model.learn.side_effect = lambda **kwargs: setattr(
                model, "num_timesteps", 20 + kwargs["total_timesteps"]
            )
            previous_results = [_trial(0.3, 60.0)]
            candidate_results = [_trial(0.2, 65.0)]
            checkpoint_callback = Mock()

            with (
                patch.object(trainer, "SubprocVecEnv", return_value=raw_env) as subproc,
                patch.object(trainer, "VecNormalize", FakeVecNormalize),
                patch.object(trainer, "PPO") as ppo,
                patch.object(trainer, "_select_device", return_value="cpu"),
                patch.object(
                    trainer,
                    "CheckpointCallback",
                    return_value=checkpoint_callback,
                ) as checkpoint_class,
                patch.object(
                    trainer, "CallbackList", side_effect=lambda callbacks: callbacks
                ),
                patch.object(
                    trainer,
                    "run_omni_evaluation",
                    side_effect=[previous_results, candidate_results],
                ) as evaluate,
            ):
                ppo.load.return_value = model
                result = trainer.train(
                    500,
                    12,
                    output_path,
                    resume=resume_path,
                    device="cpu",
                )

            self.assertEqual(result, output_path)
            self.assertEqual(subproc.call_args.kwargs["start_method"], "spawn")
            self.assertEqual(len(subproc.call_args.args[0]), 12)
            self.assertEqual(FakeVecNormalize.loaded_from, str(
                trainer._vecnormalize_path(resume_path)
            ))
            ppo.load.assert_called_once()
            load_args, load_kwargs = ppo.load.call_args
            self.assertEqual(load_args, (str(resume_path),))
            self.assertIs(load_kwargs["env"], FakeVecNormalize.instance)
            self.assertEqual(load_kwargs["device"], "cpu")
            self.assertEqual(load_kwargs["custom_objects"]["n_steps"], 1024)
            self.assertEqual(load_kwargs["custom_objects"]["batch_size"], 512)
            model.learn.assert_called_once()
            self.assertFalse(model.learn.call_args.kwargs["reset_num_timesteps"])
            self.assertEqual(model.learn.call_args.kwargs["total_timesteps"], 500)
            model.save.assert_called_once_with(str(output_path.with_suffix("")))
            self.assertEqual(
                FakeVecNormalize.instance.saved_to,
                str(trainer._vecnormalize_path(output_path)),
            )
            self.assertEqual(evaluate.call_count, 2)
            checkpoint_class.assert_called_once()
            self.assertTrue(FakeVecNormalize.instance.closed)

            report_path = trainer._metrics_path(output_path)
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["training"]["workers"], 12)
            self.assertEqual(report["training"]["device"], "cpu")
            self.assertEqual(report["benchmark"]["summary"]["mean_abs_tracking_error"], 0.2)
            self.assertTrue(report["promotion"]["promoted"])
            self.assertEqual(report["previous_champion"]["path"], str(resume_path))
            best_model_path = root / "omni_best.zip"
            self.assertTrue(best_model_path.is_file())
            self.assertTrue(trainer._metrics_path(best_model_path).is_file())
            self.assertTrue(trainer._vecnormalize_path(best_model_path).is_file())

    def test_promotion_requires_improvement_and_torque_at_or_below_65_percent(self):
        previous = {
            "mean_abs_tracking_error": 0.3,
            "max_trial_mean_torque_pct": 62.0,
        }
        improved_at_limit = {
            "mean_abs_tracking_error": 0.2,
            "max_trial_mean_torque_pct": 65.0,
        }
        promoted, _ = trainer._promotion_result(improved_at_limit, previous)
        self.assertTrue(promoted)

        too_much_torque = dict(improved_at_limit, max_trial_mean_torque_pct=65.01)
        promoted, reason = trainer._promotion_result(too_much_torque, previous)
        self.assertFalse(promoted)
        self.assertIn("65%", reason)

        no_improvement = dict(improved_at_limit, mean_abs_tracking_error=0.3)
        promoted, _ = trainer._promotion_result(no_improvement, previous)
        self.assertFalse(promoted)

    def test_cli_forwards_resume_and_checkpoint_options(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            resume_path = Path(temp_dir) / "omni_v3.zip"
            output_path = Path(temp_dir) / "omni_v4.zip"
            with patch.object(trainer, "train", return_value=output_path) as train:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = trainer.main([
                        "--steps", "600",
                        "--workers", "10",
                        "--model", str(output_path),
                        "--resume", str(resume_path),
                        "--device", "cpu",
                        "--checkpoint-every", "1000",
                    ])

        self.assertEqual(result, 0)
        train.assert_called_once_with(
            600,
            10,
            output_path,
            resume=resume_path,
            device="cpu",
            checkpoint_every=1000,
        )


if __name__ == "__main__":
    unittest.main()
