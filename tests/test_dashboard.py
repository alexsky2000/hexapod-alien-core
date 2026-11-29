import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import dashboard


def _trial(error, torque=50.0, terminated=False):
    return {
        "mean_abs_vx_error": error,
        "mean_abs_vy_error": error,
        "mean_abs_wz_error": error,
        "mean_torque_pct": torque,
        "terminated": terminated,
    }


class DashboardTests(unittest.TestCase):
    def test_wave_names_increment_an_existing_omni_version(self):
        self.assertEqual(
            dashboard._wave_model_names("omni_v5", 3),
            ["omni_v5", "omni_v6", "omni_v7"],
        )
        self.assertEqual(
            dashboard._wave_model_names("custom_run", 2),
            ["custom_run_v1", "custom_run_v2"],
        )

    def test_next_name_scans_folders_and_files_but_ignores_archives(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            runs_dir = Path(temporary_directory) / "runs"
            (runs_dir / "omni_v7").mkdir(parents=True)
            nested = runs_dir / "nested"
            nested.mkdir()
            (nested / "omni_v9_checkpoint.zip").touch()
            archived = runs_dir / "_archive_old"
            archived.mkdir()
            (archived / "omni_v99.zip").touch()

            with patch.object(dashboard, "RUNS_DIR", runs_dir):
                self.assertEqual(dashboard.next_omni_name(), "omni_v10")

    def test_verified_champion_falls_back_to_best_eligible_evaluated_omni(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runs_dir = root / "runs"
            best_error = runs_dir / "group" / "omni_v4.zip"
            torque_regression = runs_dir / "omni_v8.zip"
            archived = runs_dir / "_archive_old" / "omni_v99.zip"
            for model_path in (best_error, torque_regression, archived):
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model_path.touch()
            dashboard._judge_path(best_error).write_text(
                json.dumps([_trial(0.1, torque=64.9)]), encoding="utf-8"
            )
            dashboard._judge_path(torque_regression).write_text(
                json.dumps([_trial(0.01, torque=65.0)]), encoding="utf-8"
            )
            dashboard._judge_path(archived).write_text(
                json.dumps([_trial(0.001, torque=40.0)]), encoding="utf-8"
            )

            with (
                patch.object(dashboard, "ROOT", root),
                patch.object(dashboard, "RUNS_DIR", runs_dir),
                patch.object(dashboard, "BEST_MODEL_PATH", runs_dir / "best_champion.zip"),
            ):
                champion = dashboard._verified_champion()

            self.assertEqual(champion["model"], "runs/group/omni_v4.zip")
            self.assertTrue(champion["eligible"])

    def test_training_waves_resume_previous_model_and_judge_every_wave(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            log_path = runs_dir / "dashboard_live.log"
            stats_path = runs_dir / "bench_history.json"
            commands = []

            class Process:
                returncode = 0

                def wait(self):
                    return self.returncode

            def start_process(command, **_kwargs):
                commands.append(command)
                model_path = root / command[command.index("--model") + 1]
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model_path.touch()
                return Process()

            with (
                patch.object(dashboard, "ROOT", root),
                patch.object(dashboard, "RUNS_DIR", runs_dir),
                patch.object(dashboard, "LOG_PATH", log_path),
                patch.object(dashboard, "STATS_PATH", stats_path),
                patch.object(dashboard.subprocess, "Popen", side_effect=start_process),
                patch.object(dashboard, "_run_judge") as judge,
                patch.object(dashboard, "_ranked_summary"),
            ):
                dashboard._run_training_waves(2, 10000, "omni_v5", 2)

            self.assertEqual(len(commands), 2)
            self.assertNotIn("--resume", commands[0])
            self.assertEqual(
                commands[1][commands[1].index("--resume") + 1],
                str(Path("runs") / "omni_v5" / "omni_v5.zip"),
            )
            self.assertEqual(
                [call.args[0].name for call in judge.call_args_list],
                ["omni_v5.zip", "omni_v6.zip"],
            )
            self.assertEqual(dashboard.CURRENT_LABEL, "Inactif")

    def test_judge_writes_results_to_model_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_path = root / "runs" / "omni_v5" / "omni_v5.zip"
            model_path.parent.mkdir(parents=True)
            model_path.touch()
            results = [_trial(0.2)]

            class Process:
                returncode = 0

                def communicate(self):
                    return json.dumps(results), None

            with (
                patch.object(dashboard, "ROOT", root),
                patch.object(dashboard.subprocess, "Popen", return_value=Process()) as popen,
                patch.object(dashboard, "CURRENT_LABEL", "Inactif"),
            ):
                returned = dashboard._run_judge(model_path, "test evaluation")

            self.assertEqual(returned, results)
            self.assertEqual(
                json.loads(dashboard._judge_path(model_path).read_text(encoding="utf-8")),
                results,
            )
            self.assertIn("src.hexapod_core.sim.omni_judge", popen.call_args.args[0])

    def test_continuous_loop_promotes_only_improvements_and_resumes_champion(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            commands = []
            evaluated_errors = iter((0.2, 0.3))

            class Process:
                returncode = 0

                def wait(self):
                    return self.returncode

            def start_process(command, **_kwargs):
                commands.append(command)
                model_path = root / command[command.index("--model") + 1]
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model_path.touch()
                return Process()

            def evaluate(model_path, _label):
                results = [_trial(next(evaluated_errors))]
                dashboard._judge_path(model_path).write_text(
                    json.dumps(results), encoding="utf-8"
                )
                return results

            history_path = runs_dir / "continuous_history.json"
            with (
                patch.object(dashboard, "ROOT", root),
                patch.object(dashboard, "RUNS_DIR", runs_dir),
                patch.object(dashboard, "BEST_MODEL_PATH", runs_dir / "best_champion.zip"),
                patch.object(dashboard, "CYCLE_HISTORY_PATH", history_path),
                patch.object(dashboard, "LOG_PATH", runs_dir / "dashboard_live.log"),
                patch.object(dashboard, "STATS_PATH", runs_dir / "bench_history.json"),
                patch.object(dashboard.subprocess, "Popen", side_effect=start_process),
                patch.object(dashboard, "_run_judge", side_effect=evaluate),
                patch.object(dashboard, "_ranked_summary"),
            ):
                dashboard.STOP_EVENT.clear()
                dashboard._run_continuous_loop(2, 10000, 2, False)

            self.assertEqual(len(commands), 2)
            self.assertNotIn("--resume", commands[0])
            self.assertEqual(
                commands[1][commands[1].index("--resume") + 1],
                "runs/best_champion.zip",
            )
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual([entry["promoted"] for entry in history], [True, False])
            self.assertEqual(
                json.loads(dashboard._judge_path(runs_dir / "best_champion.zip").read_text(encoding="utf-8")),
                [_trial(0.2)],
            )
            self.assertIn("Pire essai: trial_1", (runs_dir / "dashboard_live.log").read_text(encoding="utf-8"))

    def test_evaluates_every_missing_sidecar_and_ranks_eligible_champion(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runs_dir = root / "runs"
            model_paths = [
                runs_dir / "wave1" / "omni_v1.zip",
                runs_dir / "wave2" / "omni_v2.zip",
                runs_dir / "older" / "omni_old.zip",
                runs_dir / "terminated" / "omni_terminated.zip",
            ]
            for model_path in model_paths:
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model_path.touch()
            existing = [_trial(0.3)]
            dashboard._judge_path(model_paths[2]).write_text(
                json.dumps(existing), encoding="utf-8"
            )
            results = {
                model_paths[0]: [_trial(0.1, torque=70.0)],
                model_paths[1]: [_trial(0.2, torque=60.0)],
                model_paths[3]: [_trial(0.05, torque=40.0, terminated=True)],
            }

            def evaluate(model_path, _label):
                dashboard._judge_path(model_path).write_text(
                    json.dumps(results[model_path]), encoding="utf-8"
                )
                return results[model_path]

            output = io.StringIO()
            with (
                patch.object(dashboard, "ROOT", root),
                patch.object(dashboard, "RUNS_DIR", runs_dir),
                patch.object(dashboard, "_run_judge", side_effect=evaluate) as judge,
            ):
                dashboard._ranked_summary(evaluate_missing=True, output=output)

            self.assertEqual(judge.call_count, 3)
            summary = output.getvalue()
            self.assertIn("omni_v1.zip", summary)
            self.assertIn("omni_v2.zip", summary)
            self.assertIn("omni_old.zip", summary)
            self.assertIn("omni_terminated.zip", summary)
            self.assertIn("Meilleur champion: runs/wave2/omni_v2.zip", summary)
            self.assertIn("couple moyen=60.00%", summary)


if __name__ == "__main__":
    unittest.main()
