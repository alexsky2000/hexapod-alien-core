from contextlib import redirect_stderr
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools import ai_router, auto_fix
from tools.autonomous_loop import RoadmapRunner, _today


class AutonomousLoopTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.target = self.root / "src" / "sample.py"
        self.target.parent.mkdir()
        self.original = "def run():\n    return 0\n"
        self.target.write_text(self.original, encoding="utf-8")
        self.roadmap_path = self.root / "ROADMAP.json"
        self._write_roadmap([self._step("first")])

    def tearDown(self):
        self.temporary.cleanup()

    def _write_roadmap(self, steps):
        import json
        payload = {
            "project": "hexapod-alien-core",
            "provider_policy": {"daily_call_limits": {"standard": 100, "low_rpd": 10}},
            "steps": steps,
        }
        self.roadmap_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _ok_command(*args, **kwargs):
        import subprocess
        return subprocess.CompletedProcess(args=args[0] if args else [], returncode=0, stdout="OK", stderr="")

    @staticmethod
    def _valid_candidate(*args, **kwargs):
        return {"passed": True, "reason": "OK"}

    @staticmethod
    def _selector(step, category, task, difficulty, exclude_provider=None, forced_provider=None):
        import os
        if forced_provider:
            return (forced_provider, "test-model")
        if category == "physics" and exclude_provider != "deepseek" and os.environ.get("DEEPSEEK_API_KEY"):
            return ("deepseek", "deepseek-reasoner")
        for p, env_k in (("groq", "GROQ_API_KEY"), ("mistral", "MISTRAL_API_KEY"), ("deepseek", "DEEPSEEK_API_KEY"), ("gemini", "GEMINI_API_KEY")):
            if p != exclude_provider and os.environ.get(env_k):
                return (p, "test-model")
        return None

    def _step(self, step_id, status="pending", **extra):
        # Handle terminal statuses
        if status == "done":
            step = {
                "id": step_id,
                "title": "Testing " + step_id,
                "category": "code",
                "difficulty": 2,
                "target_file": "src/sample.py",
                "target_function": "run",
                "task": "Make a small deterministic code change.",
                "verify_cmd": [
                    "python", "-m", "unittest", "tests.test_autonomous_loop", "-v"
                ],
                "max_tokens_budget": 10000,
                "status": "done",
                "tokens_spent": 0,
                "winning_provider": None,
                "audit_provider": None,
                "notes": "",
            }
            step.update(extra)
            return step

        step = {
            "id": step_id,
            "title": "Testing " + step_id,
            "category": "code",
            "difficulty": 2,
            "target_file": "src/sample.py",
            "target_function": "run",
            "task": "Make a small deterministic code change.",
            "verify_cmd": [
                "python", "-m", "unittest", "tests.test_autonomous_loop", "-v"
            ],
            "max_tokens_budget": 10000,
            "status": status,
            "tokens_spent": 0,
            "winning_provider": None,
            "audit_provider": None,
            "notes": "",
        }
        step.update(extra)
        return step

    @staticmethod
    def _patch(old_value, new_value):
        return (
            "<<<<<<< SEARCH\n"
            "def run():\n    return {}\n"
            "=======\n"
            "def run():\n    return {}\n"
            ">>>>>>> REPLACE"
        ).format(old_value, new_value)

    def _runner(self, request_fn, **kwargs):
        return RoadmapRunner(
            root=self.root,
            roadmap_path=self.roadmap_path,
            request_fn=request_fn,
            command_runner=kwargs.pop("command_runner", self._ok_command),
            validator=kwargs.pop("validator", self._valid_candidate),
            model_selector=kwargs.pop("model_selector", self._selector),
            **kwargs,
        )

    @mock.patch.dict(
        "os.environ",
        {
            "GROQ_API_KEY": "test-groq",
            "MISTRAL_API_KEY": "test-mistral",
            "DEEPSEEK_API_KEY": "test-deepseek",
            "GEMINI_API_KEY": "test-gemini",
        },
    )
    def test_handoff_transfers_once_without_penalizing_first_provider(self):
        answers = [
            "HANDOFF:physics",
            self._patch(0, 1),
            "APPROVE",
        ]
        requests = []

        def fake_request(url, payload, headers, timeout):
            requests.append(url)
            return {
                "choices": [{"message": {"content": answers.pop(0)}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            }

        runner = self._runner(fake_request)
        try:
            self.assertEqual(runner.run(step_id="first"), "done")
            roadmap = json.loads(self.roadmap_path.read_text(encoding="utf-8"))
            self.assertEqual(len(requests), 3)
            self.assertEqual(roadmap["steps"][0]["winning_provider"], "deepseek")
            board = json.loads(
                (self.root / "runs" / "ai_leaderboard.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("groq", board)
            self.assertEqual(roadmap["steps"][0]["status"], "done")
        finally:
            runner.close()

    @mock.patch.dict(
        "os.environ",
        {"GROQ_API_KEY": "test-groq", "MISTRAL_API_KEY": "test-mistral"},
    )
    def test_explicit_omni_judge_unlock_reaches_validator_and_patch_application(self):
        target = self.root / "src" / "omni_judge.py"
        target.write_text(
            "def evaluate():\n    return 0\n", encoding="utf-8"
        )
        step = self._step(
            "unlocked-omni-judge",
            category="architecture",
            difficulty=7,
            target_file="src/omni_judge.py",
            target_function="evaluate",
            unlock=True,
        )
        self._write_roadmap([step])
        answers = [
            (
                "<<<<<<< SEARCH\n"
                "def evaluate():\n    return 0\n"
                "=======\n"
                "def evaluate():\n    return 1\n"
                ">>>>>>> REPLACE"
            ),
            "APPROVE",
        ]
        unlock_flags = []
        request_payloads = []

        def fake_request(url, payload, headers, timeout):
            request_payloads.append(payload)
            return {
                "choices": [{"message": {"content": answers.pop(0)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        def validator(*args):
            unlock_flags.append(args[-1])
            return self._valid_candidate(*args)

        def selector(step, category, task, difficulty, exclude_provider, forced_provider):
            if forced_provider:
                return forced_provider, "test-model"
            return (
                ("mistral", "test-model")
                if category == "review"
                else ("groq", "test-model")
            )

        runner = self._runner(
            fake_request, validator=validator, model_selector=selector
        )
        try:
            self.assertEqual(runner.run(run_all=True), "done")
            self.assertEqual(unlock_flags, [True])
            self.assertEqual(len(request_payloads), 2)
            self.assertEqual(request_payloads[0]["max_tokens"], 4096)
            self.assertEqual(
                request_payloads[0]["messages"][0]["content"],
                ai_router.ROADMAP_PATCH_SYSTEM_INSTRUCTION,
            )
            self.assertEqual(
                request_payloads[1]["messages"][0]["content"],
                ai_router.AUDIT_SYSTEM_INSTRUCTION,
            )
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                "def evaluate():\n    return 1\n",
            )
        finally:
            runner.close()

    @mock.patch.dict(
        "os.environ",
        {"GROQ_API_KEY": "test-groq", "MISTRAL_API_KEY": "test-mistral"},
    )
    def test_bad_audit_improvement_is_rolled_back(self):
        audit_patch = self._patch(1, 99)
        answers = [self._patch(0, 1), "IMPROVEMENT\n" + audit_patch]
        verify_results = [
            SimpleNamespace(returncode=0, stdout="ok", stderr=""),
            SimpleNamespace(returncode=1, stdout="", stderr="bad improvement"),
        ]

        def fake_request(url, payload, headers, timeout):
            return {
                "choices": [{"message": {"content": answers.pop(0)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        def command_runner(*args, **kwargs):
            return verify_results.pop(0)

        runner = self._runner(fake_request, command_runner=command_runner)
        try:
            self.assertEqual(runner.run(step_id="first"), "done")
            self.assertEqual(
                self.target.read_text(encoding="utf-8"),
                "def run():\n    return 1\n",
            )
            saved = json.loads(self.roadmap_path.read_text(encoding="utf-8"))
            self.assertIn("rolled back improvement", saved["steps"][0]["notes"])
        finally:
            runner.close()

    @mock.patch.dict("os.environ", {"GROQ_API_KEY": "test-groq"})
    def test_token_budget_stops_before_provider_call(self):
        calls = []

        def fake_request(*args, **kwargs):
            calls.append(args)
            return {"choices": [{"message": {"content": "unused"}}]}

        runner = self._runner(fake_request, max_tokens=10)
        diagnostic = StringIO()
        try:
            with redirect_stderr(diagnostic):
                self.assertEqual(runner.run(step_id="first"), "budget")
            self.assertEqual(calls, [])
            self.assertIn("remaining step budget", diagnostic.getvalue())
            saved = json.loads(self.roadmap_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["steps"][0]["status"], "in_progress")
            self.assertEqual(saved["steps"][0]["tokens_spent"], 0)
        finally:
            runner.close()

    @mock.patch.dict(
        "os.environ",
        {
            "GROQ_API_KEY": "test-groq",
            "MISTRAL_API_KEY": "test-mistral",
            "DEEPSEEK_API_KEY": "test-deepseek",
            "GEMINI_API_KEY": "test-gemini",
            "OPENROUTER_API_KEY": "test-openrouter",
        },
    )
    def test_run_all_resumes_pending_and_reports_daily_provider_limit(self):
        candidates = ai_router._provider_candidates(2, "code")
        roadmap = json.loads(self.roadmap_path.read_text(encoding="utf-8"))
        roadmap["provider_policy"]["daily_call_limits"]["standard"] = 1
        roadmap["daily_provider_calls"] = {
            _today(): {"{}/{}".format(provider, model): 1 for provider, model in candidates}
        }
        roadmap["steps"][0]["status"] = "pending"
        self.roadmap_path.write_text(json.dumps(roadmap), encoding="utf-8")
        requests = []

        def fake_request(*args, **kwargs):
            requests.append(args)
            return {"choices": [{"message": {"content": "unused"}}]}

        runner = self._runner(fake_request, model_selector=None)
        diagnostic = StringIO()
        try:
            with redirect_stderr(diagnostic):
                self.assertEqual(runner.run(run_all=True), "paused")
            self.assertEqual(requests, [])
            self.assertIn("daily standard limit reached", diagnostic.getvalue())
            self.assertIn("groq/openai/gpt-oss-120b", diagnostic.getvalue())
            self.assertIn("(1/1)", diagnostic.getvalue())
            saved = json.loads(self.roadmap_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["steps"][0]["status"], "in_progress")
        finally:
            runner.close()

    def test_physics_runtime_repair_uses_hard_difficulty(self):
        traceback = 'File "{}", line 2, in run'.format(self.target)
        received = []

        def repair_attempt(path, function_name, task, difficulty, attempt):
            received.append((path, function_name, difficulty, attempt))
            return "deepseek", "repaired"

        provider, reason = auto_fix.repair_runtime_error(
            traceback,
            repair_attempt,
            root=self.root,
            category="physics",
            fallback_target="src/sample.py",
            fallback_function="run",
        )
        self.assertEqual(provider, "deepseek")
        self.assertEqual(reason, "repaired")
        self.assertEqual(received, [(str(Path("src") / "sample.py"), "run", 8, 1)])

    @mock.patch.dict(
        "os.environ",
        {"GROQ_API_KEY": "test-groq", "MISTRAL_API_KEY": "test-mistral"},
    )
    def test_checkpoint_resumption_skips_done_step_and_resumes_audit(self):
        current = self._patch(0, 1)
        self.target.write_text("def run():\n    return 1\n", encoding="utf-8")
        done = self._step("already-done", status="done")
        checkpoint = self._step(
            "resume-audit",
            status="in_progress",
            checkpoint_phase="audit",
            checkpoint_diff=current,
            winning_provider="groq",
            elo_recorded_provider="groq",
        )
        self._write_roadmap([done, checkpoint])
        prompts = []

        def fake_request(url, payload, headers, timeout):
            prompt = payload["messages"][-1]["content"] if "messages" in payload else payload["contents"][0]["parts"][0]["text"]
            prompts.append(prompt)
            if len(prompts) == 1:
                raise OSError("temporary provider failure")
            return {
                "choices": [{"message": {"content": "APPROVE"}}],
                "candidates": [{"content": {"parts": [{"text": "APPROVE"}]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }

        runner = self._runner(fake_request)
        try:
            diagnostic = StringIO()
            with redirect_stderr(diagnostic):
                self.assertEqual(runner.run(run_all=True), "paused")
            self.assertIn("Provider request failed (OSError)", diagnostic.getvalue())
            interrupted = json.loads(
                self.roadmap_path.read_text(encoding="utf-8")
            )
            self.assertEqual(interrupted["steps"][1]["status"], "in_progress")
            cd_file = self.root / ".router_cooldown.json"
            if cd_file.exists():
                cd_file.unlink()
            self.assertEqual(runner.run(run_all=True), "done")
            saved = json.loads(self.roadmap_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["steps"][0]["status"], "done")
            self.assertEqual(saved["steps"][1]["status"], "done")
            self.assertEqual(len(prompts), 2)
            self.assertIn("Audit only this compact function diff", prompts[0])
        finally:
            runner.close()


if __name__ == "__main__":
    unittest.main()
