import json
import tempfile
import time
import unittest
import urllib.error
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

from tools.ai_router import (
    AIRouter, InvalidPatchResponse, PATCH_MAX_TOKENS, PATCH_SYSTEM_INSTRUCTION,
    RouterError, _chat_payload, _domain, _extract_response, _provider_candidates,
    _USAGE_STATS, check_api_keys, format_usage_summary, score_difficulty,
)
from tools.smart_agent import (
    PatchError, apply_function_patch, parse_exact_patch, validate_candidate,
)
from tools import auto_fix, smart_agent


class AIRouterTests(unittest.TestCase):
    def test_patch_parser_accepts_fenced_exact_blocks_and_full_functions(self):
        exact_patch = (
            "The requested edit:\n```diff\n"
            "<<<<<<< SEARCH\nold = 1\n=======\nnew = 2\n>>>>>>> REPLACE\n"
            "```\nDone."
        )
        self.assertEqual(parse_exact_patch(exact_patch), ("old = 1", "new = 2"))
        full_function = (
            "Here is the replacement:\n```python\n"
            "def answer():\n    return 42\n```\n"
        )
        self.assertEqual(
            parse_exact_patch(full_function),
            ("__FULL_FUNCTION__", "def answer():\n    return 42"),
        )

    def test_patch_parser_extracts_requested_function_from_surrounding_prose(self):
        response = (
            "The helper below is unrelated.\n"
            "```python\n"
            "def helper():\n    return 0\n\n"
            "def answer(value=1):\n    return value\n"
            "```\nThe requested function is complete."
        )
        self.assertEqual(
            parse_exact_patch(response, target_name="answer"),
            ("__FULL_FUNCTION__", "def answer(value=1):\n    return value"),
        )

    def test_full_function_patch_replaces_only_the_requested_function(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "sample.py"
            target.write_text(
                "def before():\n    return 0\n\n"
                "def answer():\n    return 1\n\n"
                "def after():\n    return 2\n",
                encoding="utf-8",
            )
            result = apply_function_patch(
                temporary,
                "sample.py",
                "answer",
                "```python\ndef answer():\n    return 42\n```",
            )
            self.assertEqual(
                result.read_text(encoding="utf-8"),
                "def before():\n    return 0\n\n"
                "def answer():\n    return 42\n\n"
                "def after():\n    return 2\n",
            )

    def test_apply_and_validate_support_indented_class_methods(self):
        original = (
            "class DummyEnv:\n"
            "    def reset(self):\n"
            "        return 0\n\n"
            "    def step(self, action):\n"
            "        return action\n"
        )
        patches = (
            (
                "```python\n"
                "    def reset(self):\n"
                "        return 1\n"
                "```",
                1,
            ),
            (
                "Chatter before the patch\n"
                "<<<<<<< SEARCH\n"
                "def reset(self):\n"
                "    return 0\n"
                "=======\n"
                "def reset(self):\n"
                "    return 2\n"
                ">>>>>>> REPLACE\n",
                2,
            ),
            (
                "    def reset(self):\n"
                "        return 3\n",
                3,
            ),
        )
        for patch, expected in patches:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                target = root / "src" / "sample.py"
                target.parent.mkdir()
                target.write_text(original, encoding="utf-8")
                apply_function_patch(root, "src/sample.py", "reset", patch)
                changed = target.read_text(encoding="utf-8")
                self.assertIn(
                    "    def reset(self):\n        return {}\n".format(expected),
                    changed,
                )
                self.assertIn("    def step(self, action):\n        return action\n", changed)

                target.write_text(original, encoding="utf-8")
                with mock.patch(
                    "tools.smart_agent._run_validation", return_value=(True, "valid")
                ):
                    result = validate_candidate(root, "src/sample.py", "reset", patch)
                self.assertTrue(result["passed"])

    def test_exact_patch_preserves_windows_line_endings(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "sample.py"
            target.write_bytes(b"def answer():\r\n    return 1\r\n")
            patch = "\r\n".join((
                "<<<<<<< SEARCH",
                "def answer():",
                "    return 1",
                "=======",
                "def answer():",
                "    return 2",
                ">>>>>>> REPLACE",
            ))
            apply_function_patch(temporary, "sample.py", "answer", patch)
            self.assertEqual(
                target.read_bytes(),
                b"def answer():\r\n    return 2\r\n",
            )

    def test_reasoning_response_is_used_when_content_is_empty(self):
        for field in ("reasoning", "reasoning_content"):
            with self.subTest(field=field):
                response = {"choices": [{"message": {"content": None, field: " thinking "}}]}
                self.assertEqual(_extract_response("openrouter", response), "thinking")
        with self.assertRaisesRegex(RouterError, "did not contain a text answer"):
            _extract_response("deepseek", {"choices": [{"message": {"content": ""}}]})

    def test_successful_request_records_usage_tokens(self):
        _USAGE_STATS.clear()
        try:
            def fake_request(url, payload, headers, timeout):
                return {
                    "choices": [{"message": {"content": "answer"}}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 7},
                }

            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                with mock.patch.dict("os.environ", {"GROQ_API_KEY": "test-groq"}):
                    router = AIRouter(
                        cache_path=root / "cache.json",
                        cooldown_path=root / "cooldowns.json",
                        request_fn=fake_request,
                    )
                    self.assertEqual(router.ask("prompt", "context", 1), "answer")
            self.assertEqual(
                _USAGE_STATS[("groq", "llama-3.3-70b-versatile")],
                {
                    "calls": 1,
                    "prompt_tokens": 13,
                    "completion_tokens": 7,
                    "total_tokens": 20,
                },
            )
            summary = format_usage_summary()
            self.assertIn("13", summary)
            self.assertIn("7", summary)
            self.assertIn("20", summary)
        finally:
            _USAGE_STATS.clear()

    def test_patch_generation_uses_strict_instruction_and_4096_token_limit(self):
        requests = []

        def fake_request(url, payload, headers, timeout):
            requests.append(payload)
            return {"choices": [{"message": {"content": "patch"}}]}

        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(
            "os.environ", {"GROQ_API_KEY": "test-groq"}
        ):
            router = AIRouter(
                cache_path=Path(temporary) / "cache.json",
                cooldown_path=Path(temporary) / "cooldowns.json",
                request_fn=fake_request,
            )
            self.assertEqual(
                router.ask(
                    "patch prompt",
                    "patch context",
                    difficulty=1,
                    preferred_provider="groq",
                    system_instruction=PATCH_SYSTEM_INSTRUCTION,
                    max_tokens=PATCH_MAX_TOKENS,
                ),
                "patch",
            )

        payload = requests[0]
        self.assertEqual(payload["max_tokens"], 4096)
        self.assertEqual(payload["messages"][0], {
            "role": "system",
            "content": PATCH_SYSTEM_INSTRUCTION,
        })
        self.assertEqual(payload["messages"][1]["content"], "patch prompt")
        gemini_payload = _chat_payload(
            "gemini",
            "gemini-3.5-flash-lite",
            "patch prompt",
            PATCH_SYSTEM_INSTRUCTION,
            PATCH_MAX_TOKENS,
        )
        self.assertEqual(gemini_payload["generationConfig"]["maxOutputTokens"], 4096)
        self.assertEqual(
            gemini_payload["systemInstruction"]["parts"][0]["text"],
            PATCH_SYSTEM_INSTRUCTION,
        )

    def test_openrouter_excludes_reasoning_and_falls_back_on_prose(self):
        requests = []
        patch = (
            "<<<<<<< SEARCH\n"
            "def answer():\n    return 0\n"
            "=======\n"
            "def answer():\n    return 1\n"
            ">>>>>>> REPLACE"
        )

        def fake_request(url, payload, headers, timeout):
            requests.append((url, payload))
            if "openrouter.ai" in url:
                return {"choices": [{"message": {
                    "content": "Here's a thinking process, followed by no code."
                }}]}
            return {"candidates": [{"content": {"parts": [{"text": patch}]}}]}

        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(
            "os.environ",
            {"OPENROUTER_API_KEY": "test-openrouter", "GEMINI_API_KEY": "test-gemini"},
        ):
            router = AIRouter(
                cache_path=Path(temporary) / "cache.json",
                cooldown_path=Path(temporary) / "cooldowns.json",
                request_fn=fake_request,
            )
            answer = router.ask(
                "patch prompt",
                difficulty=5,
                candidate_override=[
                    ("openrouter", "openrouter/free"),
                    ("gemini", "gemini-3.5-flash-lite"),
                ],
                expected_patch_target="answer",
            )

        self.assertEqual(answer, patch)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0][1]["reasoning"], {"exclude": True})
        self.assertIn("openrouter.ai", requests[0][0])
        self.assertIn("generativelanguage.googleapis.com", requests[1][0])

    def test_patch_request_reports_invalid_response_when_no_provider_can_fallback(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(
            "os.environ", {"OPENROUTER_API_KEY": "test-openrouter"}
        ):
            def fake_request(url, payload, headers, timeout):
                return {
                    "choices": [{"message": {"content": (
                        "<<<<<<< SEARCH\n"
                        "def answer():\n    return 0\n"
                        "=======\n"
                        "def unrelated():\n    return 1\n"
                        ">>>>>>> REPLACE"
                    )}}]
                }

            router = AIRouter(
                cache_path=Path(temporary) / "cache.json",
                cooldown_path=Path(temporary) / "cooldowns.json",
                request_fn=fake_request,
            )
            with self.assertRaises(InvalidPatchResponse):
                router.ask(
                    "patch prompt",
                    candidate_override=[("openrouter", "openrouter/free")],
                    expected_patch_target="answer",
                )

    def test_smart_agent_propose_passes_patch_generation_options(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "sample.py"
            target.write_text("def answer():\n    return 0\n", encoding="utf-8")
            patch = (
                "<<<<<<< SEARCH\n"
                "def answer():\n    return 0\n"
                "=======\n"
                "def answer():\n    return 1\n"
                ">>>>>>> REPLACE"
            )
            router = mock.Mock()
            router.ask.return_value = patch
            with mock.patch.object(smart_agent, "AIRouter", return_value=router), mock.patch.object(
                smart_agent, "_provider_choices", return_value=[("groq", "test-model")]
            ), mock.patch.object(
                smart_agent, "validate_candidate",
                return_value={"passed": True, "reason": "valid", "change_size": 1},
            ), mock.patch.object(smart_agent, "apply_function_patch"), mock.patch.object(
                smart_agent, "_lesson_lines", return_value=[]
            ):
                result = smart_agent.propose(
                    "replace answer", "sample.py", "answer",
                    root=root, difficulty_override=1,
                )
            self.assertTrue(result["passed"])
            self.assertEqual(
                router.ask.call_args.kwargs["system_instruction"],
                PATCH_SYSTEM_INSTRUCTION,
            )
            self.assertEqual(
                router.ask.call_args.kwargs["max_tokens"],
                PATCH_MAX_TOKENS,
            )

    def test_omni_judge_is_unlockable_but_core_files_remain_frozen(self):
        patch = (
            "<<<<<<< SEARCH\n"
            "def run():\n    return 0\n"
            "=======\n"
            "def run():\n    return 1\n"
            ">>>>>>> REPLACE"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            omni = root / "omni_judge.py"
            omni.write_text("def run():\n    return 0\n", encoding="utf-8")
            apply_function_patch(root, "omni_judge.py", "run", patch, unlock=True)
            self.assertIn("return 1", omni.read_text(encoding="utf-8"))
            for name in ("pico_champion.py", "official_judge.py"):
                with self.subTest(name=name):
                    target = root / name
                    target.write_text("def run():\n    return 0\n", encoding="utf-8")
                    with self.assertRaisesRegex(PatchError, "permanently frozen"):
                        apply_function_patch(root, name, "run", patch, unlock=True)

    def test_all_api_key_checks_include_user_agent(self):
        headers_seen = []

        def fake_request(url, payload, headers, timeout):
            headers_seen.append(headers)
            return {}

        keys = {
            "GROQ_API_KEY": "groq",
            "MISTRAL_API_KEY": "mistral",
            "DEEPSEEK_API_KEY": "deepseek",
            "GEMINI_API_KEY": "gemini",
            "OPENAI_API_KEY": "openai",
            "OPENROUTER_API_KEY": "openrouter",
        }
        with mock.patch.dict("os.environ", keys, clear=True):
            check_api_keys(request_fn=fake_request, max_calls=6)
        self.assertEqual(len(headers_seen), 6)
        self.assertTrue(all(header.get("User-Agent") == "Mozilla/5.0" for header in headers_seen))

    def test_authentication_errors_cool_down_key_for_24_hours(self):
        with tempfile.TemporaryDirectory() as temporary:
            for status in (401, 402):
                with self.subTest(status=status):
                    root = Path(temporary)
                    cooldown_file = root / "cooldowns-{}.json".format(status)
                    calls = []

                    def fake_request(url, payload, headers, timeout):
                        calls.append(url)
                        if "groq.com" in url:
                            raise urllib.error.HTTPError(url, status, "unauthorized", {}, None)
                        return {"choices": [{"message": {"content": "fallback"}}]}

                    with mock.patch.dict(
                        "os.environ",
                        {"GROQ_API_KEY": "test-groq", "MISTRAL_API_KEY": "test-mistral"},
                        clear=True,
                    ):
                        router = AIRouter(
                            cache_path=root / "cache-{}.json".format(status),
                            cooldown_path=cooldown_file,
                            request_fn=fake_request,
                        )
                        self.assertEqual(router.ask("first", difficulty=2), "fallback")
                        cooldown = json.loads(cooldown_file.read_text(encoding="utf-8"))["groq"]
                        self.assertGreater(cooldown, time.time() + 23 * 60 * 60)
                        self.assertEqual(router.ask("second", difficulty=2), "fallback")
                    self.assertEqual(sum("groq.com" in url for url in calls), 1)

    def test_mujoco_hard_tasks_route_to_reasoning_model(self):
        self.assertEqual(_domain("MuJoCo physics runtime failure"), "physics")
        self.assertEqual(_provider_candidates(2, "code")[0], ("groq", "llama-3.3-70b-versatile"))
        self.assertEqual(
            _provider_candidates(9, "physics")[0],
            ("deepseek", "deepseek-reasoner"),
        )

    def test_auto_fix_strips_separator_and_passes_scored_difficulty(self):
        with mock.patch("sys.argv", ["auto_fix.py", "--retries", "2", "--", "python", "run.py"]):
            with mock.patch(
                "tools.auto_fix.subprocess.run",
                side_effect=[
                    SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr="Traceback: MuJoCo physics solver failure",
                    ),
                    SimpleNamespace(returncode=0, stdout="", stderr=""),
                    SimpleNamespace(returncode=0, stdout="done", stderr=""),
                ],
            ) as run, mock.patch.object(
                auto_fix, "extract_target_from_traceback", return_value=("src/main.py", "run", 3)
            ), mock.patch.object(auto_fix, "score_difficulty", return_value=6) as score:
                self.assertEqual(auto_fix.main(), 0)
        self.assertEqual(run.call_args_list[0].args[0], ["python", "run.py"])
        repair_command = run.call_args_list[1].args[0]
        self.assertEqual(repair_command[repair_command.index("--difficulty") + 1], "8")
        score.assert_called_once()

    def test_auto_fix_keeps_easy_errors_on_fast_difficulty(self):
        with mock.patch("sys.argv", ["auto_fix.py", "--retries", "2", "--", "python", "run.py"]):
            with mock.patch(
                "tools.auto_fix.subprocess.run",
                side_effect=[
                    SimpleNamespace(returncode=1, stdout="", stderr="Traceback: simple failure"),
                    SimpleNamespace(returncode=0, stdout="", stderr=""),
                    SimpleNamespace(returncode=0, stdout="done", stderr=""),
                ],
            ) as run, mock.patch.object(
                auto_fix, "extract_target_from_traceback", return_value=("src/main.py", "run", 3)
            ), mock.patch.object(auto_fix, "score_difficulty", return_value=2):
                self.assertEqual(auto_fix.main(), 0)
        repair_command = run.call_args_list[1].args[0]
        self.assertEqual(repair_command[repair_command.index("--difficulty") + 1], "2")

    def test_difficulty_uses_ast_risk_and_failure_signals(self):
        with tempfile.TemporaryDirectory() as temporary:
            simple = Path(temporary) / "simple.py"
            complex_file = Path(temporary) / "complex.py"
            simple.write_text("def run():\n    return 1\n", encoding="utf-8")
            complex_file.write_text(
                "def run(value):\n"
                "    if value and value > 0:\n"
                "        for item in range(value):\n"
                "            while item:\n"
                "                item -= 1\n"
                "    return value\n",
                encoding="utf-8",
            )
            easy = score_difficulty([simple], "small helper")
            hard = score_difficulty(
                [simple, complex_file], "mujoco quaternion reward CPG",
                failure_counts={str(simple): 2, str(complex_file): 2},
            )
        self.assertEqual(easy, 1)
        self.assertGreaterEqual(hard, 8)
        self.assertLessEqual(hard, 10)

    def test_micro_classifier_runs_only_for_borderline_difficulty(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for index in range(4):
                path = Path(temporary) / "module_{}.py".format(index)
                path.write_text("def run():\n    return 1\n", encoding="utf-8")
                paths.append(path)
            router = AIRouter(
                cache_path=Path(temporary) / "cache.json",
                cooldown_path=Path(temporary) / "cooldowns.json",
                leaderboard_path=Path(temporary) / "leaderboard.json",
            )
            with mock.patch.object(router, "ask", return_value="HARD") as ask:
                self.assertEqual(router.analyze(paths, "routine"), 6)
            ask.assert_called_once()

            easy = paths[:1]
            with mock.patch.object(router, "ask") as ask:
                self.assertEqual(router.analyze(easy, "routine"), 1)
            ask.assert_not_called()

    def test_identical_prompt_and_context_use_the_response_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            calls = []

            def fake_request(url, payload, headers, timeout):
                calls.append(payload["model"])
                return {"choices": [{"message": {"content": "cached answer"}}]}

            with mock.patch.dict("os.environ", {"GROQ_API_KEY": "test-groq"}):
                router = AIRouter(
                    cache_path=Path(temporary) / "cache.json",
                    cooldown_path=Path(temporary) / "cooldowns.json",
                    leaderboard_path=Path(temporary) / "leaderboard.json",
                    request_fn=fake_request,
                )
                self.assertEqual(router.ask("prompt", "context", 1), "cached answer")
                self.assertEqual(router.ask("prompt", "context", 1), "cached answer")
            self.assertEqual(len(calls), 1)

    def test_failed_hard_task_has_zero_elo_penalty_unless_peer_solved(self):
        with tempfile.TemporaryDirectory() as temporary:
            board = Path(temporary) / "leaderboard.json"
            router = AIRouter(
                leaderboard_path=board,
                cache_path=Path(temporary) / "cache.json",
                cooldown_path=Path(temporary) / "cooldowns.json",
            )
            baseline = router.record_result("deepseek", 8, False)
            penalized = router.record_result("gemini", 8, False, another_ai_solved=True)
            self.assertEqual(baseline, 1000)
            self.assertEqual(penalized, 999.5)
            self.assertEqual(json.loads(board.read_text(encoding="utf-8"))["deepseek"]["losses"], 1)

    def test_rate_limited_provider_is_cooled_down_and_router_falls_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def fake_request(url, payload, headers, timeout):
                if "groq.com" in url:
                    raise urllib.error.HTTPError(url, 429, "busy", {}, None)
                return {"choices": [{"message": {"content": "fallback answer"}}]}

            with mock.patch.dict(
                "os.environ", {"GROQ_API_KEY": "test-groq", "MISTRAL_API_KEY": "test-mistral"}
            ):
                router = AIRouter(
                    cache_path=root / "cache.json",
                    cooldown_path=root / "cooldowns.json",
                    leaderboard_path=root / "leaderboard.json",
                    request_fn=fake_request,
                )
                answer = router.ask("prompt", "context", difficulty=2)
            self.assertEqual(answer, "fallback answer")
            cooldowns = json.loads((root / "cooldowns.json").read_text(encoding="utf-8"))
            self.assertGreater(cooldowns["groq"], 0)
            self.assertEqual(router.calls, 2)

    def test_failed_sandbox_candidate_never_changes_original_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "src" / "sample.py"
            target.parent.mkdir()
            original = "def answer():\n    return 1\n"
            target.write_text(original, encoding="utf-8")
            patch = (
                "<<<<<<< SEARCH\n"
                "def answer():\n    return 1\n"
                "=======\n"
                "def answer():\n    return 2\n"
                ">>>>>>> REPLACE"
            )
            with mock.patch("tools.smart_agent._run_validation", return_value=(False, "test failed")):
                result = validate_candidate(root, "src/sample.py", "answer", patch)
            self.assertFalse(result["passed"])
            self.assertEqual(target.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
