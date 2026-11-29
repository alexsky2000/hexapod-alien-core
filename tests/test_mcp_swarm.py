import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from tools import ai_router, mcp_swarm_server
from tools.ai_router import AIRouter, RouterError, compact_context


class MCPProviderFleetTests(unittest.TestCase):
    def test_registry_contains_nine_free_provider_families(self):
        providers = {model["provider"] for model in ai_router.SUBMODEL_SPECS}
        self.assertEqual(providers, {
            "openrouter", "gemini", "github", "groq", "mistral",
            "nvidia", "sambanova", "cerebras", "cloudflare",
        })
        self.assertIn(
            ("gemini", "gemini-3.8-flash"),
            ai_router.DAILY_MODEL_LIMITS,
        )

    def test_missing_keys_disable_providers_and_cloudflare_requires_account_id(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(ai_router.provider_is_configured("groq"))
            self.assertFalse(ai_router.provider_is_configured("cloudflare"))
        with mock.patch.dict(
            "os.environ",
            {"CLOUDFLARE_API_TOKEN": "token"},
            clear=True,
        ):
            self.assertFalse(ai_router.provider_is_configured("cloudflare"))
        with mock.patch.dict(
            "os.environ",
            {
                "CLOUDFLARE_API_TOKEN": "token",
                "CLOUDFLARE_ACCOUNT_ID": "account",
            },
            clear=True,
        ):
            self.assertTrue(ai_router.provider_is_configured("cloudflare"))

    def test_cloudflare_and_nvidia_use_provider_specific_compatible_urls(self):
        with mock.patch.dict(
            "os.environ", {"CLOUDFLARE_ACCOUNT_ID": "account/123"}, clear=True
        ):
            self.assertEqual(
                ai_router._chat_url("cloudflare", "ignored", "token"),
                "https://api.cloudflare.com/client/v4/accounts/"
                "account%2F123/ai/v1/chat/completions",
            )
        self.assertEqual(
            ai_router._chat_url("nvidia", "model", "token"),
            "https://integrate.api.nvidia.com/v1/chat/completions",
        )
        self.assertEqual(
            ai_router._chat_url("github", "model", "token"),
            "https://models.github.ai/inference/chat/completions",
        )
        self.assertEqual(
            ai_router._chat_url("sambanova", "model", "token"),
            "https://api.sambanova.ai/v1/chat/completions",
        )
        self.assertEqual(
            ai_router._chat_url("cerebras", "model", "token"),
            "https://api.cerebras.ai/v1/chat/completions",
        )

    def test_openrouter_discovery_filters_and_caches_free_coding_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "discovery.json"
            calls = []

            def request(url, payload, headers, timeout):
                calls.append((url, headers, timeout))
                return {"data": [
                    {"id": "qwen/qwen-coder:free", "name": "Qwen Coder"},
                    {"id": "deepseek/deepseek-r1:free", "name": "Reasoning"},
                    {"id": "vendor/paid-coder", "name": "Coder"},
                    {"id": "vendor/general:free", "name": "General"},
                ]}

            fixed_now = datetime(2026, 11, 28, tzinfo=timezone.utc)
            with (
                mock.patch.object(ai_router, "DISCOVERY_PATH", path),
                mock.patch.dict(
                    "os.environ", {"OPENROUTER_API_KEY": "token"}, clear=True
                ),
            ):
                first = ai_router.discover_openrouter_free_models(request, fixed_now)
                second = ai_router.discover_openrouter_free_models(
                    lambda *_args, **_kwargs: self.fail("daily cache was bypassed"),
                    fixed_now,
                )

            self.assertEqual(len(calls), 1)
            self.assertEqual(first, second)
            self.assertEqual(
                {model["model"] for model in first},
                {"qwen/qwen-coder:free", "deepseek/deepseek-r1:free"},
            )
            deepseek = next(model for model in first if "deepseek" in model["model"])
            self.assertIn("physics", deepseek["categories"])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["checked_date"], "2026-11-28")

    def test_gemini_low_rpd_quota_is_strict_and_persisted(self):
        with tempfile.TemporaryDirectory() as temporary:
            quota_path = Path(temporary) / "quotas.json"
            key = ("gemini", "gemini-3.8-flash")
            with (
                mock.patch.object(ai_router, "DAILY_QUOTA_PATH", quota_path),
                mock.patch.dict(ai_router.DAILY_MODEL_LIMITS, {key: 1}),
            ):
                ai_router._DAILY_CALLS.clear()
                ai_router._DAILY_CALLS_DAY = ""
                ai_router._consume_daily_quota(*key)
                with self.assertRaisesRegex(RouterError, "daily 1 request limit"):
                    ai_router._consume_daily_quota(*key)

            stored = json.loads(quota_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["models"]["gemini/gemini-3.8-flash"], 1)

    def test_compact_context_keeps_target_and_removes_unrelated_bodies(self):
        source = "\n\n".join(
            "def helper_{}():\n    value = {}\n    return value * value\n".format(
                index, index
            )
            for index in range(30)
        )
        compacted = compact_context(source, "helper_15")
        self.assertIn("def helper_15", compacted)
        self.assertIn("return value * value", compacted)
        self.assertLess(len(compacted.split()), len(source.split()) * 0.4)

    def test_submodel_router_uses_active_family_exclusion(self):
        with (
            mock.patch.object(ai_router, "load_env", return_value={}),
            mock.patch.dict(
                "os.environ",
                {"GROQ_API_KEY": "groq", "MISTRAL_API_KEY": "mistral"},
                clear=True,
            ),
        ):
            with tempfile.TemporaryDirectory() as temporary:
                router = AIRouter(
                    cooldown_path=Path(temporary) / "cooldowns.json",
                    leaderboard_path=Path(temporary) / "leaderboard.json",
                )
                selected = router.route_submodel(
                    "review", exclude_family="meta-llama"
                )

        self.assertEqual(selected["provider"], "mistral")
        self.assertEqual(selected["family"], "mistral")


class SwarmToolTests(unittest.TestCase):
    def test_server_loads_repository_env_file_at_startup(self):
        with (
            mock.patch.object(mcp_swarm_server.ai_router, "load_env") as load_env,
            mock.patch.object(mcp_swarm_server.sys, "stdin", io.StringIO("")),
        ):
            self.assertEqual(mcp_swarm_server.main(), 0)

        load_env.assert_called_once_with(
            Path(mcp_swarm_server.__file__).resolve().parents[1] / ".env"
        )

    def test_decompose_normalizes_token_budgeted_specialty_stages(self):
        class FakeRouter:
            def route_submodel(self, category, fastest=False):
                self.selected = (category, fastest)
                return {
                    "provider": "groq",
                    "model": "llama-3.1-8b-instant",
                }

            def submodels(self, category):
                return [{
                    "provider": "groq",
                    "model": "llama-3.1-8b-instant",
                    "latency_rank": 1,
                    "rating": 1000,
                }]

            def ask(self, *args, **kwargs):
                self.candidates = kwargs["candidate_override"]
                self.last_provider = "groq"
                self.last_model = "llama-3.1-8b-instant"
                return json.dumps({"tasks": [
                    {"specialty": "triage", "description": "Inspect scope"},
                    {"specialty": "code", "description": "Implement change", "token_budget": 600},
                    {"specialty": "review", "description": "Review result"},
                ]})

        router = FakeRouter()
        with mock.patch.object(mcp_swarm_server, "_router", return_value=router):
            result = mcp_swarm_server.swarm_decompose("Complete the feature")

        self.assertEqual(
            router.candidates,
            [("groq", "llama-3.1-8b-instant")],
        )
        self.assertEqual(len(result["tasks"]), 3)
        self.assertEqual(result["tasks"][0]["id"], "stage-1")
        self.assertEqual(result["tasks"][1]["token_budget"], 600)

    def test_delegate_routes_to_selected_model_and_uses_smart_agent_for_edits(self):
        class FakeRouter:
            def route_submodel(self, category):
                return {
                    "provider": "groq",
                    "model": "llama-3.3-70b-versatile",
                    "family": "meta-llama",
                }

            def record_submodel_result(self, *args):
                self.recorded = args

        router = FakeRouter()
        with (
            mock.patch.object(mcp_swarm_server, "_router", return_value=router),
            mock.patch.object(
                mcp_swarm_server.smart_agent,
                "propose",
                return_value={
                    "passed": True,
                    "provider": "groq",
                    "model": "llama-3.3-70b-versatile",
                },
            ) as propose,
        ):
            result = mcp_swarm_server.swarm_delegate(
                "code", "Fix the helper", "tools/example.py", "helper"
            )

        self.assertTrue(result["applied"])
        self.assertEqual(
            propose.call_args.kwargs["preferred_model"],
            "llama-3.3-70b-versatile",
        )
        self.assertEqual(router.recorded[:3], ("groq", "llama-3.3-70b-versatile", 5))

    def test_delegate_refuses_protected_targets(self):
        with self.assertRaisesRegex(ValueError, "protected"):
            mcp_swarm_server.swarm_delegate(
                "code", "Change safety", "firmware/hal_actuator.h", "set_limit"
            )

    def test_audit_excludes_the_patch_writer_family(self):
        class FakeRouter:
            last_provider = "mistral"
            last_model = "mistral-small-latest"

            def submodel_status(self):
                return [{
                    "provider": "groq",
                    "model": "llama-3.3-70b-versatile",
                    "family": "meta-llama",
                }]

            def submodels(self, category, exclude_family=None):
                self.exclusion = (category, exclude_family)
                return [{
                    "provider": "mistral",
                    "model": "mistral-small-latest",
                    "family": "mistral",
                    "rating": 1000,
                    "latency_rank": 3,
                }]

            def ask(self, *args, **kwargs):
                self.candidates = kwargs["candidate_override"]
                return "No issues found."

        router = FakeRouter()
        with mock.patch.object(mcp_swarm_server, "_router", return_value=router):
            result = mcp_swarm_server.swarm_audit(
                "@@ -1 +1 @@\n-return 0\n+return 1",
                context='{"provider":"groq","model":"llama-3.3-70b-versatile"}',
            )

        self.assertEqual(router.exclusion, ("review", "meta-llama"))
        self.assertEqual(router.candidates, [("mistral", "mistral-small-latest")])
        self.assertEqual(result["reviewer_family"], "mistral")

    def test_stdio_protocol_exposes_swarm_tools_and_json_rpc_errors(self):
        listed = mcp_swarm_server.handle_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list",
        })
        names = {tool["name"] for tool in listed["result"]["tools"]}
        self.assertEqual(names, {
            "swarm_decompose", "swarm_delegate", "swarm_audit", "swarm_status",
        })

        expected_status = {"providers": [{"provider": "openrouter"}]}
        with mock.patch.object(
            mcp_swarm_server, "swarm_status", return_value=expected_status
        ):
            status = mcp_swarm_server.handle_request({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "swarm_status", "arguments": {}},
            })
        self.assertEqual(
            status["result"]["structuredContent"],
            expected_status,
        )

        unknown = mcp_swarm_server.handle_request({
            "jsonrpc": "2.0", "id": 3, "method": "unknown/method",
        })
        self.assertEqual(unknown["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
