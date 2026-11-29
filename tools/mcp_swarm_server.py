"""Local stdio MCP server for routing work across configured free model providers."""

import json
import re
import sys
from pathlib import Path

try:
    from . import ai_router, smart_agent
    from .ai_router import AIRouter, KEY_NAMES, ROOT, RouterError, compact_context
except ImportError:
    import ai_router
    import smart_agent
    from ai_router import AIRouter, KEY_NAMES, ROOT, RouterError, compact_context


SERVER_NAME = "hexapod-free-swarm"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
CATEGORIES = {"triage", "code", "physics", "architecture", "review"}
PROTECTED_TARGETS = {
    "pico_champion.py",
    "official_judge.py",
    "hal_actuator.h",
    "driver_mg90s_pico2w.cpp",
}
_LAST_WRITER = None


def _router():
    return AIRouter(max_calls=6)


def _decode_json_object(text):
    value = str(text).strip()
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    start = value.find("{")
    end = value.rfind("}")
    if start < 0 or end < start:
        raise RouterError("Model did not return a JSON object.")
    try:
        result = json.loads(value[start:end + 1])
    except json.JSONDecodeError as error:
        raise RouterError("Model returned invalid JSON.") from error
    if not isinstance(result, dict):
        raise RouterError("Model JSON response must be an object.")
    return result


def swarm_decompose(goal):
    goal = str(goal or "").strip()
    if not goal:
        raise ValueError("goal must not be empty.")
    router = _router()
    candidates = router.submodels("triage")
    if not candidates:
        raise RouterError("No configured, available sub-model for category 'triage'.")
    candidates.sort(key=lambda spec: (spec["latency_rank"], -spec["rating"]))
    model = candidates[0]
    prompt = (
        "Decompose the goal into 3 to 6 sequential, independently actionable "
        "subtasks. Return JSON only with this shape: "
        '{"tasks":[{"id":"stage-1","specialty":"triage|code|physics|'
        'architecture|review","description":"...","token_budget":800,'
        '"depends_on":[]}]} . Each budget must be an integer from 128 to 4096. '
        "Assign the narrowest useful specialty. Keep each description concise.\n"
        "Goal:\n" + goal
    )
    answer = router.ask(
        prompt,
        context=goal,
        difficulty=3,
        domain="triage",
        candidate_override=[
            (item["provider"], item["model"]) for item in candidates
        ],
        max_tokens=1400,
    )
    provider = router.last_provider or model["provider"]
    selected_model = router.last_model or model["model"]
    result = _decode_json_object(answer)
    tasks = result.get("tasks")
    if not isinstance(tasks, list) or not 3 <= len(tasks) <= 6:
        raise RouterError("Decomposition must contain between 3 and 6 subtasks.")
    normalized = []
    for index, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            raise RouterError("Each subtask must be an object.")
        category = str(task.get("specialty", task.get("category", ""))).lower()
        description = str(task.get("description", "")).strip()
        if category not in CATEGORIES or not description:
            raise RouterError("Each subtask needs a valid specialty and description.")
        try:
            budget = int(task.get("token_budget", 800))
        except (TypeError, ValueError) as error:
            raise RouterError("Subtask token_budget must be an integer.") from error
        if not 128 <= budget <= 4096:
            raise RouterError("Subtask token_budget must be between 128 and 4096.")
        depends_on = task.get("depends_on", [])
        if not isinstance(depends_on, list) or not all(
            isinstance(item, str) for item in depends_on
        ):
            raise RouterError("Subtask depends_on must be a list of ids.")
        normalized.append({
            "id": str(task.get("id") or "stage-{}".format(index)),
            "specialty": category,
            "description": description,
            "token_budget": budget,
            "depends_on": depends_on,
        })
    return {
        "goal": goal,
        "provider": provider,
        "model": selected_model,
        "tasks": normalized,
    }


def _reject_protected_target(target_file):
    path = Path(target_file)
    if path.name.lower() in {name.lower() for name in PROTECTED_TARGETS}:
        raise ValueError("Target is protected from swarm edits.")
    normalized = path.as_posix().lower()
    if normalized.endswith("firmware/hal_actuator.h"):
        raise ValueError("Actuator safety limits are protected from swarm edits.")


def swarm_delegate(category, prompt, target_file="", target_function=""):
    global _LAST_WRITER
    category = str(category or "").strip().lower()
    prompt = str(prompt or "").strip()
    target_file = str(target_file or "").strip()
    target_function = str(target_function or "").strip()
    if category not in CATEGORIES:
        raise ValueError("category must be one of: " + ", ".join(sorted(CATEGORIES)))
    if not prompt:
        raise ValueError("prompt must not be empty.")
    if bool(target_file) != bool(target_function):
        raise ValueError("target_file and target_function must be supplied together.")
    if target_file:
        _reject_protected_target(target_file)
    router = _router()
    selected = router.route_submodel(category)
    if target_file:
        result = smart_agent.propose(
            prompt,
            target_file,
            target_function,
            max_calls=1,
            root=ROOT,
            difficulty_override=5,
            preferred_provider=selected["provider"],
            preferred_model=selected["model"],
        )
        provider = result.get("provider", selected["provider"])
        model = result.get("model", selected["model"])
        if result.get("passed"):
            router.record_submodel_result(provider, model, 5, True)
        _LAST_WRITER = {
            "provider": provider,
            "model": model,
            "family": selected["family"],
        }
        return {
            "category": category,
            "provider": provider,
            "model": model,
            "applied": bool(result.get("passed")),
            "result": result,
        }

    candidates = router.submodels(category)
    candidates.sort(key=lambda spec: (-spec["rating"], spec["latency_rank"]))
    answer = router.ask(
        compact_context(prompt),
        context="swarm specialty: " + category,
        difficulty=5,
        domain=category,
        candidate_override=[
            (item["provider"], item["model"]) for item in candidates
        ],
        max_tokens=2048,
    )
    provider = router.last_provider or selected["provider"]
    model = router.last_model or selected["model"]
    used = next(
        (
            item for item in candidates
            if item["provider"] == provider and item["model"] == model
        ),
        selected,
    )
    _LAST_WRITER = {
        "provider": provider,
        "model": model,
        "family": used["family"],
    }
    return {
        "category": category,
        "provider": provider,
        "model": model,
        "applied": False,
        "response": answer,
    }


def _writer_from_context(context):
    if isinstance(context, dict):
        value = context
    else:
        text = str(context or "").strip()
        try:
            value = json.loads(text) if text.startswith("{") else {}
        except json.JSONDecodeError:
            value = {}
        if not isinstance(value, dict):
            value = {}
        if not value:
            match = re.search(
                r"(?:writer_)?provider\s*[:=]\s*([a-z0-9_-]+)",
                text,
                re.IGNORECASE,
            )
            if match:
                value = {"provider": match.group(1)}
    return value


def _family_for_writer(writer, router):
    family = writer.get("family")
    provider = writer.get("provider")
    model = writer.get("model")
    for spec in router.submodel_status():
        if (
            (provider and spec["provider"] == provider)
            and (not model or spec["model"] == model)
        ):
            return family or spec["family"]
    if family:
        return family
    if provider:
        return provider.lower()
    return None


def swarm_audit(diff_or_code, context=""):
    writer = _writer_from_context(context) or _LAST_WRITER or {}
    if not writer:
        raise ValueError(
            "Provide writer_provider in context or delegate a subtask before auditing."
        )
    router = _router()
    writer_family = _family_for_writer(writer, router)
    writer_provider = writer.get("provider")
    if not writer_family:
        raise ValueError("Could not determine the patch writer's model family.")
    candidates = [
        candidate for candidate in router.submodels(
            "review", exclude_family=writer_family
        )
        if not writer_provider or candidate["provider"] != writer_provider
    ]
    if not candidates:
        raise RouterError(
            "No configured reviewer from a different model family is available."
        )
    candidates.sort(key=lambda spec: (-spec["rating"], spec["latency_rank"]))
    source = compact_context(diff_or_code)
    prompt = (
        "Audit this patch for correctness, regressions, and safety. Return concise "
        "findings; do not rewrite the patch.\n"
        "Writer family (excluded from review): {}\n"
        "Context:\n{}\nPatch or code:\n{}"
    ).format(writer_family, compact_context(context), source)
    answer = router.ask(
        prompt,
        context="cross-family audit:" + writer_family,
        difficulty=7,
        domain="review",
        candidate_override=[
            (spec["provider"], spec["model"]) for spec in candidates
        ],
        max_tokens=1800,
    )
    provider = router.last_provider or candidates[0]["provider"]
    model = router.last_model or candidates[0]["model"]
    reviewer = next(
        (
            candidate for candidate in candidates
            if candidate["provider"] == provider and candidate["model"] == model
        ),
        candidates[0],
    )
    return {
        "writer_family": writer_family,
        "provider": provider,
        "model": model,
        "reviewer_family": reviewer["family"],
        "response": answer,
    }


def swarm_status():
    router = _router()
    model_status = router.submodel_status()
    providers = []
    for provider, env_name in KEY_NAMES.items():
        provider_models = [
            item for item in model_status if item["provider"] == provider
        ]
        providers.append({
            "provider": provider,
            "configured": ai_router.provider_is_configured(provider),
            "key_name": env_name,
            "active_models": sum(item["active"] for item in provider_models),
            "models": provider_models,
        })
    usage = []
    for (provider, model), stats in sorted(ai_router._USAGE_STATS.items()):
        usage.append({
            "provider": provider,
            "model": model,
            **stats,
        })
    elo = sorted(
        (
            {
                "provider": item["provider"],
                "model": item["model"],
                "rating": item["rating"],
                "wins": int(
                    ai_router._read_json(router.leaderboard_path, {})
                    .get("models_by_id", {})
                    .get("{}/{}".format(item["provider"], item["model"]), {})
                    .get("wins", 0)
                ),
            }
            for item in model_status
        ),
        key=lambda item: (-item["rating"], item["provider"], item["model"]),
    )
    return {
        "providers": providers,
        "models": model_status,
        "tokens": usage,
        "elo": elo,
        "openrouter_discovery": dict(ai_router._DISCOVERY_STATUS),
    }


TOOL_DEFINITIONS = [
    {
        "name": "swarm_decompose",
        "description": "Split a goal into 3-6 token-budgeted specialist stages.",
        "inputSchema": {
            "type": "object",
            "properties": {"goal": {"type": "string"}},
            "required": ["goal"],
        },
    },
    {
        "name": "swarm_delegate",
        "description": "Delegate to the highest-ELO configured specialist model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": sorted(CATEGORIES)},
                "prompt": {"type": "string"},
                "target_file": {"type": "string"},
                "target_function": {"type": "string"},
            },
            "required": ["category", "prompt"],
        },
    },
    {
        "name": "swarm_audit",
        "description": "Run a cross-family review of a patch or code snippet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "diff_or_code": {"type": "string"},
                "context": {"type": "string"},
            },
            "required": ["diff_or_code"],
        },
    },
    {
        "name": "swarm_status",
        "description": "Show configured providers, daily quotas, token usage, and ELO.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _tool_result(value):
    text = json.dumps(value, ensure_ascii=False, indent=2)
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": value,
    }


def handle_request(request):
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": request.get("id") if isinstance(request, dict) else None,
            "error": {"code": -32600, "message": "Invalid Request"},
        }
    request_id = request.get("id")
    method = request.get("method")
    if method == "notifications/initialized" or method == "notifications/cancelled":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": TOOL_DEFINITIONS},
        }
    if method == "tools/call":
        params = request.get("params")
        if not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": "Invalid tool call params."},
            }
        name = params.get("name")
        arguments = params.get("arguments") or {}
        methods = {
            "swarm_decompose": lambda: swarm_decompose(**arguments),
            "swarm_delegate": lambda: swarm_delegate(**arguments),
            "swarm_audit": lambda: swarm_audit(**arguments),
            "swarm_status": swarm_status,
        }
        if name not in methods or not isinstance(arguments, dict):
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": "Unknown tool or invalid arguments."},
            }
        try:
            result = methods[name]()
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": _tool_result(result),
            }
        except (RouterError, OSError, TypeError, ValueError) as error:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": str(error)}],
                    "isError": True,
                },
            }
    if request_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": "Method not found"},
        }
    return None


def main():
    ai_router.load_env(ENV_PATH)
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        else:
            response = handle_request(request)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
