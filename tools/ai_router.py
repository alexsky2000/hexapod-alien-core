"""Standard-library multi-provider router and deterministic task difficulty scorer."""

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / ".agent_cache.json"
COOLDOWN_PATH = ROOT / ".router_cooldown.json"
LEADERBOARD_PATH = ROOT / "runs" / "ai_leaderboard.json"
FAILURES_PATH = ROOT / "runs" / "ai_failures.json"
RISK_TERMS = (
    "mujoco", "quaternion", "reward", "cpg", "firmware", "gpio", "wdt", "parity"
)
_STATE_LOCK = threading.RLock()
_MAX_CALLS = 12
_COOLDOWN_SECONDS = 60
_AUTH_COOLDOWN_SECONDS = 24 * 60 * 60
_USAGE_STATS = {}
_DAILY_CALLS = {}
_DAILY_CALLS_DAY = ""
_DISCOVERY_STATUS = {"checked_at": None, "error": None, "models": 0}
DISCOVERY_PATH = ROOT / "runs" / "openrouter_free_models.json"
DAILY_QUOTA_PATH = ROOT / "runs" / "ai_provider_quotas.json"
DAILY_MODEL_LIMITS = {("gemini", "gemini-3.8-flash"): 10}
PATCH_MAX_TOKENS = 4096
PATCH_SYSTEM_INSTRUCTION = (
    "Return ONLY raw Python code or an exact <<<<<<< SEARCH / ======= / "
    ">>>>>>> REPLACE block. Do NOT output planning prose or explanations."
)
ROADMAP_PATCH_SYSTEM_INSTRUCTION = (
    PATCH_SYSTEM_INSTRUCTION
    + " If a specialist is required, return only HANDOFF:<category_or_provider>."
)
AUDIT_SYSTEM_INSTRUCTION = (
    "Return ONLY APPROVE or IMPROVEMENT followed by an exact "
    "<<<<<<< SEARCH / ======= / >>>>>>> REPLACE block. "
    "Do NOT output planning prose or explanations."
)


PROVIDER_MODELS = {
    "groq": (
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ),
    "mistral": ("codestral-latest", "mistral-small-latest"),
    "deepseek": ("deepseek-chat", "deepseek-reasoner"),
    "gemini": (
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    ),
    "openai": ("gpt-4o-mini",),
    "openrouter": (
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "google/gemma-4-31b-it:free",
        "openrouter/free",
    ),
    "github": ("gpt-4o-mini", "Codestral-2501", "DeepSeek-R1", "Llama-3.3-70B-Instruct"),
    "nvidia": ("qwen/qwen2.5-coder-32b-instruct", "meta/llama-3.3-70b-instruct"),
    "sambanova": ("Qwen2.5-Coder-32B-Instruct", "Meta-Llama-3.3-70B-Instruct"),
    "cerebras": ("llama-3.3-70b",),
    "cloudflare": ("@cf/qwen/qwen2.5-coder-32b-instruct",),
}
KEY_NAMES = {
    "groq": "GROQ_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "github": "GITHUB_TOKEN",
    "nvidia": "NVIDIA_API_KEY",
    "sambanova": "SAMBANOVA_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "cloudflare": "CLOUDFLARE_API_TOKEN",
}

SUBMODEL_SPECS = [
    {"provider": "openrouter", "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
     "categories": ("code",), "family": "nvidia", "latency_rank": 4},
    {"provider": "openrouter", "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
     "categories": ("physics", "architecture"), "family": "nvidia", "latency_rank": 5},
    {"provider": "openrouter", "model": "google/gemma-4-31b-it:free",
     "categories": ("review",), "family": "google", "latency_rank": 5},
    {"provider": "openrouter", "model": "openrouter/free",
     "categories": ("triage", "code", "physics", "architecture", "review"),
     "family": "openrouter", "latency_rank": 9},
    {"provider": "gemini", "model": "gemini-3.5-flash-lite",
     "categories": ("triage",), "family": "google", "latency_rank": 2},
    {"provider": "gemini", "model": "gemini-2.5-flash-lite",
     "categories": ("triage", "code"), "family": "google", "latency_rank": 2},
    {"provider": "gemini", "model": "gemini-3.5-flash",
     "categories": ("code",), "family": "google", "latency_rank": 3},
    {"provider": "gemini", "model": "gemma-4-31b-it",
     "categories": ("code",), "family": "google", "latency_rank": 4},
    {"provider": "gemini", "model": "gemini-3.8-flash",
     "categories": ("architecture", "physics"), "family": "google",
     "latency_rank": 3, "daily_limit": 10},
    {"provider": "github", "model": "gpt-4o-mini",
     "categories": ("triage", "code"), "family": "openai", "latency_rank": 3},
    {"provider": "github", "model": "Codestral-2501",
     "categories": ("code",), "family": "mistral", "latency_rank": 4},
    {"provider": "github", "model": "DeepSeek-R1",
     "categories": ("physics",), "family": "deepseek", "latency_rank": 6},
    {"provider": "github", "model": "Llama-3.3-70B-Instruct",
     "categories": ("review",), "family": "meta-llama", "latency_rank": 6},
    {"provider": "groq", "model": "openai/gpt-oss-120b",
     "categories": ("review", "code", "physics", "architecture"), "family": "meta-llama", "latency_rank": 3},
    {"provider": "groq", "model": "openai/gpt-oss-20b",
     "categories": ("triage",), "family": "meta-llama", "latency_rank": 1},
    {"provider": "mistral", "model": "codestral-latest",
     "categories": ("code",), "family": "mistral", "latency_rank": 3},
    {"provider": "mistral", "model": "mistral-small-latest",
     "categories": ("review",), "family": "mistral", "latency_rank": 3},
    {"provider": "nvidia", "model": "qwen/qwen2.5-coder-32b-instruct",
     "categories": ("code",), "family": "qwen", "latency_rank": 5},
    {"provider": "nvidia", "model": "meta/llama-3.3-70b-instruct",
     "categories": ("physics", "review"), "family": "meta-llama", "latency_rank": 5},
    {"provider": "sambanova", "model": "Qwen2.5-Coder-32B-Instruct",
     "categories": ("code",), "family": "qwen", "latency_rank": 4},
    {"provider": "sambanova", "model": "Meta-Llama-3.3-70B-Instruct",
     "categories": ("review",), "family": "meta-llama", "latency_rank": 4},
    {"provider": "cerebras", "model": "llama-3.3-70b",
     "categories": ("code", "review"), "family": "meta-llama", "latency_rank": 2},
    {"provider": "cloudflare", "model": "@cf/qwen/qwen2.5-coder-32b-instruct",
     "categories": ("code",), "family": "qwen", "latency_rank": 5},
]


class RouterError(RuntimeError):
    """A provider request could not be completed safely."""


class InvalidPatchResponse(RouterError):
    """A provider returned text without a parseable target patch."""


def _is_valid_patch_response(response, target_name, allow_handoff=False):
    if allow_handoff and re.fullmatch(
        r"\s*HANDOFF\s*:\s*[a-z0-9._/-]+\s*", response, re.IGNORECASE
    ):
        return True
    try:
        try:
            from .smart_agent import parse_exact_patch
        except ImportError:
            from smart_agent import parse_exact_patch
        _, replacement = parse_exact_patch(response, target_name=target_name)
        tree = ast.parse(replacement)
    except (SyntaxError, ValueError):
        return False
    return (
        len(tree.body) == 1
        and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
        and tree.body[0].name == target_name
    )


def load_env(path=ROOT / ".env"):
    """Load simple KEY=VALUE entries without overwriting existing environment values."""
    loaded = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    for line in lines:
        item = line.strip()
        if not item or item.startswith("#") or "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        value = value.strip()
        if value:
            loaded[key] = value
            os.environ.setdefault(key, value)
    return loaded


def _read_json(path, fallback):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return fallback
    return value if isinstance(value, type(fallback)) else fallback


def _write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(target)


def provider_is_configured(provider):
    """Return whether a provider has all credentials required for requests."""
    env_name = KEY_NAMES.get(provider)
    if not env_name or not os.environ.get(env_name, "").strip():
        return False
    if provider == "cloudflare":
        return bool(os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip())
    return True


def _daily_call_count(provider, model):
    global _DAILY_CALLS_DAY
    today = datetime.now(timezone.utc).date().isoformat()
    with _STATE_LOCK:
        if _DAILY_CALLS_DAY != today:
            _DAILY_CALLS.clear()
            _DAILY_CALLS_DAY = today
        calls = _DAILY_CALLS.get((provider, model), 0)
        if (provider, model) in DAILY_MODEL_LIMITS:
            persisted = _read_json(DAILY_QUOTA_PATH, {})
            if persisted.get("date") == today:
                calls = max(
                    calls,
                    int(persisted.get("models", {}).get(
                        "{}/{}".format(provider, model), 0
                    )),
                )
        return calls


def _consume_daily_quota(provider, model):
    global _DAILY_CALLS_DAY
    today = datetime.now(timezone.utc).date().isoformat()
    with _STATE_LOCK:
        if _DAILY_CALLS_DAY != today:
            _DAILY_CALLS.clear()
            _DAILY_CALLS_DAY = today
        limit = DAILY_MODEL_LIMITS.get((provider, model))
        calls = _DAILY_CALLS.get((provider, model), 0)
        if limit is not None:
            persisted = _read_json(DAILY_QUOTA_PATH, {})
            if persisted.get("date") == today:
                calls = max(
                    calls,
                    int(persisted.get("models", {}).get(
                        "{}/{}".format(provider, model), 0
                    )),
                )
        if limit is not None and calls >= limit:
            raise RouterError(
                "{} ({}) reached its daily {} request limit.".format(
                    provider, model, limit
                )
            )
        _DAILY_CALLS[(provider, model)] = calls + 1
        if limit is not None:
            persisted = _read_json(DAILY_QUOTA_PATH, {})
            models = (
                persisted.get("models", {})
                if persisted.get("date") == today else {}
            )
            models["{}/{}".format(provider, model)] = calls + 1
            _write_json(DAILY_QUOTA_PATH, {"date": today, "models": models})


def compact_context(source, target_func=None):
    """Keep imports, declarations, and one target body; compact diffs to changed hunks."""
    text = str(source or "")
    lines = text.splitlines()
    if not lines:
        return ""
    if target_func:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return _compact_diff(text)
        matches = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == target_func
        ]
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one target function named {!r}.".format(target_func)
            )
        target = matches[0]
        parents = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        kept = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                kept.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node is target:
                    kept.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
                else:
                    body_line = min(
                        (child.lineno for child in node.body),
                        default=node.lineno + 1,
                    )
                    kept.append((node.lineno, max(node.lineno, body_line - 1)))
        parent = parents.get(target)
        if isinstance(parent, ast.ClassDef):
            body_line = min(
                (child.lineno for child in parent.body),
                default=parent.lineno + 1,
            )
            kept.append((parent.lineno, max(parent.lineno, body_line - 1)))
            for sibling in parent.body:
                if sibling is target or not isinstance(
                    sibling, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    continue
                body_line = min(
                    (child.lineno for child in sibling.body),
                    default=sibling.lineno + 1,
                )
                kept.append((sibling.lineno, max(sibling.lineno, body_line - 1)))
        target_start = min(
            [target.lineno] + [decorator.lineno for decorator in target.decorator_list]
        )
        kept.append((target_start, getattr(target, "end_lineno", target.lineno)))
        selected = set()
        for start, end in kept:
            selected.update(range(start, end + 1))
        return "\n".join(
            line for index, line in enumerate(lines, start=1) if index in selected
        )
    return _compact_diff(text)


def _compact_diff(text):
    """Retain patch metadata, changed lines, and at most two nearby context lines."""
    lines = text.splitlines()
    changed = [
        index for index, line in enumerate(lines)
        if line.startswith(("+", "-", "@@", "diff --git", "Index:"))
        and not line.startswith(("+++", "---"))
    ]
    if not changed:
        return text.strip()
    keep = set(changed)
    keep.update(
        index for index, line in enumerate(lines)
        if line.startswith(("---", "+++"))
    )
    for index in changed:
        for offset in (-2, -1, 1, 2):
            candidate = index + offset
            if 0 <= candidate < len(lines):
                keep.add(candidate)
    output = []
    previous = -2
    for index in sorted(keep):
        if index > previous + 1:
            output.append("...")
        output.append(lines[index])
        previous = index
    return "\n".join(output)


def discover_openrouter_free_models(request_fn=None, now=None):
    """Fetch and cache active OpenRouter :free coding/reasoning models daily."""
    current = now or datetime.now(timezone.utc)
    today = current.astimezone(timezone.utc).date().isoformat()
    cached = _read_json(DISCOVERY_PATH, {})
    models = (
        cached.get("models", [])
        if isinstance(cached, dict)
        and isinstance(cached.get("models", []), list)
        else []
    )
    if cached.get("checked_date") == today:
        _DISCOVERY_STATUS.update({
            "checked_at": cached.get("checked_at"),
            "error": cached.get("error"),
            "models": len(models),
        })
        return models if isinstance(models, list) else []
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        _DISCOVERY_STATUS.update({
            "checked_at": cached.get("checked_at"),
            "error": "skipped (OPENROUTER_API_KEY is unset)",
            "models": len(models),
        })
        return models
    request_fn = request_fn or _http_json
    url = "https://openrouter.ai/api/v1/models"
    try:
        response = request_fn(url, None, _auth_headers("openrouter", key), timeout=8)
        if not isinstance(response, dict):
            raise RouterError("OpenRouter model list response is malformed.")
        entries = response.get("data", [])
        if not isinstance(entries, list):
            raise RouterError("OpenRouter model list response is malformed.")
        discovered = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id", "")
            description = "{} {}".format(
                item.get("name", ""), item.get("description", "")
            ).lower()
            if not isinstance(model_id, str) or not model_id.endswith(":free"):
                continue
            categories = []
            searchable = (model_id + " " + description).lower()
            if re.search(r"coder|coding|programmer|code", searchable):
                categories.append("code")
            if re.search(r"reason|deepseek|qwq|(^|[^a-z])r1([^a-z]|$)", searchable):
                categories.extend(("physics", "architecture"))
            if not categories:
                continue
            family = model_id.split("/", 1)[0].split(":", 1)[0]
            discovered.append({
                "provider": "openrouter",
                "model": model_id,
                "categories": sorted(set(categories)),
                "family": family,
                "latency_rank": 8,
                "discovered": True,
            })
        discovered = discovered[:50]
        checked_at = current.astimezone(timezone.utc).isoformat()
        _write_json(DISCOVERY_PATH, {
            "checked_date": today,
            "checked_at": checked_at,
            "error": None,
            "models": discovered,
        })
        _DISCOVERY_STATUS.update({
            "checked_at": checked_at, "error": None, "models": len(discovered)
        })
        return discovered
    except (OSError, TimeoutError, urllib.error.URLError, RouterError) as error:
        checked_at = current.astimezone(timezone.utc).isoformat()
        _write_json(DISCOVERY_PATH, {
            "checked_date": today,
            "checked_at": checked_at,
            "error": "{}: {}".format(type(error).__name__, error),
            "models": models,
        })
        _DISCOVERY_STATUS.update({
            "checked_at": checked_at,
            "error": "{}: {}".format(type(error).__name__, error),
            "models": len(models),
        })
        return models


def _function_complexity(node):
    score = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp,
                              ast.ExceptHandler, ast.comprehension)):
            score += 1
        elif isinstance(child, (ast.BoolOp,)):
            score += max(0, len(child.values) - 1)
        elif isinstance(child, ast.Match):
            score += len(child.cases)
    return score


def _file_metrics(path, function_name=None):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeError:
        return 0, 0
    try:
        tree = ast.parse(text, filename=str(path))
    except (SyntaxError, ValueError):
        return 0, max((len(line) for line in text.splitlines()), default=0) // 80
    functions = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (function_name is None or node.name == function_name)
    ]
    return (
        sum(_function_complexity(node) for node in functions),
        max(
            (getattr(node, "end_lineno", node.lineno) - node.lineno + 1
             for node in functions),
            default=0,
        ),
    )


def score_difficulty(paths=(), task="", function_name=None, failure_counts=None):
    """Return deterministic D (1..10) from file, AST, risk, and failure signals."""
    path_list = [Path(path) for path in paths]
    score = 1
    count = len(set(str(path) for path in path_list))
    score += min(3, max(0, count - 1))
    complexity = 0
    longest_function = 0
    for path in path_list:
        file_complexity, line_count = _file_metrics(path, function_name)
        complexity += file_complexity
        longest_function = max(longest_function, line_count)
    score += min(3, max(0, (complexity - 1) // 4)) if complexity else 0
    score += min(2, longest_function // 30)
    searchable = (str(task) + " " + " ".join(str(path) for path in path_list)).lower()
    score += min(2, sum(term in searchable for term in RISK_TERMS))
    failures = failure_counts or {}
    score += min(3, sum(max(0, int(failures.get(str(path), 0))) for path in path_list))
    return max(1, min(10, score))


def _domain(task, paths=()):
    text = (str(task) + " " + " ".join(map(str, paths))).lower()
    for category in ("triage", "code", "physics", "architecture", "review"):
        if category in text:
            return category
    if "schema" in text or "json repair" in text:
        return "schema"
    if any(word in text for word in (
        "math", "physics", "mujoco", "reward", "quaternion", "root-cause", "bug",
    )):
        return "physics"
    if any(word in text for word in ("architecture", "consolidat", "multi-file")):
        return "architecture"
    if any(word in text for word in ("review", "audit", "critic")):
        return "review"
    if any(word in text for word in ("python", "cpp", "c++", "syntax", "edit", "patch")):
        return "code"
    return "general"


def _provider_candidates(difficulty, domain):
    if difficulty <= 3:
        order = ["groq", "gemini", "github", "cerebras", "mistral",
                 "openrouter", "cloudflare", "nvidia", "sambanova"]
    elif difficulty <= 7:
        order = ["mistral", "groq", "deepseek", "gemini", "github",
                 "nvidia", "sambanova", "cerebras", "cloudflare", "openrouter"]
    else:
        order = (["gemini", "deepseek", "mistral", "groq", "github",
                  "nvidia", "sambanova", "cerebras", "openrouter", "cloudflare"]
                 if domain == "architecture"
                 else ["deepseek", "gemini", "mistral", "groq", "github",
                       "nvidia", "sambanova", "cerebras", "openrouter", "cloudflare"])
    if domain == "review":
        order = ["groq", "mistral", "github", "nvidia", "sambanova",
                 "cerebras", "deepseek", "gemini", "openrouter", "cloudflare"]
    models = {
        "groq": list(PROVIDER_MODELS["groq"]),
        "mistral": list(PROVIDER_MODELS["mistral"]),
        "deepseek": list(PROVIDER_MODELS["deepseek"]),
        "gemini": ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemma-3-27b-it"],
        "openrouter": [
            "openrouter/free",
            "openrouter/free",
            "openrouter/free",
            "openrouter/free",
        ],
        "openai": list(PROVIDER_MODELS["openai"]),
        "github": list(PROVIDER_MODELS["github"]),
        "nvidia": list(PROVIDER_MODELS["nvidia"]),
        "sambanova": list(PROVIDER_MODELS["sambanova"]),
        "cerebras": list(PROVIDER_MODELS["cerebras"]),
        "cloudflare": list(PROVIDER_MODELS["cloudflare"]),
    }
    if domain == "triage":
        models["groq"] = ["openai/gpt-oss-20b"]
        models["gemini"] = ["gemini-3.5-flash-lite"]
    elif domain == "code":
        models["github"] = ["gpt-4o-mini", "Codestral-2501"]
        models["mistral"] = ["codestral-latest"]
    elif domain == "physics":
        models["github"] = ["DeepSeek-R1"]
        models["gemini"] = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    elif domain == "architecture":
        models["gemini"] = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    elif domain == "review":
        models["mistral"] = ["mistral-small-latest"]
        models["github"] = ["Llama-3.3-70B-Instruct"]
    if difficulty >= 8 and domain == "physics":
        models["deepseek"] = ["deepseek-reasoner", "deepseek-chat"]
    if difficulty >= 8 and domain == "architecture":
        models["gemini"] = [
            "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemma-3-27b-it"
        ]
    for provider in (
        "github", "nvidia", "sambanova", "cerebras", "cloudflare", "openai",
    ):
        if provider not in order:
            order.append(provider)
    candidates = [(provider, model) for provider in order for model in models[provider]]
    return candidates


def _http_json(url, payload=None, headers=None, timeout=8):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request_headers = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}
    if data is not None:
        request_headers["Content-Type"] = "application/json"
    request_headers.update(headers or {})
    request_headers["User-Agent"] = "Mozilla/5.0"
    request = urllib.request.Request(
        url, data=data, headers=request_headers, method="POST" if data is not None else "GET"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as error:
        raise RouterError("Provider returned invalid JSON.") from error


def _auth_headers(provider, key):
    headers = {"User-Agent": "Mozilla/5.0"}
    if provider != "gemini":
        headers["Authorization"] = "Bearer " + key
    return headers


def _chat_url(provider, model, key):
    if provider == "gemini":
        query = urllib.parse.urlencode({"key": key})
        return "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent?" + query
    if provider == "cloudflare":
        account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if not account_id:
            raise RouterError("CLOUDFLARE_ACCOUNT_ID is not configured.")
        return (
            "https://api.cloudflare.com/client/v4/accounts/"
            + urllib.parse.quote(account_id, safe="")
            + "/ai/v1/chat/completions"
        )
    base = {
        "groq": "https://api.groq.com/openai/v1",
        "mistral": "https://api.mistral.ai/v1",
        "deepseek": "https://api.deepseek.com",
        "openai": "https://api.openai.com/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "github": "https://models.github.ai/inference",
        "nvidia": "https://integrate.api.nvidia.com/v1",
        "sambanova": "https://api.sambanova.ai/v1",
        "cerebras": "https://api.cerebras.ai/v1",
    }[provider]
    return base + "/chat/completions"


def _chat_payload(provider, model, prompt, system_instruction=None, max_tokens=2048):
    max_tokens = int(max_tokens)
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if provider == "gemini":
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }
        return payload
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    if provider == "openrouter":
        payload["reasoning"] = {"exclude": True}
    return payload


def _extract_response(provider, data):
    try:
        if provider == "gemini":
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            message = data["choices"][0]["message"]
            text = message.get("content")
            if not isinstance(text, str) or not text.strip():
                text = message.get("reasoning") or message.get("reasoning_content")
        if isinstance(text, str) and text.strip():
            return text.strip()
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise RouterError("Provider response did not contain a text answer.") from error
    raise RouterError("Provider response did not contain a text answer.")


def _record_usage(provider, model, data):
    usage = data.get("usage") or data.get("usageMetadata") or {}
    if "usageMetadata" in data and "usage" not in data:
        prompt_tokens = usage.get("promptTokenCount", 0)
        completion_tokens = usage.get("candidatesTokenCount", 0)
    else:
        prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
        completion_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
    try:
        prompt_tokens = max(0, int(prompt_tokens or 0))
        completion_tokens = max(0, int(completion_tokens or 0))
    except (TypeError, ValueError):
        prompt_tokens = completion_tokens = 0
    with _STATE_LOCK:
        stats = _USAGE_STATS.setdefault(
            (provider, model),
            {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )
        stats["calls"] += 1
        stats["prompt_tokens"] += prompt_tokens
        stats["completion_tokens"] += completion_tokens
        stats["total_tokens"] += prompt_tokens + completion_tokens


def _http_error_cooldown(error):
    if error.code in (401, 402, 403):
        return _AUTH_COOLDOWN_SECONDS
    if error.code == 429:
        try:
            detail = error.read(4096).decode("utf-8", errors="replace").lower()
        except (AttributeError, OSError, UnicodeError):
            detail = ""
        if any(term in detail for term in (
            "daily", "quota", "billing", "payment", "per day", "requests/day",
            "rpd", "exhausted",
        )):
            return _AUTH_COOLDOWN_SECONDS
    return _COOLDOWN_SECONDS


class AIRouter:
    def __init__(self, dry_run=False, max_calls=_MAX_CALLS, cache_path=CACHE_PATH,
                 cooldown_path=COOLDOWN_PATH, leaderboard_path=LEADERBOARD_PATH,
                 request_fn=None):
        if not 0 <= int(max_calls) <= _MAX_CALLS:
            raise ValueError("max_calls must be between 0 and {}.".format(_MAX_CALLS))
        load_env()
        self.dry_run = bool(dry_run)
        self.max_calls = int(max_calls)
        self.calls = 0
        self.cache_path = Path(cache_path)
        self.cooldown_path = Path(cooldown_path)
        self.leaderboard_path = Path(leaderboard_path)
        self.request_fn = request_fn or _http_json
        self.last_provider = None
        self.last_model = None

    def _cache_key(self, context, prompt, system_instruction=None, max_tokens=None,
                   expected_patch_target=None, allow_handoff=False,
                   preferred_provider=None, preferred_model=None,
                   candidate_override=None):
        context_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()
        key_material = json.dumps(
            [
                context_hash, prompt, system_instruction, max_tokens,
                expected_patch_target, allow_handoff, preferred_provider,
                preferred_model, candidate_override,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(key_material.encode("utf-8")).hexdigest()

    def _cooldown_until(self, provider):
        states = _read_json(self.cooldown_path, {})
        try:
            return float(states.get(provider, 0))
        except (TypeError, ValueError):
            return 0

    def _put_cooldown(self, provider, duration=_COOLDOWN_SECONDS):
        with _STATE_LOCK:
            states = _read_json(self.cooldown_path, {})
            try:
                previous = float(states.get(provider, 0) or 0)
            except (TypeError, ValueError):
                previous = 0
            states[provider] = max(
                previous,
                time.time() + duration,
            )
            _write_json(self.cooldown_path, states)

    def _cached(self, key):
        return _read_json(self.cache_path, {}).get(key)

    def _cache(self, key, provider, model, text):
        with _STATE_LOCK:
            data = _read_json(self.cache_path, {})
            data[key] = {"provider": provider, "model": model, "text": text}
            _write_json(self.cache_path, data)

    def _request(self, provider, model, prompt, timeout=8, system_instruction=None,
                 max_tokens=2048):
        if self.dry_run:
            raise RouterError("Dry-run mode prevents provider requests.")
        if not provider_is_configured(provider):
            raise RouterError("Provider key or required account id is not configured.")
        key = os.environ.get(KEY_NAMES[provider], "").strip()
        with _STATE_LOCK:
            if self.calls >= self.max_calls:
                raise RouterError("Maximum provider call limit reached.")
            self.calls += 1
        try:
            _consume_daily_quota(provider, model)
        except RouterError:
            self._put_cooldown(provider, _AUTH_COOLDOWN_SECONDS)
            raise
        try:
            data = self.request_fn(
                _chat_url(provider, model, key),
                _chat_payload(
                    provider, model, prompt, system_instruction, max_tokens
                ),
                _auth_headers(provider, key),
                timeout=timeout,
            )
        except urllib.error.HTTPError as error:
            self._put_cooldown(provider, _http_error_cooldown(error))
            raise RouterError("Provider returned HTTP {}.".format(error.code)) from None
        except RouterError:
            self._put_cooldown(provider)
            raise
        except (TimeoutError, urllib.error.URLError, OSError) as error:
            reason = getattr(error, "reason", error)
            self._put_cooldown(provider)
            raise RouterError("Provider request failed ({}).".format(type(reason).__name__)) from None
        try:
            answer = _extract_response(provider, data)
        except RouterError:
            self._put_cooldown(provider)
            raise
        _record_usage(provider, model, data)
        return answer

    def ask(self, prompt, context="", difficulty=5, domain="general",
            preferred_provider=None, preferred_model=None, candidate_override=None,
            timeout=8, system_instruction=None, max_tokens=2048,
            expected_patch_target=None, allow_handoff=False):
        self.last_provider = None
        self.last_model = None
        cache_key = self._cache_key(
            context, prompt, system_instruction, max_tokens, expected_patch_target,
            allow_handoff, preferred_provider, preferred_model, candidate_override,
        )
        cached = self._cached(cache_key)
        if cached and (
            expected_patch_target is None
            or _is_valid_patch_response(
                cached["text"], expected_patch_target, allow_handoff
            )
        ):
            self.last_provider = cached.get("provider")
            self.last_model = cached.get("model")
            return cached["text"]
        if self.dry_run:
            raise RouterError("Dry-run mode: no provider request was made.")
        candidates = list(candidate_override) if candidate_override is not None else \
            _provider_candidates(difficulty, domain)
        if preferred_provider:
            candidates = [pair for pair in candidates if pair[0] == preferred_provider] + [
                pair for pair in candidates if pair[0] != preferred_provider
            ]
        if preferred_model and preferred_provider:
            preferred = [(preferred_provider, preferred_model)]
            candidates = preferred + [
                pair for pair in candidates
                if pair != (preferred_provider, preferred_model)
            ]
        board = _read_json(self.leaderboard_path, {})
        model_ratings = board.get("models_by_id", {})
        preferred_pair = (
            (preferred_provider, preferred_model)
            if preferred_provider and preferred_model else None
        )
        if preferred_provider:
            preferred_candidates = [
                pair for pair in candidates
                if pair[0] == preferred_provider
                and (preferred_model is None or pair == preferred_pair)
            ]
        else:
            preferred_candidates = []
        remaining_candidates = [
            (index, pair) for index, pair in enumerate(candidates)
            if pair not in preferred_candidates
        ]
        def candidate_rating(item):
            provider, model = item[1]
            try:
                return float(model_ratings.get(
                    "{}/{}".format(provider, model), {}
                ).get("rating", board.get(provider, {}).get("rating", 1000)))
            except (TypeError, ValueError):
                return 1000.0
        remaining_candidates.sort(
            key=lambda item: (-candidate_rating(item), item[0])
        )
        candidates = preferred_candidates + [
            pair for _, pair in remaining_candidates
        ]
        failures = []
        invalid_patch_providers = set()
        for provider, model in candidates:
            if provider in invalid_patch_providers:
                continue
            if not provider_is_configured(provider):
                failures.append("{} is not configured".format(provider))
                continue
            if time.time() < self._cooldown_until(provider):
                failures.append("{} is cooling down".format(provider))
                continue
            try:
                answer = self._request(
                    provider, model, prompt, timeout, system_instruction, max_tokens
                )
                if expected_patch_target is not None and not _is_valid_patch_response(
                    answer, expected_patch_target, allow_handoff
                ):
                    self._put_cooldown(provider)
                    invalid_patch_providers.add(provider)
                    failures.append(
                        "{}: response did not contain a valid patch for {!r}".format(
                            provider, expected_patch_target
                        )
                    )
                    continue
                self._cache(cache_key, provider, model, answer)
                self.last_provider = provider
                self.last_model = model
                return answer
            except RouterError as error:
                failures.append("{}: {}".format(provider, error))
        message = "No provider succeeded: " + "; ".join(failures)
        if invalid_patch_providers:
            raise InvalidPatchResponse(message)
        raise RouterError(message)

    def analyze(self, paths=(), task="", function_name=None, failure_counts=None):
        score = score_difficulty(paths, task, function_name, failure_counts)
        if 4 <= score <= 6 and not self.dry_run:
            prompt = (
                "Classify task difficulty as exactly EASY, MEDIUM, or HARD. "
                "Return one token only.\nTask: {}\nDeterministic score: {}".format(task, score)
            )
            context = "difficulty:" + json.dumps(
                {"task": task, "files": [str(path) for path in paths], "score": score},
                sort_keys=True,
            )
            try:
                classification = self.ask(
                    prompt,
                    context,
                    score,
                    _domain(task, paths),
                    candidate_override=[
                        ("groq", "openai/gpt-oss-20b"),
                        ("gemini", "gemini-3.5-flash-lite"),
                    ],
                    timeout=0.9,
                ).strip().upper()
            except RouterError:
                return score
            if classification.startswith("EASY"):
                return max(1, score - 2)
            if classification.startswith("HARD"):
                return min(10, score + 2)
        return score

    def record_result(self, provider, difficulty, success, another_ai_solved=False):
        with _STATE_LOCK:
            board = _read_json(self.leaderboard_path, {})
            rating = float(board.get(provider, {}).get("rating", 1000))
            if success:
                rating += 2 if difficulty <= 3 else 5 if difficulty <= 7 else 12
            elif difficulty <= 3:
                rating -= 5
            elif difficulty <= 7:
                rating -= 2
            elif another_ai_solved:
                rating -= 0.5
            entry = board.get(provider, {})
            entry.update({"rating": rating, "wins": int(entry.get("wins", 0)) + int(success),
                          "losses": int(entry.get("losses", 0)) + int(not success)})
            board[provider] = entry
            _write_json(self.leaderboard_path, board)
            return rating

    def record_submodel_result(self, provider, model, difficulty, success,
                               another_ai_solved=False):
        """Update an ELO entry for one provider/model pair after verified work."""
        with _STATE_LOCK:
            board = _read_json(self.leaderboard_path, {})
            ratings = board.setdefault("models_by_id", {})
            key = "{}/{}".format(provider, model)
            entry = ratings.get(key, {})
            rating = float(entry.get("rating", 1000))
            if success:
                rating += 2 if difficulty <= 3 else 5 if difficulty <= 7 else 12
            elif difficulty <= 3:
                rating -= 5
            elif difficulty <= 7:
                rating -= 2
            elif another_ai_solved:
                rating -= 0.5
            entry.update({
                "provider": provider,
                "model": model,
                "rating": rating,
                "wins": int(entry.get("wins", 0)) + int(success),
                "losses": int(entry.get("losses", 0)) + int(not success),
            })
            ratings[key] = entry
            _write_json(self.leaderboard_path, board)
            return rating

    def submodels(self, category=None, exclude_family=None):
        load_env()
        specs = copy.deepcopy(SUBMODEL_SPECS)
        if provider_is_configured("openrouter"):
            specs.extend(discover_openrouter_free_models())
        board = _read_json(self.leaderboard_path, {})
        ratings = board.get("models_by_id", {})
        active = []
        seen = set()
        for spec in specs:
            key = (spec["provider"], spec["model"])
            if key in seen:
                continue
            seen.add(key)
            if category and category not in spec["categories"]:
                continue
            if exclude_family and spec["family"] == exclude_family:
                continue
            if not provider_is_configured(spec["provider"]):
                continue
            if self._cooldown_until(spec["provider"]) > time.time():
                continue
            limit = spec.get("daily_limit", DAILY_MODEL_LIMITS.get(key))
            calls = _daily_call_count(*key)
            if limit is not None and calls >= limit:
                continue
            entry = ratings.get("{}/{}".format(*key), {})
            active.append({
                **spec,
                "rating": float(entry.get("rating", 1000)),
                "daily_calls": calls,
                "daily_limit": limit,
            })
        return active

    def route_submodel(self, category, exclude_family=None, fastest=False,
                       fallback_to_same_family=False, exclude_model=None):
        candidates = self.submodels(category, exclude_family)
        if exclude_model:
            candidates = [
                candidate for candidate in candidates
                if (candidate["provider"], candidate["model"]) != exclude_model
            ]
        if not candidates and exclude_family and fallback_to_same_family:
            candidates = [
                candidate for candidate in self.submodels(category)
                if candidate["family"] == exclude_family
                and (candidate["provider"], candidate["model"]) != exclude_model
            ]
        if not candidates:
            raise RouterError(
                "No configured, available sub-model for category {!r}.".format(category)
            )
        if fastest:
            selected = min(
                candidates,
                key=lambda spec: (spec["latency_rank"], -spec["rating"]),
            )
        else:
            selected = max(
                candidates,
                key=lambda spec: (spec["rating"], -spec["latency_rank"]),
            )
        return selected

    def submodel_status(self):
        load_env()
        specs = copy.deepcopy(SUBMODEL_SPECS)
        if provider_is_configured("openrouter"):
            specs.extend(discover_openrouter_free_models())
        board = _read_json(self.leaderboard_path, {})
        ratings = board.get("models_by_id", {})
        result = []
        seen = set()
        for spec in specs:
            key = (spec["provider"], spec["model"])
            if key in seen:
                continue
            seen.add(key)
            limit = spec.get("daily_limit", DAILY_MODEL_LIMITS.get(key))
            calls = _daily_call_count(*key)
            result.append({
                **spec,
                "configured": provider_is_configured(spec["provider"]),
                "cooldown_until": self._cooldown_until(spec["provider"]),
                "daily_calls": calls,
                "daily_limit": limit,
                "rating": float(
                    ratings.get("{}/{}".format(*key), {}).get("rating", 1000)
                ),
                "quota_remaining": (
                    max(0, limit - calls) if limit is not None else None
                ),
                "active": (
                    provider_is_configured(spec["provider"])
                    and self._cooldown_until(spec["provider"]) <= time.time()
                    and (limit is None or calls < limit)
                ),
            })
        return result

    def route(self, difficulty, task="", paths=()):
        candidates = _provider_candidates(difficulty, _domain(task, paths))
        board = _read_json(self.leaderboard_path, {})
        eligible = []
        seen = set()
        domain = _domain(task, paths)
        if domain == "review" or difficulty <= 3:
            primary = "groq"
        elif difficulty <= 7:
            primary = "mistral"
        elif domain == "architecture":
            primary = "gemini"
        else:
            primary = "deepseek"
        for provider, model in candidates:
            if provider in seen:
                continue
            seen.add(provider)
            if not provider_is_configured(provider):
                continue
            if self._cooldown_until(provider) > time.time():
                continue
            rating = float(board.get(provider, {}).get("rating", 1000))
            domain_score = 1.35 if provider == primary else 1.0
            if domain == "code" and provider == "mistral":
                domain_score = max(domain_score, 1.1)
            if domain == "physics" and provider == "deepseek":
                domain_score = max(domain_score, 1.2)
            eligible.append((rating * domain_score, provider, model))
        if domain == "schema" and any(item[1] != "openai" for item in eligible):
            eligible = [item for item in eligible if item[1] != "openai"]
        if not eligible:
            raise RouterError("No configured, available provider is eligible for this task.")
        return max(eligible)[1:]


def check_api_keys(request_fn=None, max_calls=6, dry_run=False):
    """Validate configured credentials using non-generation model-list GET endpoints."""
    if not 0 <= int(max_calls) <= _MAX_CALLS:
        raise ValueError("max_calls must be between 0 and {}.".format(_MAX_CALLS))
    load_env()
    request_fn = request_fn or _http_json
    endpoints = {
        "groq": "https://api.groq.com/openai/v1/models",
        "mistral": "https://api.mistral.ai/v1/models",
        "deepseek": "https://api.deepseek.com/models",
        "openai": "https://api.openai.com/v1/models",
        "openrouter": "https://openrouter.ai/api/v1/models",
        "github": "https://models.github.ai/catalog/models",
        "nvidia": "https://integrate.api.nvidia.com/v1/models",
        "sambanova": "https://api.sambanova.ai/v1/models",
        "cerebras": "https://api.cerebras.ai/v1/models",
    }
    results = {}
    calls = 0
    for provider, env_name in KEY_NAMES.items():
        key = os.environ.get(env_name, "").strip()
        if not key:
            results[provider] = "skipped (unset)"
            continue
        if provider == "cloudflare" and not os.environ.get(
            "CLOUDFLARE_ACCOUNT_ID", ""
        ).strip():
            results[provider] = "skipped (CLOUDFLARE_ACCOUNT_ID unset)"
            continue
        if dry_run:
            results[provider] = "skipped (dry-run)"
            continue
        if calls >= int(max_calls):
            results[provider] = "skipped (max-calls reached)"
            continue
        if provider == "gemini":
            url = "https://generativelanguage.googleapis.com/v1beta/models?" + urllib.parse.urlencode({"key": key})
            headers = _auth_headers(provider, key)
        elif provider == "cloudflare":
            account_id = urllib.parse.quote(
                os.environ["CLOUDFLARE_ACCOUNT_ID"].strip(), safe=""
            )
            url = (
                "https://api.cloudflare.com/client/v4/accounts/"
                + account_id + "/ai/models"
            )
            headers = _auth_headers(provider, key)
        else:
            url = endpoints[provider]
            headers = _auth_headers(provider, key)
        calls += 1
        try:
            request_fn(url, None, headers, timeout=8)
            results[provider] = "ok"
        except urllib.error.HTTPError as error:
            results[provider] = "failed (HTTP {})".format(error.code)
        except RouterError:
            results[provider] = "failed (invalid response)"
        except (OSError, TimeoutError, urllib.error.URLError) as error:
            results[provider] = "failed ({})".format(type(error).__name__)
    return results


def _load_failures():
    return _read_json(FAILURES_PATH, {})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="*", default=[])
    parser.add_argument("--task", default="")
    parser.add_argument("--function")
    parser.add_argument("--ask", help="Send a prompt through the provider router.")
    parser.add_argument("--provider", choices=tuple(KEY_NAMES))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-calls", type=int, default=6)
    parser.add_argument("--check-keys", action="store_true")
    args = parser.parse_args(argv)
    try:
        router = AIRouter(args.dry_run, args.max_calls)
        if args.check_keys:
            for provider, result in check_api_keys(
                max_calls=args.max_calls, dry_run=args.dry_run
            ).items():
                print("{}: {}".format(provider, result))
            return 0
        score = router.analyze(args.files, args.task, args.function, _load_failures())
        print("Difficulty D={}: {}".format(
            score, "Easy" if score <= 3 else "Medium" if score <= 7 else "Hard"
        ))
        if args.ask:
            if args.dry_run:
                print("Dry run: provider call skipped.")
                return 0
            provider, model = router.route(score, args.task, args.files)
            print(router.ask(args.ask, args.task, score, _domain(args.task, args.files), provider))
            print("Provider: {} ({})".format(provider, model))
        return 0
    except (RouterError, ValueError) as error:
        parser.exit(1, "ai_router.py: {}\n".format(error))


if __name__ == "__main__":
    raise SystemExit(main())

def format_usage_summary() -> str:
    leaderboard = _read_json(ROOT / "runs" / "ai_leaderboard.json", {})
    elos = {}
    for entry in leaderboard.get("models", []):
        provider = entry.get("provider", "")
        model = entry.get("model", "")
        elo = entry.get("elo")
        if provider and model and elo is not None:
            elos[(provider, model)] = elo

    rows = []
    for (provider, model), stats in sorted(_USAGE_STATS.items()):
        calls = stats.get("calls", 0)
        prompt_tokens = stats.get("prompt_tokens", 0)
        completion_tokens = stats.get("completion_tokens", 0)
        total_tokens = stats.get("total_tokens", 0)
        elo = elos.get((provider, model), "-")
        rows.append((provider, model, calls, prompt_tokens, completion_tokens, total_tokens, elo))

    if not rows:
        return "No usage stats recorded."

    headers = ["Provider", "Model", "Calls", "Prompt Tokens", "Completion Tokens", "Total Tokens", "ELO"]
    str_rows = [
        [str(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]), str(r[5]), str(r[6])]
        for r in rows
    ]

    col_widths = [len(h) for h in headers]
    for row in str_rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(val))

    def fmt_row(r):
        return "  ".join(val.ljust(col_widths[i]) if i < 2 else val.rjust(col_widths[i]) for i, val in enumerate(r))

    header_line = fmt_row(headers)
    separator_line = "  ".join("-" * w for w in col_widths)
    lines = [header_line, separator_line] + [fmt_row(r) for r in str_rows]
    return "\n".join(lines)

