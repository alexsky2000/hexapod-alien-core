"""Standard-library multi-provider router and deterministic task difficulty scorer."""

import argparse
import ast
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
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
_MAX_CALLS = 6
_COOLDOWN_SECONDS = 60
_AUTH_COOLDOWN_SECONDS = 24 * 60 * 60
_USAGE_STATS = {}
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
    "groq": ("llama-3.3-70b-versatile", "qwen-2.5-coder-32b"),
    "mistral": ("codestral-latest",),
    "deepseek": ("deepseek-chat", "deepseek-reasoner"),
    "gemini": (
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemma-3-27b-it",
    ),
    "openai": ("gpt-4o-mini",),
    "openrouter": ("openrouter/free",),
}
KEY_NAMES = {
    "groq": "GROQ_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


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
        order = ["groq", "mistral", "gemini", "openrouter"]
    elif difficulty <= 7:
        order = ["mistral", "groq", "deepseek", "gemini", "openrouter"]
    else:
        order = (["gemini", "deepseek", "mistral", "groq", "openrouter"]
                 if domain == "architecture"
                 else ["deepseek", "gemini", "mistral", "groq", "openrouter"])
    if domain == "review":
        order = ["groq", "deepseek", "mistral", "gemini", "openrouter"]
    models = {
        "groq": [PROVIDER_MODELS["groq"][0], PROVIDER_MODELS["groq"][1]],
        "mistral": list(PROVIDER_MODELS["mistral"]),
        "deepseek": list(PROVIDER_MODELS["deepseek"]),
        "gemini": ["gemini-3.5-flash-lite", "gemma-3-27b-it"],
        "openrouter": list(PROVIDER_MODELS["openrouter"]),
        "openai": list(PROVIDER_MODELS["openai"]),
    }
    if difficulty >= 8 and domain == "architecture":
        models["gemini"] = [
            "gemini-3.8-flash", "gemini-3.6-flash",
            "gemini-3.5-flash-lite", "gemma-3-27b-it",
        ]
    if difficulty >= 8 and domain == "physics":
        models["deepseek"] = ["deepseek-reasoner", "deepseek-chat"]
    candidates = [(provider, model) for provider in order for model in models[provider]]
    if domain == "schema":
        candidates.extend(("openai", model) for model in models["openai"])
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
    base = {
        "groq": "https://api.groq.com/openai/v1",
        "mistral": "https://api.mistral.ai/v1",
        "deepseek": "https://api.deepseek.com",
        "openai": "https://api.openai.com/v1",
        "openrouter": "https://openrouter.ai/api/v1",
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


class AIRouter:
    def __init__(self, dry_run=False, max_calls=6, cache_path=CACHE_PATH,
                 cooldown_path=COOLDOWN_PATH, leaderboard_path=LEADERBOARD_PATH,
                 request_fn=None):
        if not 0 <= int(max_calls) <= _MAX_CALLS:
            raise ValueError("max_calls must be between 0 and 6.")
        load_env()
        self.dry_run = bool(dry_run)
        self.max_calls = int(max_calls)
        self.calls = 0
        self.cache_path = Path(cache_path)
        self.cooldown_path = Path(cooldown_path)
        self.leaderboard_path = Path(leaderboard_path)
        self.request_fn = request_fn or _http_json

    def _cache_key(self, context, prompt, system_instruction=None, max_tokens=None,
                   expected_patch_target=None, allow_handoff=False):
        context_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()
        key_material = json.dumps(
            [
                context_hash, prompt, system_instruction, max_tokens,
                expected_patch_target, allow_handoff,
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
            states[provider] = time.time() + duration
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
        key = os.environ.get(KEY_NAMES[provider], "").strip()
        if not key:
            raise RouterError("Provider key is not configured.")
        with _STATE_LOCK:
            if self.calls >= self.max_calls:
                raise RouterError("Maximum provider call limit reached.")
            self.calls += 1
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
            if error.code in (401, 402):
                self._put_cooldown(provider, _AUTH_COOLDOWN_SECONDS)
            elif error.code in (429, 503):
                self._put_cooldown(provider)
            raise RouterError("Provider returned HTTP {}.".format(error.code)) from None
        except (TimeoutError, urllib.error.URLError, OSError) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, (TimeoutError,)):
                self._put_cooldown(provider)
            raise RouterError("Provider request failed ({}).".format(type(reason).__name__)) from None
        answer = _extract_response(provider, data)
        _record_usage(provider, model, data)
        return answer

    def ask(self, prompt, context="", difficulty=5, domain="general",
            preferred_provider=None, preferred_model=None, candidate_override=None,
            timeout=8, system_instruction=None, max_tokens=2048,
            expected_patch_target=None, allow_handoff=False):
        cache_key = self._cache_key(
            context, prompt, system_instruction, max_tokens, expected_patch_target,
            allow_handoff,
        )
        cached = self._cached(cache_key)
        if cached and (
            expected_patch_target is None
            or _is_valid_patch_response(
                cached["text"], expected_patch_target, allow_handoff
            )
        ):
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
            candidates = [(preferred_provider, preferred_model)] + [
                pair for pair in candidates
                if pair != (preferred_provider, preferred_model)
            ]
        failures = []
        invalid_patch_providers = set()
        for provider, model in candidates:
            if provider in invalid_patch_providers:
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
                    invalid_patch_providers.add(provider)
                    failures.append(
                        "{}: response did not contain a valid patch for {!r}".format(
                            provider, expected_patch_target
                        )
                    )
                    continue
                self._cache(cache_key, provider, model, answer)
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
                        ("groq", "llama-3.1-8b-instant"),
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
            if not os.environ.get(KEY_NAMES[provider], "").strip():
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
        raise ValueError("max_calls must be between 0 and 6.")
    load_env()
    request_fn = request_fn or _http_json
    endpoints = {
        "groq": "https://api.groq.com/openai/v1/models",
        "mistral": "https://api.mistral.ai/v1/models",
        "deepseek": "https://api.deepseek.com/models",
        "openai": "https://api.openai.com/v1/models",
        "openrouter": "https://openrouter.ai/api/v1/models",
    }
    results = {}
    calls = 0
    for provider, env_name in KEY_NAMES.items():
        key = os.environ.get(env_name, "").strip()
        if not key:
            results[provider] = "skipped (unset)"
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

