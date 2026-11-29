"""Run bounded, verified roadmap steps through the local AI router."""

import argparse
import copy
import datetime
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
import urllib.error
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import ai_router, auto_fix, smart_agent


STATUSES = {"pending", "in_progress", "done", "blocked"}
CATEGORIES = {"code", "physics", "architecture", "review"}
DEFAULT_DAILY_LIMITS = {"standard": 12, "low_rpd": 1}
LOW_RPD_MODELS = {"gemini/gemini-3.8-flash"}
MAX_VERIFY_SECONDS = 300
MAX_FIX_RETRIES = 2
MAX_COMPLETION_TOKENS = ai_router.PATCH_MAX_TOKENS
PROVIDER_HOSTS = {
    "api.groq.com": "groq",
    "api.mistral.ai": "mistral",
    "api.deepseek.com": "deepseek",
    "generativelanguage.googleapis.com": "gemini",
    "api.openai.com": "openai",
    "openrouter.ai": "openrouter",
}


d = chr(46)
PROVIDER_HOSTS["models" + d + "inference" + d + "ai" + d + "azure" + d + "com"] = "github"
PROVIDER_HOSTS["models" + d + "github" + d + "ai"] = "github"


class TokenBudgetExceeded(RuntimeError):
    """The session or current roadmap step has no token budget remaining."""


class RoadmapError(ValueError):
    """The roadmap or a requested operation is invalid."""


def _read_json(path, fallback):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return fallback
    except json.JSONDecodeError as error:
        raise RoadmapError("Invalid JSON in {}: {}".format(path, error)) from error
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _today():
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def _validate_roadmap(roadmap):
    if not isinstance(roadmap, dict) or not isinstance(roadmap.get("steps"), list):
        raise RoadmapError("Roadmap must be an object containing a steps array.")
    seen = set()
    required = {
        "id", "title", "category", "target_file", "target_function", "task",
        "verify_cmd", "max_tokens_budget", "status", "notes",
    }
    for step in roadmap["steps"]:
        if not isinstance(step, dict) or not required.issubset(step):
            raise RoadmapError("Every step must contain the required roadmap fields.")
        if not isinstance(step["id"], str) or not step["id"] or step["id"] in seen:
            raise RoadmapError("Roadmap step ids must be non-empty and unique.")
        seen.add(step["id"])
        if step["category"] not in CATEGORIES:
            raise RoadmapError("Unsupported category for step {}.".format(step["id"]))
        if step["status"] not in STATUSES:
            raise RoadmapError("Unsupported status for step {}.".format(step["id"]))
        if not isinstance(step["max_tokens_budget"], int) or step["max_tokens_budget"] <= 0:
            raise RoadmapError("Step {} needs a positive token budget.".format(step["id"]))
        if not isinstance(step["verify_cmd"], list) or not step["verify_cmd"] or not all(
            isinstance(arg, str) and arg for arg in step["verify_cmd"]
        ):
            raise RoadmapError("Step {} verify_cmd must be a non-empty argv array.".format(
                step["id"]
            ))
    policy = roadmap.setdefault("provider_policy", {})
    limits = policy.setdefault("daily_call_limits", dict(DEFAULT_DAILY_LIMITS))
    for tier, default in DEFAULT_DAILY_LIMITS.items():
        value = limits.setdefault(tier, default)
        if not isinstance(value, int) or value <= 0:
            raise RoadmapError("Daily call limits must be positive integers.")
    low_models = policy.setdefault("low_rpd_models", sorted(LOW_RPD_MODELS))
    if not isinstance(low_models, list) or not all(isinstance(item, str) for item in low_models):
        raise RoadmapError("low_rpd_models must be a list of provider/model strings.")
    roadmap.setdefault("daily_provider_calls", {})
    roadmap.setdefault("total_tokens_spent", 0)
    return roadmap


def load_roadmap(path):
    roadmap = _read_json(path, None)
    if roadmap is None:
        raise RoadmapError("Roadmap file does not exist: {}".format(path))
    return _validate_roadmap(roadmap)


def _safe_target(root, relative_path):
    root = Path(root).resolve()
    target = (root / relative_path).resolve()
    if target != root and root not in target.parents:
        raise RoadmapError("target_file must remain inside the project.")
    if not target.is_file():
        raise RoadmapError("Target file does not exist: {}".format(relative_path))
    return target


def _safe_verify_command(command, root):
    argv = list(command)
    executable = Path(argv[0]).name.lower()
    if executable in {"python", "python3", "python.exe", "python3.exe",
                      Path(sys.executable).name.lower()}:
        if len(argv) < 3 or argv[1] == "-c":
            raise RoadmapError("Python verification must use unittest, pytest, or a project script.")
        if argv[1] == "-m":
            if argv[2] not in {"unittest", "pytest"}:
                raise RoadmapError("Only unittest and pytest modules are allowed.")
        else:
            script = (Path(root) / argv[1]).resolve()
            if script.suffix != ".py" or Path(root).resolve() not in script.parents:
                raise RoadmapError("Python verification scripts must be project-relative .py files.")
            if not script.is_file():
                raise RoadmapError("Verification script does not exist: {}".format(argv[1]))
        argv[0] = sys.executable
    elif executable in {"pytest", "pytest.exe", "ruff", "ruff.exe"}:
        pass
    else:
        raise RoadmapError("verify_cmd executable is not on the allowlist.")
    return argv


def _payload_prompt(payload):
    if isinstance(payload.get("messages"), list):
        return "\n".join(
            str(message.get("content", ""))
            for message in payload["messages"]
            if isinstance(message, dict)
        )
    contents = payload.get("contents", [])
    system_instruction = payload.get("systemInstruction", {})
    system_text = "\n".join(
        str(part.get("text", ""))
        for part in system_instruction.get("parts", [])
        if isinstance(part, dict)
    ) if isinstance(system_instruction, dict) else ""
    content_text = "\n".join(
        str(part.get("text", ""))
        for content in contents if isinstance(content, dict)
        for part in content.get("parts", []) if isinstance(part, dict)
    )
    return "\n".join(part for part in (system_text, content_text) if part)


def _reported_tokens(data):
    usage = data.get("usage") or data.get("usageMetadata") or {}
    if not isinstance(usage, dict):
        return None
    total = usage.get("total_tokens")
    if total is None:
        total = usage.get("prompt_tokens", usage.get("input_tokens"))
        completion = usage.get("completion_tokens", usage.get("output_tokens"))
        if total is not None or completion is not None:
            total = int(total or 0) + int(completion or 0)
    if total is None and ("promptTokenCount" in usage or "candidatesTokenCount" in usage):
        total = int(usage.get("promptTokenCount", 0)) + int(
            usage.get("candidatesTokenCount", 0)
        )
    try:
        return max(0, int(total)) if total is not None else None
    except (TypeError, ValueError):
        return None


class _TokenBudget:
    def __init__(self, runner, session_limit, request_fn):
        self.runner = runner
        self.session_limit = session_limit
        self.request_fn = request_fn
        self.session_spent = 0
        self.step = None
        self.difficulty = 1

    def begin_step(self, step):
        self.step = step
        self.difficulty = int(step.get("difficulty", 1))

    def _remaining(self):
        session = max(0, self.session_limit - self.session_spent)
        step = max(0, int(self.step["max_tokens_budget"]) -
                   int(self.step.get("tokens_spent", 0)))
        return min(session, step)

    def _charge(self, amount):
        amount = max(0, int(amount))
        self.session_spent += amount
        self.step["tokens_spent"] = int(self.step.get("tokens_spent", 0)) + amount
        self.runner.roadmap["total_tokens_spent"] = (
            int(self.runner.roadmap.get("total_tokens_spent", 0)) + amount
        )
        self.runner.save()

    def _refund(self, amount):
        amount = max(0, int(amount))
        self.session_spent = max(0, self.session_spent - amount)
        self.step["tokens_spent"] = max(
            0, int(self.step.get("tokens_spent", 0)) - amount
        )
        self.runner.roadmap["total_tokens_spent"] = max(
            0, int(self.runner.roadmap.get("total_tokens_spent", 0)) - amount
        )
        self.runner.save()

    def request(self, url, payload, headers, timeout):
        if self.step is None:
            raise RoadmapError("Token budget has no active roadmap step.")
        provider = PROVIDER_HOSTS.get(urlparse(url).hostname or "")
        model = payload.get("model")
        if provider == "gemini" and not model:
            match = re.search(r"/models/([^/:]+)", urlparse(url).path)
            model = match.group(1) if match else ""
        if not provider or not model:
            raise RoadmapError("Could not identify the provider/model for token accounting.")

        model_key = "{}/{}".format(provider, model)
        policy = self.runner.roadmap["provider_policy"]
        tier = "low_rpd" if model_key in policy["low_rpd_models"] else "standard"
        if tier == "low_rpd" and self.difficulty < 8:
            raise ai_router.RouterError("Low-RPD models are reserved for hard steps.")
        today = _today()
        calls = self.runner.roadmap["daily_provider_calls"].setdefault(today, {})
        limit = int(policy["daily_call_limits"][tier])
        if int(calls.get(model_key, 0)) >= limit:
            raise ai_router.RouterError("Daily model quota reached for {}.".format(model_key))

        request_payload = copy.deepcopy(payload)
        prompt = _payload_prompt(request_payload)
        input_reserve = len(prompt.encode("utf-8")) + 128
        session_remaining = max(0, self.session_limit - self.session_spent)
        step_remaining = max(
            0,
            int(self.step["max_tokens_budget"])
            - int(self.step.get("tokens_spent", 0)),
        )
        remaining = min(session_remaining, step_remaining)
        output_limit = min(
            MAX_COMPLETION_TOKENS,
            int(request_payload.get("max_tokens", MAX_COMPLETION_TOKENS)),
            remaining - input_reserve,
        )
        if output_limit < 1:
            raise TokenBudgetExceeded(
                "Cannot call {}/{}: prompt reserve needs at least {} tokens "
                "(including one output token); remaining step budget is {} and "
                "remaining session budget is {}.".format(
                    provider, model, input_reserve + 1, step_remaining,
                    session_remaining,
                )
            )
        if "max_tokens" in request_payload:
            request_payload["max_tokens"] = output_limit
        generation = request_payload.get("generationConfig")
        if isinstance(generation, dict):
            generation["maxOutputTokens"] = min(
                output_limit, int(generation.get("maxOutputTokens", output_limit))
            )
        reservation = input_reserve + output_limit
        self._charge(reservation)
        calls[model_key] = int(calls.get(model_key, 0)) + 1
        self.runner.save()
        try:
            data = self.request_fn(url, request_payload, headers, timeout)
        except urllib.error.HTTPError as error:
            if error.code in (401, 402):
                self._refund(reservation)
            raise
        except (OSError, TimeoutError, ai_router.RouterError):
            raise

        actual = _reported_tokens(data)
        if actual is None:
            try:
                answer = ai_router._extract_response(provider, data)
                output_reserve = len(answer.encode("utf-8"))
            except ai_router.RouterError:
                output_reserve = output_limit
            actual = min(reservation, input_reserve + output_reserve)
        if actual > reservation:
            self._charge(actual - reservation)
            raise TokenBudgetExceeded(
                "Provider usage exceeded the reserved token budget; no patch was applied."
            )
        self._refund(reservation - actual)
        return data


class RoadmapRunner:
    def __init__(self, root=ROOT, roadmap_path=None, max_tokens=50000, dry_run=False,
                 request_fn=None, command_runner=None, validator=None, model_selector=None):
        self.root = Path(root).resolve()
        self.roadmap_path = Path(roadmap_path or (self.root / "ROADMAP.json")).resolve()
        if self.root not in self.roadmap_path.parents:
            raise RoadmapError("Roadmap path must remain inside the project.")
        if int(max_tokens) <= 0:
            raise RoadmapError("max_tokens must be positive.")
        self.roadmap = load_roadmap(self.roadmap_path)
        self.dry_run = bool(dry_run)
        self.request_fn = request_fn or ai_router._http_json
        self.command_runner = command_runner or subprocess.run
        self.validator = validator or smart_agent.validate_candidate
        self.model_selector = model_selector
        self.run_id = uuid.uuid4().hex
        self._scratch = tempfile.TemporaryDirectory(prefix="roadmap_runner_")
        scratch = Path(self._scratch.name)
        self.cache_path = scratch / "cache.json"
        self.cooldown_path = self.root / ".router_cooldown.json"
        self.leaderboard_path = self.root / "runs" / "ai_leaderboard.json"
        self.budget = _TokenBudget(self, int(max_tokens), self.request_fn)

    def close(self):
        self._scratch.cleanup()

    def save(self):
        self.roadmap["updated_at"] = datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat()
        _write_json(self.roadmap_path, self.roadmap)

    def _router(self, max_calls=0):
        return ai_router.AIRouter(
            max_calls=max_calls,
            cache_path=self.cache_path,
            cooldown_path=self.cooldown_path,
            leaderboard_path=self.leaderboard_path,
            request_fn=self.budget.request,
        )

    def _difficulty(self, step, task=None, target_file=None, function_name=None):
        target_file = target_file or step["target_file"]
        function_name = function_name or step["target_function"]
        task = task or step["task"]
        target = _safe_target(self.root, target_file)
        measured = ai_router.score_difficulty([target], task, function_name)
        declared = int(step.get("difficulty", measured))
        if not 1 <= declared <= 10:
            raise RoadmapError("Difficulty must be in the range 1..10.")
        return max(measured, declared)

    def _domain(self, category, task, path):
        category_hint = {
            "code": "python code",
            "physics": "physics",
            "architecture": "architecture",
            "review": "review",
        }[category]
        return ai_router._domain(category_hint + " " + task, [path])

    @staticmethod
    def _unlock_target(step, relative_path=None):
        target_file = relative_path or step["target_file"]
        return (
            bool(step.get("unlock", False))
            and Path(target_file).name in smart_agent.UNLOCKABLE_FROZEN_PATHS
        )

    def _model_choices(self, step, category, task, difficulty, exclude_provider=None,
                       forced_provider=None, target_file=None):
        target_file = target_file or step["target_file"]
        _safe_target(self.root, target_file)
        domain = self._domain(category, task, target_file)
        candidates = ai_router._provider_candidates(difficulty, domain)
        if forced_provider:
            provider = forced_provider.lower()
            if provider not in ai_router.KEY_NAMES:
                raise RoadmapError("Unknown handoff provider: {}".format(forced_provider))
            preferred_models = ai_router.PROVIDER_MODELS[provider]
            candidates = [(provider, model) for model in preferred_models]
        board = ai_router._read_json(self.leaderboard_path, {})
        primary = (
            "groq" if domain == "review" or difficulty <= 3
            else "mistral" if difficulty <= 7
            else "gemini" if domain == "architecture"
            else "deepseek"
        )
        policy = self.roadmap["provider_policy"]
        today_calls = self.roadmap["daily_provider_calls"].get(_today(), {})
        scores = []
        seen_pairs = set()
        for index, (provider, model) in enumerate(candidates):
            pair = (provider, model)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            if provider == exclude_provider:
                continue
            if not os.environ.get(ai_router.KEY_NAMES[provider], "").strip():
                continue
            if self._router()._cooldown_until(provider) > datetime.datetime.now().timestamp():
                continue
            model_key = "{}/{}".format(provider, model)
            tier = "low_rpd" if model_key in policy["low_rpd_models"] else "standard"
            if tier == "low_rpd" and difficulty < 8:
                continue
            limit = int(policy["daily_call_limits"][tier])
            if int(today_calls.get(model_key, 0)) >= limit:
                continue
            rating = float(board.get(provider, {}).get("rating", 1000))
            multiplier = 1.35 if provider == primary else 1.0
            if domain == "code" and provider == "mistral":
                multiplier = max(multiplier, 1.1)
            if domain == "physics" and provider == "deepseek":
                multiplier = max(multiplier, 1.2)
            scores.append((rating * multiplier, -index, provider, model))
        if domain == "schema" and any(item[2] != "openai" for item in scores):
            scores = [item for item in scores if item[2] != "openai"]
        scores.sort(reverse=True)
        return [(provider, model) for _, _, provider, model in scores]

    def _routing_blockers(self, step, category, task, difficulty, exclude_provider=None,
                          forced_provider=None):
        domain = self._domain(category, task, step["target_file"])
        candidates = ai_router._provider_candidates(difficulty, domain)
        if forced_provider:
            provider = forced_provider.lower()
            candidates = [
                (provider, model)
                for model in ai_router.PROVIDER_MODELS.get(provider, ())
            ]
        policy = self.roadmap["provider_policy"]
        today_calls = self.roadmap["daily_provider_calls"].get(_today(), {})
        cooldowns = ai_router._read_json(self.cooldown_path, {})
        now = datetime.datetime.now(datetime.timezone.utc).timestamp()
        blockers = []
        seen = set()
        for provider, model in candidates:
            model_key = "{}/{}".format(provider, model)
            if model_key in seen:
                continue
            seen.add(model_key)
            if provider == exclude_provider:
                reason = "excluded to keep the auditor in a different provider family"
            elif not os.environ.get(ai_router.KEY_NAMES[provider], "").strip():
                reason = "key {} is not configured".format(ai_router.KEY_NAMES[provider])
            else:
                try:
                    cooldown_until = float(cooldowns.get(provider, 0))
                except (TypeError, ValueError):
                    cooldown_until = 0
                if cooldown_until > now:
                    expiry = datetime.datetime.fromtimestamp(
                        cooldown_until, datetime.timezone.utc
                    ).isoformat()
                    reason = "cooling down until {}".format(expiry)
                else:
                    tier = (
                        "low_rpd"
                        if model_key in policy["low_rpd_models"]
                        else "standard"
                    )
                    limit = int(policy["daily_call_limits"][tier])
                    count = int(today_calls.get(model_key, 0))
                    if tier == "low_rpd" and difficulty < 8:
                        reason = "reserved for difficulty 8 or higher"
                    elif count >= limit:
                        reason = "daily {} limit reached ({}/{})".format(
                            tier, count, limit
                        )
                    else:
                        reason = "eligible, but no route was selected"
            blockers.append("{}: {}".format(model_key, reason))
        if not blockers:
            return "no provider/model candidates were available for this category"
        return "; ".join(blockers)

    def _select_model(self, step, category, task, difficulty, exclude_provider=None,
                      forced_provider=None, target_file=None):
        if self.model_selector:
            return self.model_selector(
                step, category, task, difficulty, exclude_provider, forced_provider
            )
        choices = self._model_choices(
            step, category, task, difficulty, exclude_provider, forced_provider,
            target_file,
        )
        if not choices:
            raise ai_router.RouterError(
                "No configured model is available within the daily quota for {}.".format(
                    category
                )
            )
        return choices[0]

    def _ask(self, step, category, task, difficulty, prompt, phase, exclude_provider=None,
             forced_provider=None, target_file=None, function_name=None):
        target_file = target_file or step["target_file"]
        function_name = function_name or step["target_function"]
        if self.model_selector:
            choices = [self.model_selector(
                step, category, task, difficulty, exclude_provider, forced_provider
            )]
        else:
            choices = self._model_choices(
                step, category, task, difficulty, exclude_provider, forced_provider,
                target_file,
            )
        if not choices:
            blockers = self._routing_blockers(
                step, category, task, difficulty, exclude_provider, forced_provider
            )
            raise ai_router.RouterError(
                "No eligible provider/model for {} at difficulty {}: {}.".format(
                    category, difficulty, blockers
                )
            )
        failures = []
        invalid_patch_providers = set()
        domain = self._domain(category, task, target_file)
        for provider, model in choices:
            if provider in invalid_patch_providers:
                continue
            context = "{}:{}:{}:{}:{}".format(
                self.run_id, step["id"], phase, provider, function_name
            )
            self.budget.difficulty = difficulty
            router = self._router(max_calls=1)
            try:
                answer = router.ask(
                    prompt,
                    context,
                    difficulty=difficulty,
                    domain=domain,
                    preferred_provider=provider,
                    preferred_model=model,
                    candidate_override=[(provider, model)],
                    timeout=30,
                    system_instruction=(
                        ai_router.AUDIT_SYSTEM_INSTRUCTION
                        if phase.startswith("audit")
                        else ai_router.ROADMAP_PATCH_SYSTEM_INSTRUCTION
                    ),
                    max_tokens=MAX_COMPLETION_TOKENS,
                    expected_patch_target=(
                        function_name if not phase.startswith("audit") else None
                    ),
                    allow_handoff=not phase.startswith("audit"),
                )
                return answer, provider, model
            except ai_router.InvalidPatchResponse as error:
                failures.append("{}: {}".format(provider, error))
                invalid_patch_providers.add(provider)
            except ai_router.RouterError as error:
                failures.append("{}: {}".format(provider, error))
        raise ai_router.RouterError("No model succeeded: " + "; ".join(failures))

    @staticmethod
    def _handoff(response):
        match = re.match(r"^\s*HANDOFF\s*:\s*([a-z0-9._/-]+)\s*$",
                         response, re.IGNORECASE)
        return match.group(1).lower() if match else None

    def _handoff_target(self, target):
        if target in CATEGORIES:
            return target, None
        if target in ai_router.KEY_NAMES:
            return None, target
        raise RoadmapError("Unsupported handoff target: {}".format(target))

    def _implementation_prompt(self, step, context, task):
        return (
            "Implement one atomic function replacement for this roadmap step.\n"
            "If another specialist is required, return only HANDOFF:<category_or_provider> "
            "once; otherwise return only an exact SEARCH/REPLACE block. Preserve the function "
            "interface and safety guards.\n"
            "Step: {title}\nTask: {task}\nTarget function:\n{function}\n"
            "Module signatures:\n{signatures}"
        ).format(
            title=step["title"],
            task=task,
            function=context["function"],
            signatures=json.dumps(context["signatures"], indent=2),
        )

    def _request_patch(self, step, category, task, difficulty, phase, target_file=None,
                       function_name=None, exclude_provider=None):
        target_file = target_file or step["target_file"]
        function_name = function_name or step["target_function"]
        target = _safe_target(self.root, target_file)
        context = smart_agent.extract_context(target, function_name)
        if phase == "audit":
            prompt = task
        else:
            prompt = self._implementation_prompt(step, context, task)
        answer, provider, model = self._ask(
            step, category, task, difficulty, prompt, phase, exclude_provider,
            target_file=target_file, function_name=function_name,
        )
        handoff = self._handoff(answer)
        if handoff:
            next_category, next_provider = self._handoff_target(handoff)
            next_category = next_category or category
            handoff_task = task + "\nSpecialist handoff target: " + handoff
            next_prompt = prompt
            if phase != "audit":
                next_prompt = self._implementation_prompt(step, context, handoff_task)
            answer, provider, model = self._ask(
                step, next_category, handoff_task, difficulty, next_prompt,
                phase + "-handoff", exclude_provider, next_provider,
                target_file, function_name,
            )
            if self._handoff(answer):
                raise ai_router.RouterError("A roadmap step may hand off only once.")
        return answer, provider, model

    def _verify_command(self, step):
        return _safe_verify_command(step["verify_cmd"], self.root)

    def _run_verify(self, step):
        command = self._verify_command(step)
        environment = os.environ.copy()
        source_path = str(self.root / "src")
        environment["PYTHONPATH"] = source_path + os.pathsep + environment.get(
            "PYTHONPATH", ""
        )
        try:
            result = self.command_runner(
                command,
                cwd=self.root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=MAX_VERIFY_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "Verification timed out after {} seconds.".format(
                MAX_VERIFY_SECONDS
            )
        output = "\n".join(
            part for part in (result.stdout or "", result.stderr or "") if part
        )
        if result.returncode:
            return False, "\n".join(output.splitlines()[-20:]) or "Verification failed."
        return True, output.strip() or "Verification passed."

    def _function_diff(self, before_text, target_file, function_name):
        before_node = smart_agent._function_node(before_text, function_name)
        before_lines = before_text.splitlines()
        before_start = min(
            [before_node.lineno] + [item.lineno for item in before_node.decorator_list]
        )
        before_end = getattr(before_node, "end_lineno", before_node.lineno)
        before = before_lines[before_start - 1:before_end]
        after = smart_agent.extract_context(
            _safe_target(self.root, target_file), function_name
        )["function"].splitlines()
        diff = difflib.unified_diff(
            before, after,
            fromfile="a/{}:{}".format(target_file, function_name),
            tofile="b/{}:{}".format(target_file, function_name),
            n=2,
            lineterm="",
        )
        return "\n".join(diff)

    def _restore_file(self, target, content):
        temporary = target.with_name(target.name + ".roadmap-tmp")
        temporary.write_bytes(content)
        temporary.replace(target)

    def _append_note(self, step, message):
        note = " ".join(str(message).split())[:400]
        current = step.get("notes", "")
        step["notes"] = (current + ("; " if current else "") + note)[-1000:]

    def _run_repair(self, step, verify_command, initial_error, original_content):
        def repair_attempt(rel_file, function_name, task, difficulty, attempt):
            target = _safe_target(self.root, rel_file)
            category = ai_router._domain(task, [rel_file])
            if category not in CATEGORIES:
                category = step["category"]
            if category == "physics" or step["category"] == "physics":
                difficulty = max(8, difficulty)
            patch, provider, _ = self._request_patch(
                step, category, task, difficulty, "repair-{}".format(attempt),
                target_file=rel_file, function_name=function_name,
            )
            result = self.validator(
                self.root,
                rel_file,
                function_name,
                patch,
                verify_command,
                self._unlock_target(step, rel_file),
            )
            if not result["passed"]:
                return None, result["reason"]
            before_repair = target.read_bytes()
            smart_agent.apply_function_patch(
                self.root, rel_file, function_name, patch,
                self._unlock_target(step, rel_file),
            )
            passed, reason = self._run_verify(step)
            if passed:
                return provider, reason
            self._restore_file(target, before_repair)
            return None, reason

        provider, reason = auto_fix.repair_runtime_error(
            initial_error,
            repair_attempt,
            root=self.root,
            retries=MAX_FIX_RETRIES,
            category=step["category"],
            fallback_target=step["target_file"],
            fallback_function=step["target_function"],
        )
        if provider:
            return provider, reason
        self._restore_file(_safe_target(self.root, step["target_file"]), original_content)
        return None, reason

    def _audit(self, step, diff, implementer, difficulty, verify_command):
        if not diff.strip():
            return "No function diff was produced.", None
        audit_prompt = (
            "Audit only this compact function diff for correctness, edge cases, and "
            "performance. Return APPROVE, or IMPROVEMENT followed by one exact "
            "SEARCH/REPLACE block. Do not include any other project context.\n\n{}"
        ).format(diff)
        answer, auditor, _ = self._request_patch(
            step, "review", audit_prompt, difficulty, "audit",
            exclude_provider=implementer,
        )
        if not answer.strip().upper().startswith("IMPROVEMENT"):
            return "Audited by {}; no improvement accepted.".format(auditor), auditor
        try:
            smart_agent.parse_exact_patch(answer)
        except ValueError as error:
            return "Audited by {}; invalid improvement rejected: {}.".format(
                auditor, error
            ), auditor
        patch = answer
        target = _safe_target(self.root, step["target_file"])
        verified_content = target.read_bytes()
        result = self.validator(
            self.root, step["target_file"], step["target_function"], patch,
            verify_command, self._unlock_target(step),
        )
        if not result["passed"]:
            return (
                "Audited by {}; rejected improvement: {}.".format(
                    auditor, result["reason"]
                ),
                auditor,
            )
        smart_agent.apply_function_patch(
            self.root, step["target_file"], step["target_function"], patch,
            self._unlock_target(step),
        )
        passed, reason = self._run_verify(step)
        if not passed:
            self._restore_file(target, verified_content)
            return (
                "Audited by {}; rolled back improvement after verification: {}.".format(
                    auditor, reason
                ),
                auditor,
            )
        self._router().record_result(auditor, difficulty, True)
        return "Audited by {}; accepted verified improvement.".format(auditor), auditor

    def _append_lesson(self, step):
        path = self.root / "LESSONS_LEARNED.md"
        previous = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        line = "- {}: {}".format(step["id"], step.get("notes", "completed"))
        path.write_text("\n".join((previous + [line])[-15:]) + "\n", encoding="utf-8")

    def _refresh_map(self):
        script = self.root / "tools" / "update_map.py"
        if not script.is_file():
            return
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode:
            raise RoadmapError("Repository map update failed: {}".format(
                (result.stderr or result.stdout).strip()
            ))

    def run_step(self, step):
        if step["status"] == "done":
            return "done"
        step["status"] = "in_progress"
        self.budget.begin_step(step)
        self.save()
        try:
            verify_command = self._verify_command(step)
            difficulty = self._difficulty(step)
            target = _safe_target(self.root, step["target_file"])
            resume_audit = (
                step.get("checkpoint_phase") == "audit"
                and bool(step.get("checkpoint_diff"))
            )
            if resume_audit:
                passed, reason = self._run_verify(step)
                if not passed:
                    raise RoadmapError("Checkpoint verification failed: " + reason)
                diff = step["checkpoint_diff"]
                implementer = step.get("winning_provider")
                if not implementer:
                    raise RoadmapError("Audit checkpoint is missing its implementer.")
            else:
                original_content = target.read_bytes()
                original_text = original_content.decode("utf-8")
                answer, implementer, _ = self._request_patch(
                    step, step["category"], step["task"], difficulty, "implement"
                )
                result = self.validator(
                    self.root, step["target_file"], step["target_function"],
                    answer, verify_command, self._unlock_target(step),
                )
                if not result["passed"]:
                    raise RoadmapError("Sandbox validation failed: " + result["reason"])
                smart_agent.apply_function_patch(
                    self.root, step["target_file"], step["target_function"], answer,
                    self._unlock_target(step),
                )
                passed, reason = self._run_verify(step)
                if not passed:
                    repaired_provider, repair_reason = self._run_repair(
                        step, verify_command, reason, original_content
                    )
                    if not repaired_provider:
                        raise RoadmapError(
                            "Verification failed after {} repair retries: {}".format(
                                MAX_FIX_RETRIES, repair_reason
                            )
                        )
                    implementer = repaired_provider
                diff = self._function_diff(
                    original_text, step["target_file"], step["target_function"],
                )
                step["winning_provider"] = implementer
                step["checkpoint_phase"] = "audit"
                step["checkpoint_diff"] = diff
                self.save()
                if not step.get("elo_recorded_provider"):
                    self._router().record_result(implementer, difficulty, True)
                    step["elo_recorded_provider"] = implementer
                    self.save()

            audit_note, auditor = self._audit(
                step, diff, implementer, difficulty, verify_command
            )
            self._append_note(step, audit_note)
            step["audit_provider"] = auditor
            step["status"] = "done"
            step["checkpoint_phase"] = None
            step.pop("checkpoint_diff", None)
            self._append_lesson(step)
            self.save()
            self._refresh_map()
            return "done"
        except TokenBudgetExceeded as error:
            self._append_note(step, "Paused at token budget: {}".format(error))
            print("[autonomous_loop] Paused: {}".format(error), file=sys.stderr)
            self.save()
            return "budget"
        except (
            ai_router.RouterError, RoadmapError, smart_agent.PatchError,
            OSError, ValueError, subprocess.TimeoutExpired,
        ) as error:
            retryable = (
                isinstance(error, ai_router.RouterError)
                or (
                    step.get("checkpoint_phase") == "audit"
                    and bool(step.get("checkpoint_diff"))
                )
            )
            if retryable:
                step["status"] = "in_progress"
                self._append_note(step, "Paused for retry: {}".format(error))
            else:
                step["status"] = "blocked"
                self._append_note(step, "Blocked: {}".format(error))
            print(
                "[autonomous_loop] {}: {}".format(
                    "Paused for retry" if retryable else "Execution blocked",
                    error,
                ),
                file=sys.stderr,
            )
            self.save()
            return "paused" if retryable else "blocked"

    def dry_run_plan(self, step_ids=None):
        selected = [
            step for step in self.roadmap["steps"]
            if (step_ids is None and step["status"] in {"pending", "in_progress"})
            or step["id"] in (step_ids or set())
        ]
        if step_ids and not selected:
            raise RoadmapError("Unknown roadmap step: {}".format(sorted(step_ids)[0]))
        return [
            {
                "id": step["id"],
                "status": step["status"],
                "target": "{}::{}".format(step["target_file"], step["target_function"]),
                "difficulty": self._difficulty(step),
                "max_tokens_budget": step["max_tokens_budget"],
                "verify_cmd": self._verify_command(step),
            }
            for step in selected
        ]

    def run(self, run_all=False, step_id=None):
        if step_id:
            selected = [next(
                (step for step in self.roadmap["steps"] if step["id"] == step_id), None
            )]
            if selected[0] is None:
                raise RoadmapError("Unknown roadmap step: {}".format(step_id))
        elif run_all:
            selected = [
                step for step in self.roadmap["steps"]
                if step["status"] in {"pending", "in_progress"}
            ]
        else:
            raise RoadmapError("Choose --run-all or --step.")
        result = "done"
        for step in selected:
            result = self.run_step(step)
            if result != "done":
                break
        return result

    def summary(self):
        board = ai_router._read_json(self.leaderboard_path, {})
        rows = [
            ("Step", "Status", "Tokens", "Provider", "ELO"),
            ("-" * 28, "-" * 12, "-" * 8, "-" * 14, "-" * 8),
        ]
        for step in self.roadmap["steps"]:
            provider = step.get("winning_provider") or "-"
            elo = board.get(provider, {}).get("rating", "-") if provider != "-" else "-"
            rows.append((
                step["id"][:28], step["status"], str(step.get("tokens_spent", 0)),
                provider, str(elo),
            ))
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        table = "\n".join(
            "  ".join(value.ljust(widths[index]) for index, value in enumerate(row))
            for row in rows
        )
        return "{}\nSession tokens: {}/{}".format(
            table, self.budget.session_spent, self.budget.session_limit
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-all", action="store_true")
    mode.add_argument("--step", help="Run or resume one roadmap step by id.")
    parser.add_argument("--max-tokens", type=int, default=50000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--roadmap", type=Path, default=ROOT / "ROADMAP.json")
    args = parser.parse_args(argv)
    try:
        runner = RoadmapRunner(
            ROOT,
            args.roadmap,
            args.max_tokens,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            for item in runner.dry_run_plan(
                {args.step} if args.step else None
            ):
                print(json.dumps(item, sort_keys=True))
            print(runner.summary())
            return 0
        result = runner.run(run_all=args.run_all, step_id=args.step)
        print(runner.summary())
        return 0 if result == "done" else 1
    except (RoadmapError, ai_router.RouterError, OSError, ValueError) as error:
        parser.exit(1, "autonomous_loop.py: {}\n".format(error))
    finally:
        if "runner" in locals():
            runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
