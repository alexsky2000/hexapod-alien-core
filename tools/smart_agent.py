"""Generate and validate atomic function edits in disposable project sandboxes."""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

try:
    from .ai_router import (
        AIRouter, FAILURES_PATH, KEY_NAMES, PATCH_MAX_TOKENS, PATCH_SYSTEM_INSTRUCTION,
        ROOT, RouterError, _domain, _provider_candidates, _read_json, _write_json,
    )
except ImportError:
    from ai_router import (
        AIRouter, FAILURES_PATH, KEY_NAMES, PATCH_MAX_TOKENS, PATCH_SYSTEM_INSTRUCTION,
        ROOT, RouterError, _domain, _provider_candidates, _read_json, _write_json,
    )


FROZEN_PATHS = {"pico_champion.py", "official_judge.py", "omni_judge.py"}
UNLOCKABLE_FROZEN_PATHS = {"omni_judge.py"}
PERMANENTLY_FROZEN_PATHS = FROZEN_PATHS - UNLOCKABLE_FROZEN_PATHS
LESSONS_PATH = ROOT / "LESSONS_LEARNED.md"
SKIP_COPY = {".git", ".venv", "venv", "__pycache__", "archive", "runs", ".pytest_cache"}
SKIP_RUNS = {"*.zip", "*.sqlite*", "*.db", "*.csv", "*.pyc"}


class PatchError(ValueError):
    """The model output was not a safe, exact function-level patch."""


def _check_frozen_path(relative_path, unlock):
    name = Path(relative_path).name
    if name in PERMANENTLY_FROZEN_PATHS:
        raise PatchError("This path is permanently frozen.")
    if name in FROZEN_PATHS and not unlock:
        raise PatchError("This path is frozen; pass --unlock to permit changes.")


def _safe_path(root, relative_path):
    root = Path(root).resolve()
    target = (root / relative_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError("Target path must remain inside the project.")
    if not target.is_file():
        raise FileNotFoundError("Target file does not exist: {}".format(relative_path))
    return target


def _function_matches(source, name, target_class=None):
    tree = ast.parse(source)
    scope = tree
    class_node = None
    if target_class:
        classes = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == target_class
        ]
        if len(classes) > 1:
            raise ValueError("Expected at most one class named {!r}.".format(target_class))
        class_node = classes[0] if classes else None
        scope = class_node
    if scope is None:
        return tree, [], class_node
    if class_node:
        matches = [
            node for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ]
    else:
        matches = [
            node for node in ast.walk(scope)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ]
    return tree, matches, class_node


def _function_node(source, name, target_class=None):
    _, matches, _ = _function_matches(source, name, target_class)
    if len(matches) != 1:
        raise ValueError("Expected exactly one function named {!r}.".format(name))
    return matches[0]


def extract_context(path, function_name, target_class=None, target_signature=None):
    """Return one exact function span plus hashed module-level AST signatures."""
    path = Path(path)
    source = path.read_text(encoding="utf-8")
    tree, matches, _ = _function_matches(source, function_name, target_class)
    if len(matches) > 1:
        raise ValueError("Expected exactly one function named {!r}.".format(function_name))
    if matches:
        node = matches[0]
        lines = source.splitlines()
        start = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
        end = getattr(node, "end_lineno", node.lineno)
        function_source = "\n".join(lines[start - 1:end])
    else:
        if not isinstance(target_signature, str) or not target_signature.strip():
            target_signature = "def {}(*args, **kwargs):".format(function_name)
        function_source = textwrap.dedent(target_signature).rstrip() + "\n    pass"
        _function_node(function_source, function_name)
        if target_class:
            function_source = textwrap.indent(function_source, "    ")
        start = len(source.splitlines()) + 1
        end = start + len(function_source.splitlines()) - 1
    lines = source.splitlines()
    signatures = []
    for item in tree.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body_start = min(
                (child.lineno for child in item.body),
                default=item.lineno + 1,
            )
            header_end = max(item.lineno, body_start - 1)
            signature_source = "\n".join(lines[item.lineno - 1:header_end])
            signatures.append({
                "name": item.name,
                "line": item.lineno,
                "signature": signature_source,
                "sha256": hashlib.sha256(signature_source.encode("utf-8")).hexdigest(),
            })
    return {
        "line": start,
        "end_line": end,
        "sha256": hashlib.sha256(function_source.encode("utf-8")).hexdigest(),
        "function": function_source,
        "signatures": signatures,
    }


def parse_exact_patch(patch: str, target_name=None) -> tuple[str, str]:
    import re as _re
    text = patch.strip()
    match = _re.search(
        r"<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>> REPLACE",
        text,
        _re.DOTALL,
    )
    if match:
        search = match.group(1).replace("\r\n", "\n").strip("\r\n")
        replacement = match.group(2).replace("\r\n", "\n").strip("\r\n")
        return search, replacement

    candidates = _re.findall(r"```[^\r\n]*\r?\n(.*?)```", text, _re.DOTALL)
    candidates.append(patch.strip("\r\n"))
    for candidate in candidates:
        lines = candidate.splitlines()
        for index, line in enumerate(lines):
            definition = _re.match(
                r"\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", line
            )
            if not definition or (
                target_name is not None and definition.group(1) != target_name
            ):
                continue
            start = index
            while start and _re.match(r"\s*@", lines[start - 1]):
                start -= 1
            for end in range(len(lines), index, -1):
                function_text = textwrap.dedent(
                    "\n".join(lines[start:end])
                ).strip("\r\n")
                try:
                    tree = ast.parse(function_text)
                except SyntaxError:
                    continue
                if len(tree.body) == 1 and isinstance(
                    tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    return "__FULL_FUNCTION__", function_text
    raise ValueError(f"Expected SEARCH/REPLACE patch, got: {text[:160]!r}")


def _append_unittest_import(source, newline):
    tree = ast.parse(source)
    if any(
        isinstance(node, ast.Import) and any(alias.name == "unittest" for alias in node.names)
        for node in tree.body
    ):
        return source
    nodes = []
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(
        tree.body[0].value, (ast.Str, getattr(ast, "Constant", ast.Str))
    ):
        nodes.append(tree.body[0])
    nodes.extend(
        node for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "__future__"
    )
    offset = 0
    if nodes:
        line = max(getattr(node, "end_lineno", node.lineno) for node in nodes)
        offset = sum(len(item) for item in source.splitlines(keepends=True)[:line])
    prefix, suffix = source[:offset], source[offset:]
    if prefix and not prefix.endswith(("\n", "\r")):
        prefix += newline
    return prefix + "import unittest" + newline + suffix


def _append_function(source, replacement, target_class, newline):
    replacement = replacement.replace("\r\n", "\n").replace("\r", "\n")
    replacement = textwrap.dedent(replacement).strip("\n")
    if not target_class:
        prefix = source
        if prefix and not prefix.endswith(("\n", "\r")):
            prefix += newline
        if prefix and not prefix.endswith(newline * 2):
            prefix += newline
        return prefix + replacement.replace("\n", newline) + newline

    _, _, class_node = _function_matches(source, "", target_class)
    if class_node:
        lines = source.splitlines(keepends=True)
        class_line = lines[class_node.lineno - 1]
        class_indent = class_line[:len(class_line) - len(class_line.lstrip(" \t"))]
        if class_node.body:
            child_line = lines[class_node.body[0].lineno - 1]
            method_indent = child_line[:len(child_line) - len(child_line.lstrip(" \t"))]
            if len(method_indent) <= len(class_indent):
                method_indent = class_indent + "    "
        else:
            method_indent = class_indent + "    "
        end_line = getattr(class_node, "end_lineno", class_node.lineno)
        offset = sum(len(line) for line in lines[:end_line])
        prefix, suffix = source[:offset], source[offset:]
        if prefix and not prefix.endswith(("\n", "\r")):
            prefix += newline
        if prefix and not prefix.endswith(newline * 2):
            prefix += newline
        method = textwrap.indent(replacement, method_indent).replace("\n", newline)
        return prefix + method + newline + suffix

    source = _append_unittest_import(source, newline)
    prefix = source
    if prefix and not prefix.endswith(("\n", "\r")):
        prefix += newline
    if prefix and not prefix.endswith(newline * 2):
        prefix += newline
    class_source = "class {}(unittest.TestCase):{}{}{}".format(
        target_class,
        newline,
        textwrap.indent(replacement, "    ").replace("\n", newline),
        newline,
    )
    return prefix + class_source


def apply_function_patch(root, relative_path, function_name, patch, unlock=False,
                         target_class=None):
    _check_frozen_path(relative_path, unlock)
    target = _safe_path(root, relative_path)
    source = target.read_text(encoding="utf-8")
    search, replacement = parse_exact_patch(patch, target_name=function_name)
    tree, matches, class_node = _function_matches(source, function_name, target_class)
    if len(matches) > 1:
        raise PatchError("Expected exactly one function named {!r}.".format(function_name))
    try:
        replacement_node = _function_node(replacement, function_name)
    except (SyntaxError, ValueError) as error:
        raise PatchError("Replacement must contain one valid target function.") from error
    replacement_tree = ast.parse(replacement)
    if len(replacement_tree.body) != 1 or not isinstance(
        replacement_tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        raise PatchError("Replacement must contain only the requested function.")

    if not matches:
        if search != "__FULL_FUNCTION__":
            try:
                search_node = _function_node(search, function_name)
            except (SyntaxError, ValueError) as error:
                raise PatchError(
                    "A new function patch must search for its requested signature."
                ) from error
            if (
                ast.dump(search_node.args) != ast.dump(replacement_node.args)
                or (ast.dump(search_node.returns) if search_node.returns else None)
                != (ast.dump(replacement_node.returns) if replacement_node.returns else None)
            ):
                raise PatchError("New function patch must preserve its requested signature.")
        newline = "\r\n" if "\r\n" in source else "\n"
        updated = _append_function(
            source, replacement, target_class, newline
        )
        try:
            ast.parse(updated, filename=str(target))
        except SyntaxError as error:
            raise PatchError("Replacement is not valid Python: {}".format(error)) from error
        temp = target.with_name(target.name + ".agent-tmp")
        temp.write_text(updated, encoding="utf-8")
        temp.replace(target)
        return target

    old_node = matches[0]
    start_line = min(
        [old_node.lineno] + [decorator.lineno for decorator in old_node.decorator_list]
    )
    end_line = getattr(old_node, "end_lineno", old_node.lineno)
    source_lines = source.splitlines(keepends=True)
    line_start = sum(len(line) for line in source_lines[:start_line - 1])
    start_line_text = source_lines[start_line - 1]
    start = line_start + len(start_line_text) - len(start_line_text.lstrip(" \t"))
    indent = source[line_start:start]
    function_end = sum(len(line) for line in source_lines[:end_line])
    function_source = "".join(source_lines[start_line - 1:end_line]).rstrip("\r\n")

    if search != "__FULL_FUNCTION__":
        normalized_search = textwrap.dedent(search).strip("\r\n")
        normalized_function = textwrap.dedent(function_source).strip("\r\n")
        if normalized_search != normalized_function:
            raise PatchError("Patch must replace the complete requested function only.")

    replacement = textwrap.dedent(replacement).strip("\r\n")
    same_interface = (
        old_node.name == replacement_node.name
        and ast.dump(old_node.args) == ast.dump(replacement_node.args)
        and (ast.dump(old_node.returns) if old_node.returns else None)
        == (ast.dump(replacement_node.returns) if replacement_node.returns else None)
        and [ast.dump(item) for item in old_node.decorator_list]
        == [ast.dump(item) for item in replacement_node.decorator_list]
        and old_node.type_comment == replacement_node.type_comment
        and isinstance(old_node, ast.AsyncFunctionDef)
        == isinstance(replacement_node, ast.AsyncFunctionDef)
    )
    if not same_interface:
        raise PatchError("Replacement must preserve the function declaration.")

    newline = "\r\n" if "\r\n" in source else "\n"
    replacement = replacement.replace("\r\n", "\n").replace("\r", "\n")
    replacement = textwrap.indent(replacement.rstrip("\n"), indent)
    replacement = replacement.replace("\n", newline)
    suffix = source[function_end:]
    had_newline = source_lines[end_line - 1].endswith(("\n", "\r"))
    if suffix or had_newline:
        replacement += newline
    updated = source[:line_start] + replacement + suffix
    if target.suffix == ".py":
        try:
            ast.parse(updated, filename=str(target))
        except SyntaxError as error:
            raise PatchError("Replacement is not valid Python: {}".format(error)) from error
    temp = target.with_name(target.name + ".agent-tmp")
    temp.write_text(updated, encoding="utf-8")
    temp.replace(target)
    return target


def _copy_project(root, destination):
    root = Path(root)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("src", "tests", "tools", "firmware", "data"):
        source = root / name
        if source.exists() and source.is_dir():
            shutil.copytree(
                source, destination / name,
                ignore=shutil.ignore_patterns(*SKIP_COPY, "*.pyc", "*.sqlite3"),
                dirs_exist_ok=True,
            )
    run_files = root / "runs"
    if run_files.exists() and run_files.is_dir():
        shutil.copytree(
            run_files, destination / "runs",
            ignore=shutil.ignore_patterns(*SKIP_RUNS, *SKIP_COPY),
            dirs_exist_ok=True,
        )
    for name in ("pyproject.toml", "DECISIONS.md"):
        source = root / name
        if source.is_file():
            shutil.copy2(source, destination / name)


def _run_validation(root, physics_eval=None):
    commands = []
    ruff = shutil.which("ruff")
    pytest = shutil.which("pytest")
    if ruff:
        commands.append(([ruff, "check", "."], "ruff"))
    if pytest:
        commands.append(([pytest, "-q"], "pytest"))
    else:
        commands.append((
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            "unittest (pytest unavailable)",
        ))
    if physics_eval:
        commands.append((list(physics_eval), "physics evaluation"))
    if not commands:
        return False, "Neither ruff nor pytest is installed; no validation ran."
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(root) / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    for command, label in commands:
        try:
            result = subprocess.run(
                command,
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            return False, "{} could not run: {}".format(label, type(error).__name__)
        if result.returncode:
            output = (result.stdout + "\n" + result.stderr).strip().splitlines()
            return False, "{} failed: {}".format(label, " | ".join(output[-8:]))
    return True, "All configured checks passed."


def validate_candidate(root, relative_path, function_name, patch, physics_eval=None,
                       unlock=False, target_class=None):
    """Apply a candidate only inside a temporary copy and return validation evidence."""
    with tempfile.TemporaryDirectory(prefix="tmp_sandbox_") as temporary:
        sandbox = Path(temporary)
        try:
            _, replacement = parse_exact_patch(patch, target_name=function_name)
            _copy_project(root, sandbox)
            apply_function_patch(
                sandbox, relative_path, function_name, patch,
                unlock=unlock, target_class=target_class,
            )
        except (OSError, ValueError, SyntaxError) as error:
            return {"passed": False, "reason": str(error), "change_size": float("inf")}
        passed, reason = _run_validation(sandbox, physics_eval)
        return {
            "passed": passed,
            "reason": reason,
            "change_size": len(textwrap.dedent(replacement).strip("\r\n")),
        }


def _append_lesson(message):
    line = " ".join(str(message).split())[:220]
    existing = LESSONS_PATH.read_text(encoding="utf-8").splitlines() if LESSONS_PATH.exists() else []
    existing.append("- " + line)
    LESSONS_PATH.write_text("\n".join(existing[-15:]) + "\n", encoding="utf-8")


def _record_failure(relative_path):
    failures = _read_json(FAILURES_PATH, {})
    failures[str(relative_path)] = int(failures.get(str(relative_path), 0)) + 1
    _write_json(FAILURES_PATH, failures)


def _candidate_prompt(task, context, lessons):
    return (
        "Make exactly one atomic edit to the requested Python function. Return ONLY this "
        "format, replacing the complete function and preserving its declaration:\n"
        "<<<<<<< SEARCH\n<exact function text>\n=======\n<replacement function text>\n"
        ">>>>>>> REPLACE\nNo markdown fences or other text. Do not edit module signatures.\n"
        "Task: {task}\nTarget function (line {line}, sha256 {sha256}):\n{function}\n"
        "Module AST signatures and line numbers:\n{signatures}\nRecent failure lessons:\n{lessons}"
    ).format(
        task=task,
        line=context["line"],
        sha256=context["sha256"],
        function=context["function"],
        signatures=json.dumps(context["signatures"], indent=2),
        lessons="\n".join(lessons[-15:]),
    )


def _lesson_lines():
    if not LESSONS_PATH.exists():
        return []
    return LESSONS_PATH.read_text(encoding="utf-8").splitlines()[-15:]


def _provider_choices(router, difficulty, task, path, preferred_provider=None,
                      preferred_model=None):
    first = (
        (preferred_provider, preferred_model)
        if preferred_provider and preferred_model
        else router.route(difficulty, task, [path])
    )
    candidates = []
    for provider, model in _provider_candidates(difficulty, _domain(task, [path])):
        if (
            provider != first[0]
            and provider not in [item[0] for item in candidates]
            and os.environ.get(KEY_NAMES[provider], "").strip()
            and router._cooldown_until(provider) <= time.time()
        ):
            candidates.append((provider, model))
    return [first] + candidates[:1]


def propose(task, relative_path, function_name, duel=False, dry_run=False,
            max_calls=6, unlock=False, physics_eval=None, root=ROOT,
            difficulty_override=None, preferred_provider=None,
            preferred_model=None):
    target = _safe_path(root, relative_path)
    _check_frozen_path(relative_path, unlock)
    context = extract_context(target, function_name)
    prompt = _candidate_prompt(task, context, _lesson_lines())
    router = AIRouter(dry_run=dry_run, max_calls=max_calls)
    if dry_run:
        return {"passed": False, "dry_run": True, "prompt": prompt}
    if difficulty_override is None:
        difficulty = router.analyze(
            [relative_path], task, function_name, _read_json(FAILURES_PATH, {})
        )
    else:
        difficulty = int(difficulty_override)
        if not 1 <= difficulty <= 10:
            raise ValueError("difficulty must be between 1 and 10.")
    choices = _provider_choices(
        router, difficulty, task, relative_path,
        preferred_provider, preferred_model,
    )
    if not duel:
        choices = choices[:1]

    def run_one(choice):
        provider, model = choice
        try:
            patch = router.ask(
                prompt, context["function"], difficulty,
                preferred_provider=provider, preferred_model=model,
                system_instruction=PATCH_SYSTEM_INSTRUCTION,
                max_tokens=PATCH_MAX_TOKENS,
                expected_patch_target=function_name,
            )
            result = validate_candidate(
                root, relative_path, function_name, patch, physics_eval, unlock
            )
            result.update({
                "provider": provider, "model": model, "patch": patch,
                "attempted_patch": True,
            })
            return result
        except (RouterError, PatchError, OSError, ValueError) as error:
            return {
                "passed": False, "reason": "{}: {}".format(provider, error),
                "provider": provider, "model": model, "change_size": float("inf"),
            }

    if duel and len(choices) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            candidates = list(executor.map(run_one, choices))
    else:
        candidates = [run_one(choices[0])]
    passed = [candidate for candidate in candidates if candidate["passed"]]
    if not passed:
        reasons = "; ".join(candidate["reason"] for candidate in candidates)
        _append_lesson("Failed {} on {}: {}".format(function_name, relative_path, reasons))
        _record_failure(relative_path)
        for candidate in candidates:
            if candidate.get("attempted_patch"):
                router.record_result(candidate["provider"], difficulty, False)
        return {"passed": False, "reason": reasons}
    winner = min(passed, key=lambda candidate: candidate["change_size"])
    apply_function_patch(root, relative_path, function_name, winner["patch"], unlock)
    passing_providers = {candidate["provider"] for candidate in passed}
    for candidate in candidates:
        if not candidate.get("attempted_patch"):
            continue
        router.record_result(
            candidate["provider"], difficulty,
            candidate["provider"] in passing_providers,
            another_ai_solved=candidate["provider"] not in passing_providers,
        )
    return {
        "passed": True,
        "provider": winner["provider"],
        "model": winner["model"],
        "reason": winner["reason"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="Project-relative target file.")
    parser.add_argument("function", help="Exact function name to edit.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--duel", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-calls", type=int, default=6)
    parser.add_argument("--unlock", action="store_true")
    parser.add_argument("--physics-eval", nargs="+")
    parser.add_argument("--difficulty", type=int, choices=range(1, 11),
                        help="Use a difficulty score supplied by an automatic caller.")
    args = parser.parse_args(argv)
    try:
        result = propose(
            args.task, args.file, args.function, args.duel, args.dry_run,
            args.max_calls, args.unlock, args.physics_eval,
            difficulty_override=args.difficulty,
        )
    except (OSError, ValueError, RouterError) as error:
        parser.exit(1, "smart_agent.py: {}\n".format(error))
    if result.get("dry_run"):
        print("Dry run: prepared prompt for {} ({} lines).".format(
            args.function, len(result["prompt"].splitlines())
        ))
        print(__import__('ai_router').format_usage_summary())
        return 0
    print(json.dumps(result, indent=2))
    print(__import__('ai_router').format_usage_summary())
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
