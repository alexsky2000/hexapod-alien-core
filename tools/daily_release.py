"""Find overlapping Python functions, run a three-role council, and snapshot a release."""

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

try:
    from .ai_router import AIRouter, RouterError
    from .smart_agent import (
        FROZEN_PATHS, _candidate_prompt, _copy_project, _lesson_lines,
        apply_function_patch, extract_context, parse_exact_patch, validate_candidate,
    )
except ImportError:
    from ai_router import AIRouter, RouterError
    from smart_agent import (
        FROZEN_PATHS, _candidate_prompt, _copy_project, _lesson_lines,
        apply_function_patch, extract_context, parse_exact_patch, validate_candidate,
    )


ROOT = Path(__file__).resolve().parent.parent
RELEASES = ROOT / "releases"


def scan_overlaps(root=ROOT):
    """Report exact duplicate bodies and same-name functions across src/ and tools/."""
    root = Path(root)
    functions = []
    syntax_errors = []
    for base in (root / "src", root / "tools"):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(path))
            except (OSError, UnicodeError, SyntaxError) as error:
                syntax_errors.append("{}: {}".format(path.relative_to(root), error))
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                normalized = ast.dump(node, annotate_fields=True, include_attributes=False)
                functions.append({
                    "name": node.name,
                    "path": path.relative_to(root).as_posix(),
                    "line": node.lineno,
                    "sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
                })
    by_name = {}
    for function in functions:
        by_name.setdefault(function["name"], []).append(function)
    overlaps = []
    for name, entries in sorted(by_name.items()):
        if len(entries) < 2:
            continue
        entries.sort(key=lambda item: (item["path"], item["line"]))
        overlaps.append({
            "name": name,
            "entries": entries,
            "exact_duplicate": len({entry["sha256"] for entry in entries}) == 1,
        })
    overlaps.sort(key=lambda group: not group["exact_duplicate"])
    return {"overlaps": overlaps, "syntax_errors": syntax_errors}


def _choose_target(report):
    choices = [
        entry for group in report["overlaps"] for entry in group["entries"]
        if Path(entry["path"]).name not in FROZEN_PATHS
        and not (entry["name"].startswith("__") and entry["name"].endswith("__"))
    ]
    return choices[0] if choices else None


def _council_prompt(role, task, report, plan="", patch="", target=""):
    inventory = json.dumps(report["overlaps"], indent=2)
    if role == "Architect":
        return (
            "You are the Architect. From this AST overlap inventory, propose one small, "
            "safe consolidation that improves reuse/vectorization without changing behavior. "
            "Return a concise plan identifying one target file and function.\n"
            "Task: {}\nSelected target: {}\nInventory:\n{}".format(task, target, inventory)
        )
    if role == "Coder":
        return (
            "You are the Coder. Implement only the Architect plan as one exact atomic function "
            "edit. Return ONLY the required character-exact SEARCH/REPLACE format; do not "
            "include markdown fences or explanation.\nPlan: {}\nFunction context:\n{}"
        ).format(plan, patch)
    return (
        "You are the Critic. Review the proposed patch for correctness, scope, and preservation "
        "of existing behavior. Respond with exactly APPROVE or REJECT as the first token, then "
        "a brief reason.\nPlan: {}\nPatch:\n{}".format(plan, patch)
    )


def _run_pytest(root):
    pytest = shutil.which("pytest")
    command = (
        [pytest, "-q"] if pytest else
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    )
    try:
        result = subprocess.run(
            command,
            cwd=root,
            env=dict(
                os.environ,
                PYTHONPATH=str(Path(root) / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
            ),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return False, "pytest could not run: {}".format(type(error).__name__)
    if result.returncode:
        output = (result.stdout + "\n" + result.stderr).strip().splitlines()
        return False, "pytest failed: {}".format(" | ".join(output[-8:]))
    return True, "pytest passed." if pytest else "unittest passed (pytest unavailable)."


def _snapshot_release(root, release_root=RELEASES, release_date=None):
    root = Path(root)
    release_root = Path(release_root)
    release_date = release_date or date.today().isoformat()
    destination = release_root / ("stable_" + release_date)
    if destination.exists():
        raise FileExistsError("Release snapshot already exists: {}".format(destination))
    temporary = release_root / ("." + destination.name + ".tmp")
    if temporary.exists():
        raise FileExistsError("Temporary release path already exists: {}".format(temporary))
    release_root.mkdir(parents=True, exist_ok=True)
    try:
        _copy_project(root, temporary)
        shutil.copy2(root / "tools" / "REPO_MAP.md", temporary / "tools" / "REPO_MAP.md")
        temporary.replace(destination)
    except OSError:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return destination


def consolidate(task="Daily overlap consolidation", root=ROOT, dry_run=False, max_calls=6):
    root = Path(root)
    report = scan_overlaps(root)
    if report["syntax_errors"]:
        raise RuntimeError("Cannot scan invalid Python files: " + "; ".join(report["syntax_errors"]))
    router = AIRouter(dry_run=dry_run, max_calls=max_calls)
    chosen = _choose_target(report)
    council_status = "no overlapping functions found"
    if chosen and not dry_run:
        target_path = root / chosen["path"]
        context = extract_context(target_path, chosen["name"])
        function_text = context["function"]
        council_status = "no approved patch"
        feedback = ""
        for round_number in range(2):
            round_task = task
            if feedback:
                round_task += "\nPrevious round feedback: " + feedback
            try:
                plan = router.ask(
                    _council_prompt(
                        "Architect", round_task, report,
                        target="{}:{}".format(chosen["path"], chosen["name"]),
                    ),
                    json.dumps(report["overlaps"]), 8, "architecture",
                    preferred_provider="gemini", preferred_model="gemini-3.8-flash",
                )
                prompt = _candidate_prompt(task, context, _lesson_lines())
                coder_prompt = _council_prompt("Coder", round_task, report, plan, prompt)
                patch = router.ask(
                    coder_prompt, function_text, 6, "code",
                    preferred_provider="mistral", preferred_model="codestral-latest",
                    expected_patch_target=chosen["name"],
                )
                parse_exact_patch(patch, target_name=chosen["name"])
                vote = router.ask(
                    _council_prompt("Critic", round_task, report, plan, patch),
                    function_text + patch, 8, "review",
                    preferred_provider="deepseek", preferred_model="deepseek-chat",
                )
            except (RouterError, ValueError) as error:
                council_status = "round {} failed: {}".format(round_number + 1, error)
                feedback = council_status
                continue
            if not vote.strip().upper().startswith("APPROVE"):
                council_status = "round {} rejected".format(round_number + 1)
                feedback = "Critic rejected the prior patch: " + vote[:400]
                continue
            validation = validate_candidate(
                root, chosen["path"], chosen["name"], patch, unlock=False
            )
            if not validation["passed"]:
                council_status = "round {} failed validation: {}".format(
                    round_number + 1, validation["reason"]
                )
                feedback = council_status
                continue
            original = target_path.read_text(encoding="utf-8")
            try:
                apply_function_patch(root, chosen["path"], chosen["name"], patch)
                passed, reason = _run_pytest(root)
                if not passed:
                    rollback = target_path.with_name(target_path.name + ".release-tmp")
                    rollback.write_text(original, encoding="utf-8")
                    rollback.replace(target_path)
                    council_status = "round {} rolled back: {}".format(round_number + 1, reason)
                    feedback = council_status
                    continue
            except (OSError, ValueError) as error:
                council_status = "round {} failed applying patch: {}".format(round_number + 1, error)
                feedback = council_status
                continue
            council_status = "approved and verified"
            break
    if dry_run:
        return {"dry_run": True, "overlaps": report["overlaps"],
                "target": chosen, "council": council_status}
    passed, reason = _run_pytest(root)
    if not passed:
        raise RuntimeError(reason)
    snapshot = _snapshot_release(root)
    return {
        "council": council_status,
        "overlap_groups": len(report["overlaps"]),
        "release": str(snapshot),
        "verification": reason,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Daily overlap consolidation")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-calls", type=int, default=6)
    args = parser.parse_args(argv)
    try:
        result = consolidate(args.task, dry_run=args.dry_run, max_calls=args.max_calls)
    except (OSError, ValueError, RuntimeError, RouterError) as error:
        parser.exit(1, "daily_release.py: {}\n".format(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
