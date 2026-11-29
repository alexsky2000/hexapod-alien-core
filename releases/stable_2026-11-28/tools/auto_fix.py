import argparse, json, pathlib, re, subprocess, sys

try:
    from .ai_router import _domain, score_difficulty
except ImportError:
    from ai_router import _domain, score_difficulty


def extract_target_from_traceback(stderr: str, root=None):
    matches = re.findall(r'File "([^"]+)", line (\d+), in (\w+)', stderr)
    repo = pathlib.Path(root or pathlib.Path.cwd()).resolve()
    for filepath, line_no, func_name in reversed(matches):
        p = pathlib.Path(filepath).resolve()
        if repo in p.parents and func_name != "<module>":
            return str(p.relative_to(repo)), func_name, int(line_no)
    return None, None, None


def repair_runtime_error(stderr, repair_attempt, root=None, retries=2, category=None,
                         fallback_target=None, fallback_function=None):
    """Run bounded repairs through a caller-supplied, budget-aware repair callback."""
    repo = pathlib.Path(root or pathlib.Path.cwd()).resolve()
    current_error = stderr
    target = function_name = None
    for attempt in range(1, retries + 1):
        found_target, found_function, _ = extract_target_from_traceback(
            current_error, repo
        )
        if found_target and found_function:
            target, function_name = found_target, found_function
        elif not target and fallback_target and fallback_function:
            target, function_name = fallback_target, fallback_function
        if not target or not function_name:
            return None, "No target function could be isolated from the traceback."

        task = (
            "Fix this runtime error cleanly without changing behavior or breaking "
            "security guards. Retry {} of {}:\n{}"
        ).format(attempt, retries, "\n".join(current_error.splitlines()[-15:]))
        target_path = repo / target
        difficulty = score_difficulty([target_path], task, function_name)
        if category == "physics" or _domain(task, [target]) == "physics":
            difficulty = max(8, difficulty)
        provider, reason = repair_attempt(
            target, function_name, task, difficulty, attempt
        )
        if provider:
            return provider, reason
        current_error = reason or current_error
    return None, current_error


def main():
    parser = argparse.ArgumentParser(description="Auto-guerison securisee via la meute IA")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Commande a executer et reparer")
    parser.add_argument("--retries", type=int, default=3, help="Nombre max de tentatives (defaut: 3)")
    args = parser.parse_args()
    cmd = list(args.cmd)
    while cmd and cmd[0] == "--":
        cmd.pop(0)
    if not cmd:
        print("Usage: python tools/auto_fix.py -- <commande>")
        return 2

    for attempt in range(1, args.retries + 1):
        print(f"[AutoFix] Tentative {attempt}/{args.retries}: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out_str = (proc.stdout or "").strip()
        if out_str:
            print(out_str)
        if proc.returncode == 0:
            print("[AutoFix] Succes complet !")
            return 0

        err_tail = "\n".join((proc.stderr or out_str).splitlines()[-15:])
        print(f"[AutoFix] Echec detecte:\n{err_tail}")

        # Cas 1 : smart_agent.py a echoue avec JSON {"passed": false, "reason": ...}
        if "smart_agent.py" in " ".join(cmd) and "--task" in cmd:
            idx = cmd.index("--task") + 1
            if idx < len(cmd):
                cmd[idx] += f"\n[RETRY {attempt} FEEDBACK]: Previous attempt failed with: {err_tail}. Return ONLY raw Python or exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE block."
                continue

        # Cas 2 : Traceback Python standard dans un script du projet
        rel_file, func_name, line_no = extract_target_from_traceback(proc.stderr or "")
        if not rel_file or not func_name:
            print("[AutoFix] Aucune fonction cible isolable dans le traceback.")
            return proc.returncode

        print(f"[AutoFix] Envoi a smart_agent.py -> {rel_file}::{func_name} (ligne {line_no})")
        task = f"Fix this runtime error cleanly without changing behavior or breaking security guards:\n{err_tail}"
        difficulty = score_difficulty([rel_file], task, func_name)
        if _domain(task, [rel_file]) == "physics" and difficulty >= 6:
            difficulty = max(8, difficulty)
        print(f"[AutoFix] Difficulty detected: D={difficulty}")
        fix_proc = subprocess.run([
            sys.executable, "tools/smart_agent.py", rel_file, func_name,
            "--max-calls", "4", "--difficulty", str(difficulty), "--task", task
        ])
        if fix_proc.returncode != 0:
            print("[AutoFix] Echec du patch de reparation, arret securitaire.")
            return proc.returncode

    print("[AutoFix] Nombre maximal de tentatives atteint.")
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
