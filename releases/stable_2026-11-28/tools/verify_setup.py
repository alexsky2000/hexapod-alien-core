import json, os, sys, tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
errors = []
warnings = []

def check(cond, ok_msg, err_msg):
    if cond:
        print(f"[OK]   {ok_msg}")
    else:
        print(f"[FAIL] {err_msg}")
        errors.append(err_msg)

print("=== HEXAPOD ALIEN-CORE SYSTEM CHECK ===\n")

# 1. Check virtual environment
in_venv = sys.prefix != sys.base_prefix
check(in_venv, f"Virtual env active: {sys.prefix}", "Not inside .venv! Run: .\\.venv\\Scripts\\Activate.ps1")

# 2. Check UTF-8 BOM on all project files
bom_files = []
for p in ROOT.rglob("*"):
    if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts:
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            bom_files.append(p.relative_to(ROOT).as_posix())
check(len(bom_files) == 0, "Zero UTF-8 BOM bytes detected", f"BOM detected in: {bom_files}")

# 3. Validate TOML & JSON configs
try:
    tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    check(True, "pyproject.toml valid TOML", "")
except Exception as e:
    check(False, "", f"pyproject.toml invalid: {e}")

for rel in [".vscode/mcp.json", "data/baselines/official_record.json"]:
    try:
        json.loads((ROOT / rel).read_text(encoding="utf-8"))
        check(True, f"{rel} valid JSON", "")
    except Exception as e:
        check(False, "", f"{rel} invalid JSON: {e}")

# 4. Check package imports & MuJoCo physics step
try:
    import gymnasium
    import mujoco
    import numpy as np
    import hexapod_core
    from hexapod_core.policies.base import ResidualPolicy
    from hexapod_core.sim.benchmark_arena import evaluate_policy, load_baseline
    check(True, f"Imports OK (mujoco {mujoco.__version__}, gymnasium {gymnasium.__version__})", "")

    xml_path = ROOT / "src" / "hexapod_core" / "sim" / "hexapod_mg90s.xml"
    res = evaluate_policy(str(xml_path), lambda obs: [0.0] * 18, steps=50)
    base = load_baseline(ROOT)
    check(res.get("status") == "ok" and base.get("score") == 51.34,
          f"MuJoCo smoke test passed ({res['sps']} steps/s) | Baseline score: {base['score']}",
          f"MuJoCo smoke test failed: {res}")
except Exception as e:
    check(False, "", f"Import/MuJoCo failure: {e}")

# 5. Check Repo Map & Governance files
repo_map = ROOT / "tools" / "REPO_MAP.md"
rules = ROOT / ".github" / "copilot-instructions.md"
check(repo_map.exists() and len(repo_map.read_text(encoding="utf-8").splitlines()) >= 10,
      "tools/REPO_MAP.md populated", "tools/REPO_MAP.md missing or empty")
check(rules.exists() and "1-10" in rules.read_text(encoding="utf-8"),
      ".github/copilot-instructions.md active", ".github/copilot-instructions.md missing")

# 6. Check API Keys (Warnings only, non-blocking)
if not os.environ.get("GEMINI_API_KEY"):
    warnings.append("GEMINI_API_KEY not set in environment (needed for @gemini-free MCP).")
if not os.environ.get("OPENROUTER_API_KEY"):
    warnings.append("OPENROUTER_API_KEY not set (optional until Score 8-10 God Mode).")

print("\n=== SUMMARY ===")
for w in warnings:
    print(f"[WARN] {w}")
if errors:
    print(f"\nFOUND {len(errors)} ERROR(S). Fix before starting AI loops.")
    sys.exit(1)
else:
    print("\nALL SYSTEMS GREEN! Ready for VS Code Copilot + Gemini.")