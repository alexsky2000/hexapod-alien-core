from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pio", "archive"}
OUT = ROOT / "tools" / "REPO_MAP.md"

lines = ["# Live Repo Map (Auto-Generated)", ""]
for p in sorted(ROOT.rglob("*")):
    if p.is_file() and p != OUT and not any(part in SKIP_DIRS for part in p.parts):
        rel = p.relative_to(ROOT).as_posix()
        sigs = []
        if p.suffix == ".py":
            for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = raw.strip()
                if s.startswith(("def ", "class ")):
                    sigs.append(s.split("(")[0].split(":")[0])
        elif p.suffix in {".h", ".hpp", ".cpp"}:
            for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = raw.strip()
                if "(" in s and ")" in s and not s.startswith(("//", "#", "if", "for", "while", "switch")):
                    sigs.append(s.split("{")[0].rstrip(";").strip())
        suffix = f" -> {', '.join(sigs[:8])}" if sigs else ""
        lines.append(f"- `{rel}`{suffix}")

OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Updated {OUT.relative_to(ROOT)} ({len(lines) - 2} files)")
