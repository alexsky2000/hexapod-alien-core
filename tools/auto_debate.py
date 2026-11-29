"""Consult the configured MCP bridge from an interactive terminal."""

import argparse
import subprocess
import sys
from pathlib import Path


BRIDGE = Path(__file__).with_name("mcp_bridge.py")
MODEL = "gemini-3.5-flash-lite"


def consult(prompt: str) -> str:
    result = subprocess.run(
        [
            sys.executable,
            str(BRIDGE),
            "gemini",
            MODEL,
            "--cli",
            prompt,
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(
            f"mcp_bridge.py exited with code {result.returncode}: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Prompt to send to Gemini.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Continue sending prompts until EOF or a blank line.",
    )
    args = parser.parse_args()

    prompt = args.prompt
    if prompt is None and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    if not prompt and not args.interactive:
        parser.error("Provide --prompt or pipe a prompt on stdin.")

    while prompt:
        print(f"Gemini ({MODEL}):", flush=True)
        try:
            print(consult(prompt), flush=True)
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            print(f"Gemini consultation failed: {error}", file=sys.stderr)
            return 1
        if not args.interactive:
            break
        try:
            prompt = input("\nNext prompt (blank to exit): ").strip()
        except EOFError:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
