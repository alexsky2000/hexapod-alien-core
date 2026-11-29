"""Passively summarize arena runs and refresh runs/dashboard.html."""

import argparse
import csv
import html
import json
import math
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
DASHBOARD_PATH = RUNS_DIR / "dashboard.html"


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _read_status(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Run status must be a JSON object: {path}")
    return value


def _all_statuses() -> list[dict[str, Any]]:
    paths = [RUNS_DIR / "night_champion" / "arena_status.json"]
    paths.extend(RUNS_DIR.glob("focused_reflex_*/arena_status.json"))
    statuses = [_read_status(path) for path in paths]
    return [status for status in statuses if status is not None]


def _all_trial_rows() -> list[dict[str, str]]:
    rows = _read_rows(RUNS_DIR / "night_champion" / "night_telemetry.csv")
    for path in RUNS_DIR.glob("focused_reflex_*/search_judge/focused_reflex_search/summary.csv"):
        rows.extend(_read_rows(path))
    return rows


def _number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _snapshot() -> dict[str, Any]:
    statuses = _all_statuses()
    rows = _all_trial_rows()
    completed = []
    failures: dict[str, int] = {}
    for row in rows:
        score = _number(row, "Score")
        if score is None:
            if row.get("State") == "FAILED":
                failures["training error"] = failures.get("training error", 0) + 1
            continue
        completed.append(row)
        if row.get("Admissible") == "1":
            continue
        reasons = []
        if (_number(row, "Chutes") or 0.0) > 0.0:
            reasons.append("fall")
        distance = _number(row, "Dist_Pire_cm")
        if distance is not None and distance < 55.0:
            reasons.append("minimum distance")
        drift = _number(row, "Derive_Max_Pire_cm")
        if drift is not None and drift > 18.0:
            reasons.append("lateral drift")
        if not reasons:
            reasons.append("other inadmissibility")
        for reason in reasons:
            failures[reason] = failures.get(reason, 0) + 1

    admissible = [row for row in completed if row.get("Admissible") == "1"]
    best = max(admissible, key=lambda row: _number(row, "Score") or float("-inf"), default=None)
    latest = completed[-1] if completed else None
    active = [
        status for status in statuses
        if status.get("state") in {
            "starting_trial", "training", "stop_requested", "evaluating",
        }
    ]
    active.sort(key=lambda status: status.get("updated_at", ""), reverse=True)
    return {
        "statuses": statuses,
        "active": active[0] if active else None,
        "completed": len(completed),
        "best": best,
        "latest": latest,
        "failures": failures,
    }


def _display_value(value: Any, suffix: str = "") -> str:
    return "n/a" if value is None or value == "" else f"{value}{suffix}"


def _render(snapshot: dict[str, Any], refresh_seconds: int) -> tuple[str, str]:
    active = snapshot["active"]
    if active:
        target = active.get("trial_target")
        trial = str(active.get("trial", "?"))
        progress = ""
        if active.get("stage"):
            progress = (
                f" — {active['stage']}: "
                f"{active.get('stage_steps', active.get('steps_completed', 0))}/"
                f"{active.get('stage_target', active.get('total_target', '?'))}"
            )
        current = f"{active.get('run', 'arena')} trial {trial}/{target or '?'}{progress}"
        if active.get("stop_reason"):
            current += f" — stopping after this trial: {active['stop_reason']}"
    else:
        current = "No active trial"

    best = snapshot["best"]
    latest = snapshot["latest"]
    best_score = _number(best, "Score") if best else None
    best_drift = _number(best, "Derive_Max_Pire_cm") if best else None
    best_load = _number(best, "MG90S_Pire_Absolu_%") if best else None
    latest_score = _number(latest, "Score") if latest else None
    latest_drift = _number(latest, "Derive_Max_Pire_cm") if latest else None
    latest_load = _number(latest, "MG90S_Pire_Absolu_%") if latest else None
    failure_text = ", ".join(
        f"{name}: {count}" for name, count in sorted(snapshot["failures"].items())
    ) or "none"

    terminal = (
        f"{current}; completed={snapshot['completed']}; "
        f"best={_display_value(best_score)}; drift={_display_value(best_drift, ' cm')}; "
        f"MG90S={_display_value(best_load, '%')}; failures={failure_text}"
    )
    cells = (
        ("Current trial", current),
        ("Completed trials", snapshot["completed"]),
        ("Best score", _display_value(best_score)),
        ("Best max drift", _display_value(best_drift, " cm")),
        ("Best peak MG90S", _display_value(best_load, "%")),
        ("Latest score", _display_value(latest_score)),
        ("Latest max drift", _display_value(latest_drift, " cm")),
        ("Latest peak MG90S", _display_value(latest_load, "%")),
        ("Failure breakdown", failure_text),
    )
    body = "\n".join(
        f"<tr><th>{html.escape(str(label))}</th><td>{html.escape(str(value))}</td></tr>"
        for label, value in cells
    )
    document = (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<meta http-equiv=\"refresh\" content=\"{refresh_seconds}\">"
        "<title>Arena dashboard</title>"
        "<style>body{font:15px system-ui;margin:2rem;max-width:70rem}"
        "table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.6rem;"
        "border-bottom:1px solid #ccc}th{width:12rem}</style></head><body>"
        "<h1>Arena monitor</h1><p>Passive status snapshot; auto-refresh enabled.</p>"
        f"<table><tbody>{body}</tbody></table></body></html>\n"
    )
    return terminal, document


def _write_dashboard(document: str) -> None:
    temporary_path = DASHBOARD_PATH.with_name(DASHBOARD_PATH.name + ".tmp")
    temporary_path.write_text(document, encoding="utf-8")
    temporary_path.replace(DASHBOARD_PATH)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--once", action="store_true", help="Write one snapshot and exit.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval < 10.0:
        parser.error("--interval must be finite and at least 10 seconds to keep monitoring overhead low.")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    refresh_seconds = max(10, int(args.interval))
    while True:
        terminal, document = _render(_snapshot(), refresh_seconds)
        _write_dashboard(document)
        print(terminal, flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
