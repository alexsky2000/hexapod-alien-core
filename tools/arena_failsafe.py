"""Low-cost run-state and stop-request helpers shared by arena runners."""

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback


MIN_FREE_BYTES = 5_000_000_000
STATUS_INTERVAL_SECONDS = 5.0
STOP_CHECK_INTERVAL_SECONDS = 1.0


def stop_reason(root: Path, free_bytes: int | None = None) -> str | None:
    if (root / "STOP_ARENA").is_file():
        return "STOP_ARENA flag present"
    available = shutil.disk_usage(root).free if free_bytes is None else free_bytes
    if available < MIN_FREE_BYTES:
        return f"free space below 5 GB ({available} bytes)"
    return None


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {**payload, "updated_at": datetime.now(timezone.utc).isoformat()}
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    temporary_path.replace(path)


class StopState:
    def __init__(self, root: Path):
        self.root = root
        self.reason: str | None = None
        self._last_check = 0.0

    def poll(self, *, force: bool = False) -> str | None:
        now = time.monotonic()
        if self.reason is None and (force or now - self._last_check >= STOP_CHECK_INTERVAL_SECONDS):
            self.reason = stop_reason(self.root)
            self._last_check = now
        return self.reason


class TrialProgressCallback(BaseCallback):
    def __init__(
        self,
        *,
        root: Path,
        status_path: Path,
        stop_state: StopState,
        run_name: str,
        trial_number: int,
        trial_target: int | None,
        stage: str,
        stage_start: int,
        stage_target: int,
        total_target: int,
    ):
        super().__init__(verbose=0)
        self.root = root
        self.status_path = status_path
        self.stop_state = stop_state
        self.run_name = run_name
        self.trial_number = trial_number
        self.trial_target = trial_target
        self.stage = stage
        self.stage_start = stage_start
        self.stage_target = stage_target
        self.total_target = total_target
        self._last_status = 0.0

    def _on_step(self) -> bool:
        self.stop_state.poll()
        now = time.monotonic()
        if now - self._last_status >= STATUS_INTERVAL_SECONDS:
            stage_steps = max(0, self.num_timesteps - self.stage_start)
            write_status(self.status_path, {
                "run": self.run_name,
                "state": "stop_requested" if self.stop_state.reason else "training",
                "trial": self.trial_number,
                "trial_target": self.trial_target,
                "stage": self.stage,
                "stage_steps": min(stage_steps, self.stage_target),
                "stage_target": self.stage_target,
                "total_target": self.total_target,
                "stop_reason": self.stop_state.reason,
            })
            self._last_status = now
        return True
