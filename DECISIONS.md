# Architecture & Breakthrough Log
- [Baseline 2026-11-27] Imported official session `20261127_155922_d31c0e1d` (`trial_11` / `distilled_student`): Score 51.34 (50.46 distilled), 87.9 cm in 10s, 3.8 cm Y-drift, 45.5% avg MG90S load, 100% peak saturation.
- [Architecture] Enforced SI-unit Strategy Pattern (`hal_actuator.h` + `src/hexapod_core/`) so Pico 2 W / MG90S policies port cleanly to Teensy / Jetson / QDD EtherCAT.

- [Night arena 2026-11-28T07:54:45.997237+00:00] Trial 60: score 53.19, distance 103.5 cm, max drift 10.5 cm, peak MG90S 84.5%; model `runs/night_champion/models/20261128T054718_trial_0060.zip`; configuration `{"clock_hz": 2.1, "hip_scale_ratio": 0.4, "lr": 0.0003, "residual_scale": 0.18, "smooth_pen": 0.25, "y_pen": 2.0, "yaw_kp": 0.14, "yaw_pen": 4.0}` (previous best 51.34).

## Focused reflex verification 2026-11-28

- Optuna study: `focused_reflex_20261128`; 16 trials, 600,000 requested timesteps each, 12 `SubprocVecEnv` workers.
- PPO rollout alignment completed 614,400 aggregate timesteps per 600,000-step request (12 workers x 1,024-step rollouts); all 16 trials used the same setting.
- Fixed config: `clock_hz=2.1`, `residual_scale=0.18`, `y_pen=2.0`, `yaw_pen=4.0`, `smooth_pen=0.25`, `lr=0.0003`.
- Search space: `hip_scale_ratio=0.25..0.45` in 0.05 steps; `yaw_kp=0.12..0.22` in 0.02 steps. Optuna sampled 16 unique pairs from the 30-pair grid.
- Top grid candidate: trial 4, search score 46.73, config `{"clock_hz": 2.1, "hip_scale_ratio": 0.3, "lr": 0.0003, "residual_scale": 0.18, "smooth_pen": 0.25, "y_pen": 2.0, "yaw_kp": 0.16, "yaw_pen": 4.0}`.
- Paired validation scenarios (seed, friction, mass delta kg): `[[43101, 0.91, -0.014], [58237, 1.17, 0.006], [76493, 1.46, 0.026]]`.

| Policy | Seed | Friction | Mass delta (kg) | Score | Admissible | Distance (cm) | Worst drift (cm) | Mean MG90S (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| focused_candidate | 43101 | 0.910 | -0.014 | 74.86 | 1 | 101.20 | 4.20 | 42.6 |
| focused_candidate | 58237 | 1.170 | 0.006 | 41.24 | 1 | 85.30 | 11.30 | 43.6 |
| focused_candidate | 76493 | 1.460 | 0.026 | 45.75 | 1 | 66.50 | 1.80 | 43.8 |
| trial_60 | 43101 | 0.910 | -0.014 | 97.24 | 1 | 128.80 | 6.60 | 45.3 |
| trial_60 | 58237 | 1.170 | 0.006 | 71.21 | 1 | 104.10 | 6.90 | 46.1 |
| trial_60 | 76493 | 1.460 | 0.026 | 47.37 | 1 | 71.30 | 2.90 | 47.8 |

| Policy | Mean score | Worst-case score |
|:---|---:|---:|
| focused_candidate | 53.95 | 41.24 |
| trial_60 | 71.94 | 47.37 |

- Multi-seed winner: **trial_60** (mean score is primary; worst-case score breaks ties).
- Trial 60 reference config: `{"clock_hz": 2.1, "hip_scale_ratio": 0.4, "lr": 0.0003, "residual_scale": 0.18, "smooth_pen": 0.25, "y_pen": 2.0, "yaw_kp": 0.14, "yaw_pen": 4.0}`.
- Top-five distilled policy updated: False; score: not improved; Focused candidates did not exceed the existing top-five cutoff of 47.67.
