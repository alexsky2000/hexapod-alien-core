# Hexapod Alien-Tech Rules (Pico 2 W / MG90S -> QDD/EtherCAT)
## 0. Mandatory 1-10 Difficulty Triage (Runs First)
- Score 1-10 (math, latency, hardware risk). Both free AIs state score; higher wins EXCEPT Score 8-10 (Paid) which requires BOTH free AIs to agree.
- 1-3 (Routine): 1 free model, instant 1-pass, zero debate.
- 4-6 (Standard): 2 free models, 2-cycle Ping-Pong (Builder vs Hardware Critic).
- 7-8 (Hard): Free team + 1 paid reasoner, deep thinking + benchmark_arena.py.
- 9-10 (God Mode): Swap to 3 paid flagships, max reasoning, log in DECISIONS.md, then revert to free.

## 1. Zero Dead Ends, Design Patterns & MG90S Limits
- Strategy Pattern: High-level RL/kinematics uses SI units ONLY (rad, rad/s, Nm). Isolate hardware PWM/pins in `firmware/driver_*.cpp`.
- Baseline to Beat: Official `trial_11` (`Score: 51.34`, `Dist: 87.9cm`, `Drift: 3.8cm`, `MG90S_Avg: 45.5%`). `MG90S_Peak` hit `100.0%` on all runs—prioritize phase-staggered torque smoothing.
- Keep residual policy interface compatible with `29 inputs -> tanh -> 18 outputs` at `50 Hz` (`clock_hz: 1.8`, `residual_scale: 0.14`).
- Zero dynamic heap allocation (`malloc`/`new`) inside C++ real-time loops.

## 2. Token Economy, Anti-Drift & Single Source of Truth
- Output unified diffs or modified functions ONLY. Never repeat unchanged files or add filler chatter.
- Read `tools/REPO_MAP.md` and target files from disk before editing. Never trust chat memory or `archive/`.
- Copilot is the SOLE disk writer. External MCP models (Gemini / Ollama / Paid) must return unified diff patches.
- After any file/function change, run `python tools/update_map.py`.

## 3. Autonomy & Mandatory Human Checkpoints
- Autonomous in `src/hexapod_core/sim/`, `tests/`, and 1-7 math/RL loops: generate variants, benchmark against `data/baselines/official_record.json`, commit wins to Git, max 3 Ping-Pong error cycles.
- STOP and output `[HUMAN CHECK REQUIRED]` before:
  1) Editing `firmware/hal_actuator.h` safety limits/kill-switch/voltages,
  2) Calling paid models (Score 8-10),
  3) 3-strike error deadlock, or
  4) High-frequency jitter (>20Hz) sim-to-real reward hacks.

## 4. Local Free-Model Swarm
- For a multi-step request, call `swarm_decompose` first or explicitly split the work into staged subtasks with specialties and token budgets.
- Delegate isolated coding, test-generation, documentation, and review work through `swarm_delegate`; use `swarm_audit` for an independent cross-family review and attach the writer provider/model in `context`.
- Keep Copilot responsible for workspace edits. For function edits, use `swarm_delegate` with `target_file` and `target_function`; the server applies only sandbox-validated edits through `smart_agent.py`.
- Use `swarm_status` to inspect configured providers, per-model quotas, token usage, and ELO before planning provider-heavy work. Missing keys are skipped automatically.
- Never put API keys, credentials, private source, or other sensitive material into provider prompts. Supplying `target_file` and `target_function` sends that function's source to the selected provider, so use this path only for code cleared for external processing; provider calls transmit prompt text.
- If an unavailable free provider would materially improve throughput, tell the user which key from `.env.example` would enable it. Never request that the user paste a secret into chat; they can add it to their local `.env`.
