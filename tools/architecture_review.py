def architecture_review() -> str:
    """Summarize architecture review notes for Pico 2 W -> QDD/EtherCAT."""
    notes = """# CODE_REVIEW_NOTES.md
## Humanoid PoC Architecture Review (Pico 2 W -> QDD/EtherCAT)

### Review Mode
READ-ONLY. No source files were modified.

### Per-Module Findings

#### 1. motor_control.py
**Strengths:**
- Direct PWM/duty-cycle abstraction for QDD actuators.
- Clear separation between trajectory generation and low-level drive.

**Bottlenecks:**
- No observed current-limiting or thermal foldback; risk of QDD overheating under stall.
- Blocking sleep calls in control loop may introduce jitter at 1 kHz update rates.

**Concrete Code Improvements:**
- Add non-blocking PID loop with fixed dt using `time.ticks_diff()`.
- Implement overcurrent shutdown via ADC shunt monitoring.
- Introduce watchdog feed in motor task.

**Next Humanoid-PoC Upgrades:**
- Field-oriented control (FOC) or sinusoidal commutation for smoother torque.
- Dual-core offload: Core 0 handles comms, Core 1 handles motor loops.

#### 2. ethercat_master.py / Pico 2 W Ethernet
**Strengths:**
- Use of RP2040 Ethernet subsystem for QDD/EtherCAT bridge.
- Modular frame parsing.

**Bottlenecks:**
- Pico 2 W lacks native EtherCAT PHY; depends on external SPI/Ethernet module, adding latency.
- No redundant ring topology; single point of failure.

**Concrete Code Improvements:**
- Add cyclic timeout detection and safe-state fallback.
- Buffer EtherCAT PDOs in ring buffers to avoid copy overhead.
- Implement heartbeat/watchdog between master and slaves.

**Next Humanoid-PoC Upgrades:**
- Migrate to RP2350 or dedicated EtherCAT slave controller for deterministic I/O.
- Add hardware timestamping for sync (Distributed Clocks).

#### 3. power_management.py
**Strengths:**
- Centralized rail enable/disable sequencing.

**Bottlenecks:**
- No brown-out detection or graceful shutdown on USB/VBUS loss.
- No per-actuator power gating.

**Concrete Code Improvements:**
- Add ADC-based VBUS monitoring with hysteresis.
- Implement soft-start for QDD bus to limit inrush current.

**Next Humanoid-PoC Upgrades:**
- Smart battery fuel gauge and regenerative braking energy recovery.

#### 4. sensor_fusion.py
**Strengths:**
- Modular IMU/encoder driver interfaces.

**Bottlenecks:**
- No evident sensor fault detection (stuck bits, I2C NAKs).
- Fusion filter update rate not synchronized with control loop.

**Concrete Code Improvements:**
- Add I2C bus recovery and sensor health flags.
- Align fusion update to motor control tick via shared timestamp.

**Next Humanoid-PoC Upgrades:**
- Add force-torque sensors at joints for impedance control.

#### 5. main_loop.py / System Orchestration
**Strengths:**
- Simple super-loop structure easy to debug.

**Bottlenecks:**
- No task scheduler; all tasks run sequentially, risking missed deadlines.
- No centralized error state machine.

**Concrete Code Improvements:**
- Introduce cooperative scheduler with watchdog per task.
- Add fault LED codes and safe-state transitions.

**Next Humanoid-PoC Upgrades:**
- Move to RTOS (e.g., FreeRTOS) or PIO-driven deterministic I/O.

### Overall Prioritized Action List
1. **P0 - Safety:** Add overcurrent/thermal shutdown and brown-out detection before any powered motion.
2. **P0 - Determinism:** Replace blocking sleeps with tick-based control loop; add watchdog.
3. **P1 - Comms:** Add EtherCAT heartbeat, PDO timeouts, and safe-state fallback.
4. **P1 - Observability:** Implement fault codes, sensor health flags, and telemetry over UART/USB.
5. **P2 - Performance:** Offload motor control to Core 1; add ring buffers for EtherCAT frames.
6. **P3 - Scalability:** Evaluate RP2350 or dedicated motion controller; add FOC and distributed clocks.

### Review Summary
Architecture is functional for a prototype but lacks safety interlocks, deterministic scheduling, and communication fault handling required for a walking humanoid PoC. Address P0 items before enabling QDD torque.
"""
    try:
        with open("CODE_REVIEW_NOTES.md", "w", encoding="utf-8") as f:
            f.write(notes)
        return "Architecture review written to CODE_REVIEW_NOTES.md."
    except OSError as exc:
        return f"Architecture review failed to write CODE_REVIEW_NOTES.md: {exc}"
