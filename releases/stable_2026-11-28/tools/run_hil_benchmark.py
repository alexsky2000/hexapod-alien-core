"""Deploy and benchmark the Pico compute-only policy over USB serial."""

import argparse
import importlib.util
import math
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIRMWARE_PATH = ROOT / "firmware" / "pico_hil_node.py"
BAUD_RATE = 115_200
LOOP_PERIOD_US = 20_000


class MpremoteError(RuntimeError):
    pass


def _find_port(explicit_port: str | None) -> str:
    from serial.tools import list_ports

    if explicit_port:
        return explicit_port
    matching = [
        port.device for port in list_ports.comports()
        if port.vid == 0x2E8A and port.pid == 0x0005
    ]
    if len(matching) != 1:
        raise RuntimeError(
            "Expected exactly one RP2350 USB serial port (VID 2E8A, PID 0005); "
            f"found {matching!r}. Pass --port to select one explicitly."
        )
    return matching[0]


def _mpremote(port: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    executable = shutil.which("mpremote")
    if executable is not None:
        command = [executable]
    elif importlib.util.find_spec("mpremote") is not None:
        command = [sys.executable, "-m", "mpremote"]
    else:
        raise RuntimeError("mpremote is missing; install the project 'hil' extra.")
    result = subprocess.run(
        [*command, "connect", port, *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise MpremoteError(
            f"mpremote {' '.join(arguments)} failed: {result.stderr.strip() or result.stdout.strip()}"
        )
    return result


def _device_has_module(output: str) -> bool:
    return any(line.strip().endswith("pico_hil_node.py") for line in output.splitlines())


def _read_until(connection, marker: bytes, timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    collected = bytearray()
    while time.monotonic() < deadline:
        value = connection.read(1)
        if value:
            collected.extend(value)
            if marker in collected:
                return bytes(collected)
    raise TimeoutError(
        f"Timed out waiting for {marker!r}; received {bytes(collected[-500:])!r}."
    )


def _read_response(connection, prefix: str, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    received = []
    while time.monotonic() < deadline:
        raw_line = connection.readline()
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        received.append(line)
        if line.startswith(prefix):
            return line
    raise TimeoutError(
        f"Timed out waiting for {prefix!r}; recent serial output: {received[-8:]!r}."
    )


def _verify_watchdog_reset(port: str) -> None:
    import serial

    deadline = time.monotonic() + 4.0
    connection = None
    last_error = None
    while connection is None:
        try:
            connection = serial.Serial(port, BAUD_RATE, timeout=0.1, write_timeout=1.0)
        except serial.SerialException as error:
            last_error = error
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Could not reconnect to {port} after the 100 ms watchdog interval: "
                    f"{last_error}"
                ) from error
            time.sleep(0.1)
    try:
        connection.reset_input_buffer()
        connection.write(b"print('WDT_RESET_CONFIRMED')\r\n")
        _read_until(connection, b"WDT_RESET_CONFIRMED", timeout=2.0)
    finally:
        connection.close()
    print("Hardware watchdog reset confirmed after USB input stopped.", flush=True)


def _observations(count: int):
    source = random.Random(20261128)
    for index in range(count):
        phase = index * 0.071
        observation = [
            1.0, 0.0, 0.0, 0.0,
            *(source.uniform(-0.15, 0.15) for _ in range(3)),
            *(source.uniform(-1.0, 1.0) for _ in range(18)),
            math.sin(phase),
            math.cos(phase),
            source.uniform(-0.05, 0.05),
            source.uniform(-0.2, 0.2),
        ]
        if len(observation) != 29:
            raise AssertionError(f"Generated malformed observation ({len(observation)} values).")
        yield observation


def _percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(int((len(ordered) - 1) * fraction), len(ordered) - 1)]


def _run_benchmark(port: str, samples: int) -> int:
    import serial

    sys.path.insert(0, str(ROOT / "src"))
    from hexapod_core.policies.pico_champion import (
        POLICY_METADATA,
        PicoChampionPolicy,
    )

    policy = PicoChampionPolicy()
    policy_config = POLICY_METADATA["config"]
    residual_scale = float(policy_config["residual_scale"])
    hip_scale_ratio = float(policy_config["hip_scale_ratio"])
    joint_scales = [
        residual_scale * (hip_scale_ratio if joint_index % 3 == 0 else 1.0)
        for _leg in range(6)
        for joint_index in range(3)
    ]
    latencies_us = []
    round_trips_us = []
    parity_max_rad = 0.0
    node_started = False
    connection = serial.Serial(
        port,
        BAUD_RATE,
        timeout=0.1,
        write_timeout=1.0,
    )
    try:
        connection.reset_input_buffer()
        connection.write(b"\x03\x03\r")
        _read_until(connection, b">>> ", timeout=5.0)
        connection.write(b"import pico_hil_node; pico_hil_node.run()\r\n")
        _read_response(connection, "READY,COMPUTE_ONLY,1", timeout=5.0)
        node_started = True
        connection.write(b"ARM\n")
        _read_response(connection, "ARMED,COMPUTE_ONLY", timeout=2.0)

        schedule_start = time.perf_counter()
        for sample_index, observation in enumerate(_observations(samples)):
            scheduled_at = schedule_start + sample_index * (LOOP_PERIOD_US / 1_000_000.0)
            delay = scheduled_at - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)
            request = "OBS," + ",".join(format(value, ".9g") for value in observation) + "\n"
            sent_at = time.perf_counter_ns()
            connection.write(request.encode("ascii"))
            response = _read_response(connection, "RESULT,", timeout=2.0)
            received_at = time.perf_counter_ns()
            fields = response.split(",")
            if len(fields) != 2 + 18:
                raise RuntimeError(f"Malformed firmware action response: {response!r}")
            inference_us = int(fields[1])
            action = [float(value) for value in fields[2:]]
            expected = policy.predict_residual(observation)
            error_rad = max(
                abs(actual - reference) * scale
                for actual, reference, scale in zip(action, expected, joint_scales)
            )
            parity_max_rad = max(parity_max_rad, error_rad)
            latencies_us.append(inference_us)
            round_trips_us.append((received_at - sent_at) // 1_000)
        connection.write(b"KILL\n")
        _read_response(connection, "KILLED,NEUTRAL", timeout=0.5)
        node_started = False
        connection.close()
        time.sleep(0.15)
        _verify_watchdog_reset(port)
    finally:
        if node_started:
            try:
                connection.write(b"KILL\n")
                _read_response(connection, "KILLED,NEUTRAL", timeout=0.5)
                connection.write(b"EXIT\n")
                _read_response(connection, "EXITING,NEUTRAL", timeout=0.5)
            except (serial.SerialException, TimeoutError, OSError) as error:
                print(f"Warning: serial shutdown did not complete cleanly: {error}", file=sys.stderr)
        if connection.is_open:
            connection.close()

    print(
        f"Samples={len(latencies_us)}; inference_us mean/p95/max="
        f"{statistics.mean(latencies_us):.1f}/{_percentile(latencies_us, 0.95)}/"
        f"{max(latencies_us)}; host_round_trip_us max={max(round_trips_us)}; "
        f"max_action_error={parity_max_rad:.8g} rad; "
        f"loop_budget={LOOP_PERIOD_US} us",
        flush=True,
    )
    if parity_max_rad >= 1e-4:
        raise AssertionError(f"Action parity error {parity_max_rad:.8g} rad exceeds 1e-4 rad.")
    if max(latencies_us) > LOOP_PERIOD_US:
        raise AssertionError(
            f"RP2350 inference latency {max(latencies_us)} us exceeds "
            f"the {LOOP_PERIOD_US} us loop budget."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="USB serial port (auto-detects RP2350 by default).")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument(
        "--confirm-compute-only",
        action="store_true",
        required=True,
        help="Confirm that no servos, battery, or external actuator power are connected.",
    )
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be at least 1.")
    port = _find_port(args.port)
    with tempfile.TemporaryDirectory(prefix="pico-hil-") as temporary_directory:
        backup_path = Path(temporary_directory) / "pico_hil_node.py"
        listing = _mpremote(port, "fs", "ls").stdout
        had_module = _device_has_module(listing)
        if had_module:
            _mpremote(port, "fs", "cp", ":pico_hil_node.py", str(backup_path))
        uploaded = False
        try:
            _mpremote(port, "fs", "cp", str(FIRMWARE_PATH), ":pico_hil_node.py")
            uploaded = True
            print(f"Running compute-only benchmark on {port} at 50 Hz.", flush=True)
            result = _run_benchmark(port, args.samples)
        finally:
            if uploaded:
                time.sleep(0.15)
                restore_args = (
                    ("fs", "cp", str(backup_path), ":pico_hil_node.py")
                    if had_module else ("fs", "rm", ":pico_hil_node.py")
                )
                deadline = time.monotonic() + 5.0
                while True:
                    try:
                        _mpremote(port, *restore_args)
                        break
                    except MpremoteError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.25)
        print(
            "Previous firmware module restored."
            if had_module else "Temporary firmware module removed.",
            flush=True,
        )
        return result


if __name__ == "__main__":
    raise SystemExit(main())
