"""Compile and verify the host-only C++ champion port against its Python policy."""

import argparse
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "firmware" / "pico_champion_cpp" / "main.cpp"
sys.path.insert(0, str(ROOT / "src"))
from hexapod_core.policies.pico_champion import PicoChampionPolicy


JOINT_SCALE = (0.072, 0.18, 0.18) * 6
JOINT_DIRECTION = (
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, -1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, -1.0,
)
SIDE_SIGN = (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0)
TRIPOD_A = (True, False, True, False, True, False)
MIDDLE_LEG = (False, True, False, False, True, False)
REST_POSE = (0.0, 0.15, 1.25) * 6


def _vcvars_path():
    explicit = os.environ.get("VS_VCVARS64")
    candidates = [Path(explicit)] if explicit else []
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    candidates.extend((
        Path(program_files_x86)
        / "Microsoft Visual Studio"
        / "2019"
        / "BuildTools"
        / "VC"
        / "Auxiliary"
        / "Build"
        / "vcvars64.bat",
        Path(program_files_x86)
        / "Microsoft Visual Studio"
        / "2022"
        / "BuildTools"
        / "VC"
        / "Auxiliary"
        / "Build"
        / "vcvars64.bat",
    ))
    return next((path for path in candidates if path.is_file()), None)


def _compile(executable):
    if os.name == "nt":
        compiler = shutil.which("cl.exe")
        arguments = [
            "/nologo",
            "/O2",
            "/EHsc",
            "/std:c++17",
            "/DPICO_CHAMPION_HOST_TEST=1",
            str(SOURCE),
            f"/Fe:{executable}",
        ]
        if compiler:
            command = [compiler, *arguments]
        else:
            vcvars = _vcvars_path()
            if vcvars is None:
                raise RuntimeError(
                    "MSVC was not found. Set VS_VCVARS64 or install Visual Studio C++ Build Tools."
                )
            cmd = shutil.which("cmd.exe") or os.environ.get("COMSPEC", "cmd.exe")
            build_script = executable.parent / "build_cpp.cmd"
            build_script.write_text(
                "\r\n".join((
                    "@echo off",
                    f'call "{vcvars}" >nul',
                    "if errorlevel 1 exit /b %errorlevel%",
                    "cl /nologo /O2 /EHsc /std:c++17 "
                    f'/DPICO_CHAMPION_HOST_TEST=1 "{SOURCE}" /Fe:"{executable}"',
                    "exit /b %errorlevel%",
                    "",
                )),
                encoding="ascii",
            )
            command = [cmd, "/d", "/c", build_script.name]
            completed = subprocess.run(
                command,
                cwd=executable.parent,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode:
                raise RuntimeError(
                    "C++ host compile failed:\n"
                    + completed.stdout
                    + completed.stderr
                )
            return
    else:
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            raise RuntimeError("No C++17 compiler found (tried c++, g++, and clang++).")
        command = [
            compiler,
            "-O2",
            "-std=c++17",
            "-DPICO_CHAMPION_HOST_TEST=1",
            str(SOURCE),
            "-o",
            str(executable),
        ]

    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            "C++ host compile failed:\n"
            + completed.stdout
            + completed.stderr
        )


def _observations(count):
    generator = random.Random(20261128)
    observations = []
    for sample in range(count):
        yaw = generator.uniform(-0.3, 0.3)
        phase = sample * 0.071
        observation = [
            math.cos(yaw / 2.0),
            0.0,
            0.0,
            math.sin(yaw / 2.0),
            *(generator.uniform(-0.15, 0.15) for _ in range(3)),
            *(generator.uniform(-1.0, 1.0) for _ in range(18)),
            math.sin(phase),
            math.cos(phase),
            generator.uniform(-0.05, 0.05),
            generator.uniform(-0.2, 0.2),
        ]
        if len(observation) != 29:
            raise AssertionError(f"Test observation has {len(observation)} values, expected 29.")
        observations.append(observation)
    return observations


def _expected_pulses(observation, action, tick):
    phase = math.atan2(observation[25], observation[26])
    ramp = min(1.0, tick * 0.02 / 0.4)
    qw, qx, qy, qz = observation[:4]
    yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    yaw_bias = -0.14 * yaw
    pulses = []
    for leg in range(6):
        first = leg * 3
        leg_phase = phase + (0.0 if TRIPOD_A[leg] else math.pi)
        amplitude_factor = 1.0 if MIDDLE_LEG[leg] else 0.85
        lift = max(0.0, math.cos(leg_phase)) * 0.28 * ramp
        hip_base = SIDE_SIGN[leg] * 0.26 * ramp * amplitude_factor * math.sin(leg_phase)
        yaw_correction = SIDE_SIGN[leg] * yaw_bias
        base = (hip_base + yaw_correction, 0.15 - lift, 1.25 + lift * 0.5)
        for joint in range(3):
            index = first + joint
            smoothed_action = 0.4 * action[index] + 0.6 * observation[7 + index]
            target = base[joint] + smoothed_action * JOINT_SCALE[index]
            delta = max(-0.85, min(0.85, target - REST_POSE[index]))
            pulses.append(max(800.0, min(2200.0, 1500.0 + JOINT_DIRECTION[index] * delta * 823.5294)))
    return pulses


def _run_host_tests(executable, sample_count):
    observations = _observations(sample_count)
    frame_input = "".join(
        "OBS," + ",".join(format(value, ".9g") for value in observation) + "\n"
        for observation in observations
    )
    completed = subprocess.run(
        [str(executable)],
        input=frame_input,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [line.split(",") for line in completed.stdout.splitlines() if line.startswith("RESULT,")]
    if len(rows) != sample_count:
        raise RuntimeError(
            f"C++ host returned {len(rows)} results for {sample_count} observations:\n"
            f"{completed.stdout}{completed.stderr}"
        )

    policy = PicoChampionPolicy()
    max_action_error_rad = 0.0
    max_pulse_error_us = 0.0
    max_inference_us = 0
    for tick, (observation, row) in enumerate(zip(observations, rows)):
        if len(row) != 2 + 18 + 18:
            raise RuntimeError(f"Malformed C++ result row with {len(row)} columns.")
        inference_us = int(row[1])
        actual_action = [float(value) for value in row[2:20]]
        actual_pulses = [float(value) for value in row[20:38]]
        expected_action = policy.predict_residual(observation)
        max_action_error_rad = max(
            max_action_error_rad,
            *(abs(actual - expected) * scale
              for actual, expected, scale in zip(actual_action, expected_action, JOINT_SCALE)),
        )
        expected_pulses = _expected_pulses(observation, actual_action, tick)
        max_pulse_error_us = max(
            max_pulse_error_us,
            *(abs(actual - expected) for actual, expected in zip(actual_pulses, expected_pulses)),
        )
        if any(value < 800.0 or value > 2200.0 for value in actual_pulses):
            raise AssertionError("C++ pulse output was outside the 800-2200 us bounds.")
        max_inference_us = max(max_inference_us, inference_us)

    if max_action_error_rad >= 1e-5:
        raise AssertionError(f"Action parity error {max_action_error_rad:.9g} rad exceeds 1e-5 rad.")
    if max_pulse_error_us >= 0.01:
        raise AssertionError(f"Pulse mapping error {max_pulse_error_us:.9g} us exceeds 0.01 us.")
    return max_action_error_rad, max_pulse_error_us, max_inference_us


def _run_benchmark(executable):
    completed = subprocess.run(
        [str(executable), "--bench"],
        capture_output=True,
        text=True,
        check=True,
    )
    fields = completed.stdout.strip().split(",")
    if len(fields) != 4 or fields[0] != "BENCH":
        raise RuntimeError(f"Unexpected C++ benchmark output: {completed.stdout!r}")
    return float(fields[1]), float(fields[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive.")

    with TemporaryDirectory(prefix="pico-champion-cpp-") as directory:
        executable = Path(directory) / ("pico_champion_host.exe" if os.name == "nt" else "pico_champion_host")
        _compile(executable)
        action_error, pulse_error, sample_max_us = _run_host_tests(executable, args.samples)
        mean_us, max_us = _run_benchmark(executable)

    print(f"Host C++ parity: PASS ({args.samples} observations)")
    print(f"max_action_error_rad={action_error:.9g}")
    print(f"max_pulse_error_us={pulse_error:.9g}")
    print(f"max_sample_inference_us={sample_max_us}")
    print(f"host_mean_us={mean_us:.6f}")
    print(f"host_max_us={max_us:.6f}")
    print("RP2350 timing is not measured by this host-only test.")


if __name__ == "__main__":
    main()
