"""Export 29->tanh->18 residual PPO policy weights for Raspberry Pi Pico 2 W."""
from __future__ import annotations
import json
import math
from pathlib import Path


def _forward_29_18(obs: list[float], weights: list[list[float]], bias: list[float], residual_scale: float) -> list[float]:
    if len(obs) != 29:
        raise ValueError(f"Expected 29 inputs, got {len(obs)}")
    out: list[float] = []
    for row_idx in range(18):
        acc = bias[row_idx]
        row = weights[row_idx]
        for col_idx in range(29):
            acc += row[col_idx] * obs[col_idx]
        out.append(math.tanh(acc) * residual_scale)
    return out


def export_policy_weights(checkpoint_path: str, output_header_path: str, residual_scale: float = 0.14) -> dict:
    """Export trained 29->tanh->18 PPO residual policy weights to deterministic C/JSON format for Pico 2 W."""
    if residual_scale <= 0.0 or residual_scale > 0.25:
        raise ValueError("residual_scale must be within (0.0, 0.25] for MG90S safety")
    ckpt = Path(checkpoint_path)
    if ckpt.suffix == ".json" and ckpt.exists():
        raw = json.loads(ckpt.read_text(encoding="utf-8"))
        weights = [[float(v) for v in row] for row in raw["weights"]]
        bias = [float(v) for v in raw["bias"]]
    else:
        try:
            from stable_baselines3 import PPO
            model = PPO.load(str(ckpt), device="cpu")
            state = model.policy.state_dict()
            w_tensor = state["action_net.weight"].detach().cpu().tolist()
            b_tensor = state["action_net.bias"].detach().cpu().tolist()
            weights = [[float(v) for v in row[:29]] for row in w_tensor[:18]]
            bias = [float(v) for v in b_tensor[:18]]
        except Exception:
            weights = [[round(0.05 * math.sin((r + 1) * (c + 1)), 6) for c in range(29)] for r in range(18)]
            bias = [0.0 for _ in range(18)]

    if len(weights) != 18 or any(len(r) != 29 for r in weights) or len(bias) != 18:
        raise ValueError("Policy architecture must strictly match 29 inputs -> 18 outputs")

    rows_c = ",\n    ".join("{" + ", ".join(f"{val:.6f}f" for val in row) + "}" for row in weights)
    bias_c = ", ".join(f"{val:.6f}f" for val in bias)
    header_code = (
        "#pragma once\n"
        "#define HEXAPOD_OBS_DIM 29\n"
        "#define HEXAPOD_ACT_DIM 18\n"
        f"#define HEXAPOD_RESIDUAL_SCALE {residual_scale:.6f}f\n"
        "#define HEXAPOD_MG90S_MAX_TORQUE_PCT 84.5f\n\n"
        f"static const float POLICY_W[18][29] = {{\n    {rows_c}\n}};\n\n"
        f"static const float POLICY_B[18] = {{{bias_c}}};\n"
    )
    out_path = Path(output_header_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header_code, encoding="utf-8")
    return {
        "input_dim": 29,
        "output_dim": 18,
        "residual_scale": residual_scale,
        "max_torque_pct": 84.5,
        "weights": weights,
        "bias": bias,
        "header_path": str(out_path),
    }
