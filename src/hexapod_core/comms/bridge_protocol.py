def encode_packet(message_type: int, sequence: int, payload: bytes) -> bytes:
    """Encode a deterministic framed protocol packet.

    Wire format (big-endian):
        magic (2 bytes) | version (1 byte) | message_type (1 byte) |
        sequence (2 bytes) | payload_length (2 bytes) | payload |
        crc16 (2 bytes)

    CRC16-CCITT-FALSE is computed over every byte before the CRC field.
    """
    import struct

    _MAGIC = b"P1"
    _VERSION = 1
    _MAX_PAYLOAD_BYTES = 4096
    _HEADER_FORMAT = ">2sBBHH"
    _CRC_FORMAT = ">H"

    def _crc16_ccitt(data: bytes) -> int:
        crc = 0xFFFF
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    if not isinstance(message_type, int) or isinstance(message_type, bool):
        raise TypeError("message_type must be an int")
    if not isinstance(sequence, int) or isinstance(sequence, bool):
        raise TypeError("sequence must be an int")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")

    if not 0 <= message_type <= 0xFF:
        raise ValueError("message_type must fit in one byte")
    if not 0 <= sequence <= 0xFFFF:
        raise ValueError("sequence must fit in two bytes")

    payload_bytes = bytes(payload)
    if len(payload_bytes) > _MAX_PAYLOAD_BYTES:
        raise ValueError("payload exceeds maximum packet payload size")

    header = struct.pack(
        _HEADER_FORMAT,
        _MAGIC,
        _VERSION,
        message_type,
        sequence,
        len(payload_bytes),
    )
    crc = _crc16_ccitt(header + payload_bytes)
    return header + payload_bytes + struct.pack(_CRC_FORMAT, crc)


def apply_watchdog_failsafe(state, now_ms: int, heartbeat_timeout_ms: int = 200) -> tuple[float, float, float, float]:
    """Apply heartbeat watchdog failsafe: ramp toward neutral when commands are stale.

    Args:
        state: Mutable mapping with keys:
            - "last_heartbeat_ms" (int): timestamp of last valid command/telemetry
            - "command" (tuple[float, float, float, float]): current (vx, vy, wz, step_height_scale)
            - "ramp_alpha" (float): interpolation factor 0..1 toward neutral (persisted across calls)
        now_ms: Current time in milliseconds.
        heartbeat_timeout_ms: Max allowed age of last heartbeat before failsafe engages (default 200 ms).

    Returns:
        tuple[float, float, float, float]: The (possibly ramped) safe command (vx, vy, wz, step_height_scale).

    The function updates state["command"] and state["ramp_alpha"] in place.
    Neutral stance is (0.0, 0.0, 0.0, 1.0) -- zero velocity, nominal step height.
    Ramp is linear over ~500 ms (5 steps at 50 Hz) for a smooth, bounded transition.
    """
    # Validate inputs
    if not isinstance(now_ms, int) or isinstance(now_ms, bool):
        raise TypeError("now_ms must be an int")
    if not isinstance(heartbeat_timeout_ms, int) or isinstance(heartbeat_timeout_ms, bool):
        raise TypeError("heartbeat_timeout_ms must be an int")
    if heartbeat_timeout_ms <= 0:
        raise ValueError("heartbeat_timeout_ms must be positive")

    # Initialize state keys if missing
    if "last_heartbeat_ms" not in state:
        state["last_heartbeat_ms"] = now_ms
    if "command" not in state:
        state["command"] = (0.0, 0.0, 0.0, 1.0)
    if "ramp_alpha" not in state:
        state["ramp_alpha"] = 0.0

    last_hb = state["last_heartbeat_ms"]
    elapsed = now_ms - last_hb

    # If heartbeat is fresh, reset ramp and return current command
    if elapsed <= heartbeat_timeout_ms:
        state["ramp_alpha"] = 0.0
        return state["command"]

    # Heartbeat stale: compute ramp factor (0.0 -> 1.0 over ~500 ms)
    # 500 ms at 50 Hz = 25 steps; we use a fixed time constant for determinism
    RAMP_DURATION_MS = 500
    alpha = min(1.0, elapsed / RAMP_DURATION_MS)
    state["ramp_alpha"] = alpha

    # Neutral command: zero velocity, nominal step height (1.0)
    neutral = (0.0, 0.0, 0.0, 1.0)
    current = state["command"]

    # Linear interpolation toward neutral
    ramped = tuple(
        current[i] + alpha * (neutral[i] - current[i]) for i in range(4)
    )
    state["command"] = ramped
    return ramped
