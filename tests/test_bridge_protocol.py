"""Unit tests for bridge_protocol.py: packet encoding/decoding and watchdog failsafe."""

import unittest
import struct

from hexapod_core.comms.bridge_protocol import encode_packet, apply_watchdog_failsafe


class TestBridgeProtocol(unittest.TestCase):
    """Tests for the binary protocol and watchdog failsafe."""

    # Message type constants (matching protocol spec)
    MSG_COMMAND = 0x01
    MSG_TELEMETRY = 0x02
    MSG_HEARTBEAT = 0x03

    def _crc16_ccitt(self, data: bytes) -> int:
        """Reference CRC16-CCITT-FALSE implementation."""
        crc = 0xFFFF
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    def _decode_packet(self, packet: bytes):
        """Decode a packet for testing (mirrors encode_packet logic)."""
        if len(packet) < 8:
            raise ValueError("Packet too short for header")
        magic, version, msg_type, sequence, payload_len = struct.unpack(">2sBBHH", packet[:8])
        if magic != b"P1":
            raise ValueError("Invalid magic")
        if version != 1:
            raise ValueError("Unsupported version")
        if len(packet) < 8 + payload_len + 2:
            raise ValueError("Packet truncated")
        payload = packet[8:8 + payload_len]
        crc_received = struct.unpack(">H", packet[8 + payload_len:8 + payload_len + 2])[0]
        crc_computed = self._crc16_ccitt(packet[:8 + payload_len])
        if crc_received != crc_computed:
            raise ValueError("CRC mismatch")
        return msg_type, sequence, payload

    def test_command_telemetry_round_trips(self):
        """Test command and telemetry packet round-trip encoding/decoding."""
        # Test command packet
        cmd_payload = struct.pack(">ffffH", 0.25, 0.0, 0.5, 1.0, 1234)
        packet = encode_packet(self.MSG_COMMAND, 42, cmd_payload)
        msg_type, sequence, payload = self._decode_packet(packet)
        self.assertEqual(msg_type, self.MSG_COMMAND)
        self.assertEqual(sequence, 42)
        self.assertEqual(payload, cmd_payload)

        # Test telemetry packet (18 joint positions + 3 IMU + 6 contacts = 27 floats)
        telem_payload = struct.pack(">27f", *[0.0] * 27)
        packet = encode_packet(self.MSG_TELEMETRY, 43, telem_payload)
        msg_type, sequence, payload = self._decode_packet(packet)
        self.assertEqual(msg_type, self.MSG_TELEMETRY)
        self.assertEqual(sequence, 43)
        self.assertEqual(payload, telem_payload)

        # Test heartbeat packet (empty payload)
        packet = encode_packet(self.MSG_HEARTBEAT, 44, b"")
        msg_type, sequence, payload = self._decode_packet(packet)
        self.assertEqual(msg_type, self.MSG_HEARTBEAT)
        self.assertEqual(sequence, 44)
        self.assertEqual(payload, b"")

    def test_crc16_rejection(self):
        """Test that corrupted packets are rejected by CRC check."""
        payload = struct.pack(">ffffH", 0.1, 0.2, 0.3, 1.0, 100)
        packet = bytearray(encode_packet(self.MSG_COMMAND, 1, payload))

        # Corrupt the CRC (last 2 bytes)
        packet[-1] ^= 0xFF
        with self.assertRaises(ValueError) as ctx:
            self._decode_packet(bytes(packet))
        self.assertIn("CRC mismatch", str(ctx.exception))

        # Corrupt payload byte
        packet = bytearray(encode_packet(self.MSG_COMMAND, 2, payload))
        packet[8] ^= 0xFF  # Corrupt first payload byte
        with self.assertRaises(ValueError) as ctx:
            self._decode_packet(bytes(packet))
        self.assertIn("CRC mismatch", str(ctx.exception))

    def test_malformed_lengths(self):
        """Test that packets with invalid lengths are rejected."""
        payload = b"test"
        packet = encode_packet(self.MSG_COMMAND, 1, payload)

        # Truncate packet
        truncated = packet[:-1]
        with self.assertRaises(ValueError) as ctx:
            self._decode_packet(truncated)
        self.assertIn("truncated", str(ctx.exception).lower())

        # Payload length exceeds actual payload
        bad_packet = bytearray(packet)
        # Modify payload_length in header (bytes 6-7)
        bad_packet[6:8] = struct.pack(">H", len(payload) + 100)
        # Recompute CRC for the modified header
        crc = self._crc16_ccitt(bad_packet[:8])
        bad_packet[-2:] = struct.pack(">H", crc)
        with self.assertRaises(ValueError) as ctx:
            self._decode_packet(bytes(bad_packet))
        self.assertIn("truncated", str(ctx.exception).lower())

    def test_watchdog_neutral_stance_ramp(self):
        """Test the 200 ms watchdog neutral-stance ramp behavior."""
        state = {
            "last_heartbeat_ms": 1000,
            "command": (0.3, 0.1, 0.5, 1.5),
            "ramp_alpha": 0.0,
        }

        # Fresh heartbeat (within 200 ms) -> no ramp, command unchanged
        result = apply_watchdog_failsafe(state, now_ms=1100, heartbeat_timeout_ms=200)
        self.assertEqual(result, (0.3, 0.1, 0.5, 1.5))
        self.assertEqual(state["ramp_alpha"], 0.0)
        self.assertEqual(state["command"], (0.3, 0.1, 0.5, 1.5))

        # Exactly at timeout boundary (200 ms) -> still fresh
        result = apply_watchdog_failsafe(state, now_ms=1200, heartbeat_timeout_ms=200)
        self.assertEqual(result, (0.3, 0.1, 0.5, 1.5))
        self.assertEqual(state["ramp_alpha"], 0.0)

        # Just past timeout (201 ms) -> ramp begins
        result = apply_watchdog_failsafe(state, now_ms=1201, heartbeat_timeout_ms=200)
        self.assertNotEqual(result, (0.3, 0.1, 0.5, 1.5))
        self.assertGreater(state["ramp_alpha"], 0.0)
        self.assertLess(state["ramp_alpha"], 1.0)

        # Ramp progresses deterministically with time
        alpha_1 = state["ramp_alpha"]
        cmd_1 = state["command"]

        result = apply_watchdog_failsafe(state, now_ms=1400, heartbeat_timeout_ms=200)
        alpha_2 = state["ramp_alpha"]
        cmd_2 = state["command"]

        self.assertGreater(alpha_2, alpha_1)
        # Each component should move toward neutral (0.0, 0.0, 0.0, 1.0)
        for i in range(3):  # vx, vy, wz -> 0.0
            self.assertLess(abs(cmd_2[i]), abs(cmd_1[i]))
        # step_height_scale -> 1.0
        self.assertLess(abs(cmd_2[3] - 1.0), abs(cmd_1[3] - 1.0))

        # After RAMP_DURATION_MS (500 ms) -> fully neutral
        result = apply_watchdog_failsafe(state, now_ms=1701, heartbeat_timeout_ms=200)
        self.assertEqual(state["ramp_alpha"], 1.0)
        self.assertEqual(result, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(state["command"], (0.0, 0.0, 0.0, 1.0))

        # Further calls stay at neutral
        result = apply_watchdog_failsafe(state, now_ms=2000, heartbeat_timeout_ms=200)
        self.assertEqual(result, (0.0, 0.0, 0.0, 1.0))

    def test_watchdog_heartbeat_reset(self):
        """Test that a fresh heartbeat resets the ramp."""
        state = {
            "last_heartbeat_ms": 1000,
            "command": (0.3, 0.1, 0.5, 1.5),
            "ramp_alpha": 0.0,
        }

        # Let it ramp partially
        apply_watchdog_failsafe(state, now_ms=1300, heartbeat_timeout_ms=200)
        self.assertGreater(state["ramp_alpha"], 0.0)

        # New heartbeat arrives
        state["last_heartbeat_ms"] = 1500
        state["command"] = (0.3, 0.1, 0.5, 1.5)
        result = apply_watchdog_failsafe(state, now_ms=1500, heartbeat_timeout_ms=200)

        # Ramp should reset, command should return to original
        self.assertEqual(state["ramp_alpha"], 0.0)
        self.assertEqual(result, (0.3, 0.1, 0.5, 1.5))
        self.assertEqual(state["command"], (0.3, 0.1, 0.5, 1.5))

    def test_watchdog_default_timeout(self):
        """Test default 200 ms timeout parameter."""
        state = {"last_heartbeat_ms": 1000, "command": (0.2, 0.0, 0.0, 1.0)}

        # At 1200 ms (200 ms elapsed) -> at boundary
        result = apply_watchdog_failsafe(state, now_ms=1200)
        self.assertEqual(result, (0.2, 0.0, 0.0, 1.0))

        # At 1201 ms (201 ms elapsed) -> past default timeout
        result = apply_watchdog_failsafe(state, now_ms=1201)
        self.assertNotEqual(result, (0.2, 0.0, 0.0, 1.0))

    def test_watchdog_state_initialization(self):
        """Test that missing state keys are initialized with defaults."""
        state = {}
        result = apply_watchdog_failsafe(state, now_ms=1000)
        self.assertEqual(result, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(state["last_heartbeat_ms"], 1000)
        self.assertEqual(state["command"], (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(state["ramp_alpha"], 0.0)

    def test_watchdog_input_validation(self):
        """Test input validation for apply_watchdog_failsafe."""
        state = {"last_heartbeat_ms": 1000, "command": (0.0, 0.0, 0.0, 1.0)}

        with self.assertRaises(TypeError):
            apply_watchdog_failsafe(state, now_ms="1000")
        with self.assertRaises(TypeError):
            apply_watchdog_failsafe(state, now_ms=1000.5)
        with self.assertRaises(TypeError):
            apply_watchdog_failsafe(state, now_ms=True)

        with self.assertRaises(TypeError):
            apply_watchdog_failsafe(state, now_ms=1000, heartbeat_timeout_ms="200")
        with self.assertRaises(TypeError):
            apply_watchdog_failsafe(state, now_ms=1000, heartbeat_timeout_ms=True)

        with self.assertRaises(ValueError):
            apply_watchdog_failsafe(state, now_ms=1000, heartbeat_timeout_ms=0)
        with self.assertRaises(ValueError):
            apply_watchdog_failsafe(state, now_ms=1000, heartbeat_timeout_ms=-100)

    def test_encode_packet_validation(self):
        """Test encode_packet input validation."""
        with self.assertRaises(TypeError):
            encode_packet("01", 1, b"test")
        with self.assertRaises(TypeError):
            encode_packet(True, 1, b"test")
        with self.assertRaises(ValueError):
            encode_packet(256, 1, b"test")

        with self.assertRaises(TypeError):
            encode_packet(1, "1", b"test")
        with self.assertRaises(ValueError):
            encode_packet(1, 65536, b"test")

        with self.assertRaises(TypeError):
            encode_packet(1, 1, "test")
        with self.assertRaises(ValueError):
            encode_packet(1, 1, b"x" * 5000)


if __name__ == "__main__":
    unittest.main()