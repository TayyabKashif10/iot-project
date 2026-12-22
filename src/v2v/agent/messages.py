"""The V2V packet: 40 bytes, modelled on the SAE J2735 basic safety message.

Cars exchange these bytes, never Python objects. Fields are quantised, so the
receiver sees what a real receiver would see.
"""

from __future__ import annotations

import binascii
import math
import struct
from dataclasses import dataclass

_FMT = struct.Struct("<BBHIIiiHHhHHHBBH")
VERSION = 1
STATUS, HARD_BRAKING = 0, 1
TURNS = "?slr"


@dataclass(frozen=True)
class Message:
    kind: int
    seq: int
    sender: int
    t: float                # s, when the state was measured
    x: float
    y: float
    speed: float
    heading: float          # rad, CCW from east
    accel: float
    length: float
    width: float
    pos_std: float
    turn: str               # intent at the next junction: s, l, r or ?
    braking: bool
    yielding: bool

    def encode(self) -> bytes:
        flags = self.braking | self.yielding << 1
        body = _FMT.pack(
            VERSION, self.kind, self.seq & 0xFFFF, self.sender, round(self.t * 1000),
            round(self.x * 100), round(self.y * 100), min(round(self.speed / 0.02), 0xFFFF),
            round(math.degrees(self.heading) % 360 / 0.0125) % 28800, round(self.accel * 100),
            round(self.length * 100), round(self.width * 100), min(round(self.pos_std * 100), 0xFFFF),
            TURNS.index(self.turn), flags, 0)
        return body + struct.pack("<I", binascii.crc32(body))

    @classmethod
    def decode(cls, data: bytes) -> "Message | None":
        """None if the packet is malformed or corrupted."""
        if len(data) != _FMT.size + 4:
            return None
        body, (crc,) = data[:-4], struct.unpack("<I", data[-4:])
        if binascii.crc32(body) != crc:
            return None
        ver, kind, seq, sender, ms, x, y, v, h, a, ln, w, sd, turn, flags, _ = _FMT.unpack(body)
        if ver != VERSION or turn >= len(TURNS):
            return None
        rad = math.radians(h * 0.0125)
        return cls(kind, seq, sender, ms / 1000, x / 100, y / 100, v * 0.02,
                   rad if rad <= math.pi else rad - 2 * math.pi, a / 100, ln / 100, w / 100, sd / 100,
                   TURNS[turn], bool(flags & 1), bool(flags & 2))
