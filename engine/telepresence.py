"""Versioned motion packets and bounded communication state for the LAN prototype."""

import json
import socket
import struct
import threading

import numpy as np


VERSION = 2
MAGIC = b"GH02"
POSE = 1
NO_PERSON = 2
HEADER = struct.Struct("!4sBBHQIQI")
PROFILE = "lhmpp_multihmr_896_L_flame100_v2"
ASSET_FILES = ("smplx/SMPLX_NEUTRAL.npz", "flame/FLAME_NEUTRAL.pkl")
POSE_FIELDS = (
    ("root_pose", (3,)), ("body_pose", (21, 3)),
    ("lhand_pose", (15, 3)), ("rhand_pose", (15, 3)),
    ("jaw_pose", (3,)), ("leye_pose", (3,)), ("reye_pose", (3,)),
    ("trans", (3,)), ("expr", (100,)), ("focal", (2,)), ("princpt", (2,)),
)
FLOAT_COUNT = sum(int(np.prod(shape)) for _, shape in POSE_FIELDS) + 4
PACKET_SIZE = HEADER.size + FLOAT_COUNT * 4


def encode_motion(params, bbox, session_id, sequence, capture_us, frame_id):
    """Encode one complete pose or tracking-loss notification without tensor serialization."""
    kind = NO_PERSON if params is None else POSE
    header = HEADER.pack(MAGIC, VERSION, kind, 0, session_id, sequence, capture_us, frame_id)
    if params is None:
        return header
    values = [np.asarray(params[key], dtype="<f4").reshape(shape).ravel() for key, shape in POSE_FIELDS]
    values.append(np.asarray(bbox, dtype="<f4").reshape(4))
    return header + np.concatenate(values).astype("<f4", copy=False).tobytes()


def decode_motion(data, session):
    """Decode and validate the fixed wire layout before passing motion to the renderer."""
    if len(data) < HEADER.size:
        raise ValueError("Truncated motion header")
    magic, version, kind, flags, session_id, sequence, capture_us, frame_id = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION or flags != 0 or session_id != session["session_id"]:
        raise ValueError("Incompatible motion header or session")
    packet = {"sequence": sequence, "capture_us": capture_us, "frame_id": frame_id, "params": None}
    if kind == NO_PERSON and len(data) == HEADER.size:
        return packet
    if kind != POSE or len(data) != PACKET_SIZE:
        raise ValueError("Invalid motion type or payload length")
    values = np.frombuffer(data, dtype="<f4", offset=HEADER.size)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite motion values")
    params, offset = {}, 0
    for key, shape in POSE_FIELDS:
        size = int(np.prod(shape))
        params[key] = values[offset:offset + size].reshape(shape).copy()
        offset += size
    bbox = values[offset:].copy()
    if np.any(params["focal"] <= 0) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError("Invalid focal length or bounding box")
    params.update({
        "img_size_wh": session["padded_size_wh"], "pad_ratio": session["pad_ratio"],
    })
    packet.update(params=params, bbox=bbox)
    return packet


class ControlChannel:
    """Exchange length-prefixed JSON control messages and binary motion on one TCP connection."""

    def __init__(self, connection):
        """Keep the connection and serialize writes from different threads."""
        self.socket = connection
        self.lock = threading.Lock()

    def send(self, message):
        """Serialize control dictionaries or send binary motion without interleaving concurrent writes."""
        data = message if isinstance(message, bytes) else json.dumps(
            message, allow_nan=False, separators=(",", ":"),
        ).encode()
        with self.lock:
            self.socket.sendall(struct.pack("!I", len(data)) + data)

    def receive(self):
        """Read one JSON dictionary or binary motion packet across arbitrary TCP chunk boundaries."""
        parts = []
        size = 4
        for phase in range(2):
            data = bytearray()
            while len(data) < size:
                chunk = self.socket.recv(size - len(data))
                if not chunk:
                    raise ConnectionError("Control connection closed")
                data.extend(chunk)
            parts.append(bytes(data))
            if phase == 0:
                size, = struct.unpack("!I", data)
                if not 0 < size <= 262144:
                    raise ValueError("Invalid TCP message length")
        return parts[1] if parts[1].startswith(MAGIC) else json.loads(parts[1])

    def close(self):
        """Close the connection and interrupt a pending control read."""
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # The peer may already have closed during normal shutdown.
        self.socket.close()


class LatestValue:
    """Hold at most one pending value and propagate worker failures to its consumer."""

    def __init__(self):
        """Initialize the condition, pending value, and replacement counter."""
        self.condition = threading.Condition()
        self.value = None
        self.closed = False
        self.error = None
        self.replaced = 0

    def put(self, value):
        """Replace an unconsumed value instead of growing a queue."""
        with self.condition:
            if self.closed:
                return
            self.replaced += self.value is not None
            self.value = value
            self.condition.notify_all()

    def take(self, timeout=0.1):
        """Take the pending value, or return None when waiting times out or the stream ends."""
        with self.condition:
            self.condition.wait_for(lambda: self.value is not None or self.closed, timeout)
            if self.error is not None:
                raise RuntimeError("Streaming worker failed") from self.error
            value, self.value = self.value, None
            return value

    def close(self, error=None):
        """Wake the consumer while preserving a final pending value."""
        with self.condition:
            self.error = self.error or error
            self.closed = True
            self.condition.notify_all()
