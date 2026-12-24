"""Local IPC frames: 4-byte header length, JSON header, then raw binary parts (no Base64)."""
import json
import struct

_LEN = struct.Struct(">I")
_MAX_HEADER = 256 << 20


def write(stream, header: dict, blobs=()) -> None:
    views = [memoryview(b).cast("B") for b in blobs]
    raw = json.dumps({**header, "blobs": [len(v) for v in views]}, separators=(",", ":")).encode()
    stream.write(_LEN.pack(len(raw)) + raw)
    for view in views:
        stream.write(view)
    stream.flush()


def _exact(stream, size: int) -> bytes:
    data = stream.read(size) if size else b""
    if len(data) != size:
        raise EOFError("communication process pipe closed")
    return data


def read(stream):
    """Return (header, blobs). EOFError when the peer is gone."""
    size = _LEN.unpack(_exact(stream, _LEN.size))[0]
    if size > _MAX_HEADER:
        raise EOFError("invalid communication frame")
    header = json.loads(_exact(stream, size))
    return header, [_exact(stream, n) for n in header.pop("blobs")]
