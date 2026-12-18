"""Canonical tensor IDs independent of lossless storage/transport codec."""
from __future__ import annotations
import hashlib
import math
import zlib
import numpy as np
try:
    from .generation_contract import canonical, require
except ImportError:
    from generation_contract import canonical, require

DTYPES = {"float16": "<f2", "float32": "<f4", "float64": "<f8"}


def logical_id(meta, raw):
    h = hashlib.sha256(canonical(meta) + b"\0")
    h.update(raw)
    return h.hexdigest()


def identify(array, layout):
    """Canonical content identity before choosing any compression codec."""
    a = np.asarray(array)
    require(a.dtype.name in DTYPES, "tensor dtype")
    require((layout == "BHWC" and a.ndim == 4 and a.shape[-1] == 3)
            or (layout == "BHW" and a.ndim == 3), "tensor layout")
    require(all(a.shape) and np.isfinite(a).all(), "tensor values")
    a = np.ascontiguousarray(a.astype(DTYPES[a.dtype.name], copy=False))
    raw = a.tobytes()
    meta = dict(version=1, dtype=a.dtype.name, shape=list(a.shape),
                layout=layout, byte_order="little", byte_length=len(raw))
    asset = dict(id=logical_id(meta, raw), dtype=meta["dtype"], shape=meta["shape"], layout=layout)
    return asset, raw


def encode(array, layout, codec="auto"):
    asset, raw = identify(array, layout)
    return encode_raw(asset, raw, codec)


def encode_raw(asset, raw, codec="auto"):
    """Pack bytes already canonicalized by identify()."""
    require(codec in ("auto", "raw", "deflate", "zstd", "lz4"), "codec")
    if codec == "auto":
        try:
            import zstandard
            codec = "zstd"
        except ImportError:
            codec = "deflate"
    if codec == "zstd":
        import zstandard
        blob = zstandard.ZstdCompressor(level=3).compress(raw)
    elif codec == "lz4":
        import lz4.frame
        blob = lz4.frame.compress(raw)
    elif codec == "deflate":
        blob = zlib.compress(raw, 3)
    else:
        blob = raw
    if len(blob) >= len(raw):
        blob, codec = raw, "raw"
    manifest = dict(asset=asset, codec=codec, byte_length=len(blob),
                    sha256=hashlib.sha256(blob).hexdigest())
    return manifest, blob


def decode(manifest, blob, *, max_bytes=512*1024*1024):
    require(len(blob) == manifest["byte_length"] and
            hashlib.sha256(blob).hexdigest() == manifest["sha256"], "encoded integrity")
    asset = manifest["asset"]
    shape, layout = asset["shape"], asset["layout"]
    require(isinstance(shape, list) and all(type(x) is int and x > 0 for x in shape), "shape")
    require((layout == "BHWC" and len(shape) == 4 and shape[-1] == 3)
            or (layout == "BHW" and len(shape) == 3), "layout")
    require(asset["dtype"] in DTYPES, "dtype")
    dtype = np.dtype(DTYPES[asset["dtype"]])
    n = math.prod(shape) * dtype.itemsize
    require(0 < n <= max_bytes, "decoded size")
    codec = manifest["codec"]
    if codec == "raw":
        raw = blob
    elif codec == "deflate":
        d = zlib.decompressobj()
        raw = d.decompress(blob, n + 1)
        require(d.eof and not d.unused_data and not d.unconsumed_tail, "compressed stream")
    elif codec == "zstd":
        import zstandard
        require(zstandard.frame_content_size(blob) == n, "zstd frame size")
        raw = zstandard.ZstdDecompressor().decompress(blob, max_output_size=n, allow_extra_data=False)
    elif codec == "lz4":
        import lz4.frame
        d = lz4.frame.LZ4FrameDecompressor()
        raw = d.decompress(blob, max_length=n + 1)
        require(d.eof and not d.unused_data, "lz4 stream")
    else:
        raise ValueError("Unknown tensor codec")
    require(len(raw) == n, "decoded size")
    meta = dict(version=1, dtype=asset["dtype"], shape=shape, layout=layout,
                byte_order="little", byte_length=n)
    require(logical_id(meta, raw) == asset["id"], "logical tensor integrity")
    array = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    require(np.isfinite(array).all(), "tensor values")
    return array
