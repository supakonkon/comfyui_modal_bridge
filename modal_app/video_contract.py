"""Version 2 generation request: common job fields plus one Adapter's own typed settings.

Image requests stay version 1 (generation_contract) with their exact wire form and digest.
Nothing here knows a model, a frame grid, a frame rate or whether a video has sound.
request_digest() is the common entry for both versions. It never consults the Registry, so a stored
job stays readable after its Adapter changed.
"""
from __future__ import annotations
import hashlib
import re
try:
    from . import generation_contract as image
    from .generation_contract import HEX, JOB, digest, fields, integer, require
except ImportError:
    import generation_contract as image
    from generation_contract import HEX, JOB, digest, fields, integer, require

VERSION = 2
TIERS = ("cheap", "primary", "top")
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
SOCKET = re.compile(r"[a-z][a-z0-9_]{0,63}")
CONTAINERS = ("mp4", "webm", "mkv", "mov")


class Refused(ValueError):
    """A definite refusal: no GPU was started for this request.

    code: request | runtime | unregistered | schema | settings | inputs | gpu | models"""
    def __init__(self, code, message):
        super().__init__(f"[{code}] {message}")
        self.code, self.message = code, message

    def wire(self):
        """integrated_control's answer. Exceptions lose their class on the way to the NAS."""
        return {"error": self.message, "refused": self.code}


def is_video(request):
    """Every request that is not an image v1 request must satisfy this contract."""
    return not (isinstance(request, dict) and type(request.get("version")) is int
                and request["version"] == image.VERSION)


def validate(request):
    """The common fields only; Registry.resolve checks the selection and the settings."""
    if not isinstance(request, dict) or type(request.get("version")) is not int:
        raise Refused("request", "Not a generation request")
    if request["version"] != VERSION:
        raise Refused("schema", f"Unsupported request version {request['version']}")
    try:
        fields(request, ("version", "job_id", "runtime_version", "gpu_tier", "task", "adapter",
                         "profile", "schema", "settings", "assets"))
        for key, pattern in (("job_id", JOB), ("runtime_version", HEX), ("task", NAME),
                             ("adapter", NAME), ("profile", NAME)):
            require(isinstance(request[key], str) and pattern.fullmatch(request[key]), key)
        require(request["gpu_tier"] in TIERS, "gpu_tier")
        integer(request["schema"], 1, 10**6, "schema")
        require(isinstance(request["settings"], dict)
                and all(isinstance(k, str) for k in request["settings"]), "settings")
        require(isinstance(request["assets"], dict), "assets")
        for socket, asset in request["assets"].items():
            require(isinstance(socket, str) and SOCKET.fullmatch(socket), "asset socket")
            fields(asset, ("id", "dtype", "shape", "layout"))
            require(isinstance(asset["id"], str) and HEX.fullmatch(asset["id"]), "asset id")
            require(asset["dtype"] in ("float32", "float16", "float64"), "asset dtype")
            shape = asset["shape"]
            require(isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape), "asset shape")
            require((asset["layout"] == "BHWC" and len(shape) == 4 and shape[-1] == 3)
                    or (asset["layout"] == "BHW" and len(shape) == 3), "asset layout")
    except ValueError as exc:
        raise Refused("request", str(exc)) from None
    return request


def request_digest(request):
    if not is_video(request):
        return image.request_digest(request)
    return digest(validate(request))


def is_video_manifest(manifest):
    return isinstance(manifest, dict) and manifest.get("kind") == "video"


def validate_manifest(manifest):
    """Describes the file itself, as measured by the worker: never what was asked for."""
    fields(manifest, ("kind", "container", "byte_length", "sha256", "width", "height", "fps",
                      "frame_count", "audio"))
    require(manifest["kind"] == "video" and manifest["container"] in CONTAINERS, "video container")
    integer(manifest["byte_length"], 1, 2**50, "video size")
    require(isinstance(manifest["sha256"], str) and HEX.fullmatch(manifest["sha256"]), "video checksum")
    for key in ("width", "height", "frame_count"):
        integer(manifest[key], 1, 2**31, "video " + key)
    fps = manifest["fps"]       # exact rational, e.g. [24000, 1001]
    require(isinstance(fps, list) and len(fps) == 2, "video fps")
    for part in fps:
        integer(part, 1, 2**31, "video fps")
    if manifest["audio"] is not None:
        fields(manifest["audio"], ("codec", "sample_rate", "channels"))
        require(isinstance(manifest["audio"]["codec"], str), "audio codec")
        integer(manifest["audio"]["sample_rate"], 1, 2**31, "audio sample rate")
        integer(manifest["audio"]["channels"], 1, 1024, "audio channels")
    return manifest


def file_sha256(path):
    checksum = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()
