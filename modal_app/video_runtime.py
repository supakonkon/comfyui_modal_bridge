"""Worker side of a video job: what an Adapter's generate() gets, and the finished file."""
from __future__ import annotations
from pathlib import Path
import time
try:
    from .tensor_codec import decode
    from .video_contract import CONTAINERS, file_sha256, validate_manifest
except ImportError:
    from tensor_codec import decode
    from video_contract import CONTAINERS, file_sha256, validate_manifest


class Context:
    """nodes: ComfyUI's nodes module. workdir: a directory that is deleted after the job."""
    def __init__(self, job, nodes, workdir, read_asset, publish=None):
        self.nodes, self.workdir = nodes, Path(workdir)
        self.timings = {}
        self.steps = {"callbacks": 0, "last_sample": {}}
        self.sampling_started = None        # time.monotonic()
        self._assets, self._read_asset, self._publish = job.assets, read_asset, publish
        self._first = self._reported = None

    def picture(self, socket):
        """The input picture as a BHWC tensor, None if an optional one is not connected."""
        import torch
        asset = self._assets.get(socket)
        if asset is None:
            return None
        manifest, blob = self._read_asset(asset["id"])
        if manifest["asset"] != asset:
            raise ValueError("Asset descriptor mismatch")
        return torch.from_numpy(decode(manifest, blob))

    def stage(self, name, fn):
        """Run fn and record its duration."""
        import torch
        start = time.monotonic()
        value = fn()
        torch.cuda.synchronize()
        self.timings[name] = time.monotonic() - start
        return value

    def progress(self, step, total):
        """A finished sampling step. With several sampling passes, count over all of them."""
        now = time.monotonic()
        if self._first is None:
            self._first, self.sampling_started = (step, now), now
        sample = {"step": step, "total": total}
        if step > self._first[0]:
            per_step = (now - self._first[1]) / (step - self._first[0])
            sample.update(seconds_per_step=per_step, eta_s=per_step * (total - step))
        self.steps = {"callbacks": self.steps["callbacks"] + 1, "last_sample": sample}
        if self._publish and (self._reported is None or step >= total or now - self._reported >= 2.0):
            self._publish(dict(sample, stage="sampling"))
            self._reported = now


def describe(path):
    """Manifest of a finished file. Everything is read back from the file, without decoding frames."""
    import av
    path = Path(path)
    container = path.suffix[1:].lower()
    if container not in CONTAINERS:
        raise ValueError("Unsupported video container")
    with av.open(str(path)) as source:
        if not source.streams.video:
            raise ValueError("The Adapter's file has no video stream")
        video = source.streams.video[0]
        fps = video.average_rate            # Fraction, or PyAV's own rational type in newer versions
        if not fps:
            raise ValueError("The video has no frame rate")
        width, height = video.width, video.height
        audio = None
        if source.streams.audio:
            sound = source.streams.audio[0].codec_context
            audio = {"codec": sound.name, "sample_rate": sound.sample_rate,
                     "channels": sound.layout.nb_channels}
        frames = sum(1 for packet in source.demux(video) if packet.size)
    return validate_manifest({
        "kind": "video", "container": container, "byte_length": path.stat().st_size,
        "sha256": file_sha256(path), "width": width, "height": height,
        "fps": [int(fps.numerator), int(fps.denominator)], "frame_count": frames, "audio": audio})
