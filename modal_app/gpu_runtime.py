"""Pure GPU runtime extracted from the successful headless probe.
The caller owns reservation, asset staging, result persistence and cancellation.
No server, workflow executor, or automatic custom-node discovery.
"""
from __future__ import annotations
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
try:
    from .generation_contract import validate, required_models, SOCKETS
    from .tensor_codec import decode, encode
except ImportError:
    from generation_contract import validate, required_models, SOCKETS
    from tensor_codec import decode, encode


def bootstrap(disable_dynamic_vram, model_root=Path("/comfy-volume/models")):
    root = Path("/comfyui")
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv = ["gpu_runtime.py"]
    if disable_dynamic_vram:
        sys.argv.append("--disable-dynamic-vram")
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy.cli_args import args, enables_dynamic_vram
    import cuda_malloc  # noqa: F401 — allocator configuration before importing torch
    import comfy_aimdo.control as aimdo
    if enables_dynamic_vram():
        aimdo.init(simple_vram_headroom=None if args.reserve_vram is None else
                   int(args.reserve_vram * 1024**3),
                   nvml_pressure=not args.disable_nvml_pressure)
    import torch
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.memory_management as mem
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    from triton.runtime import driver
    driver.active.get_current_device()
    print("PREFLIGHT Triton NVIDIA driver: OK", flush=True)
    if enables_dynamic_vram() and mm.is_nvidia() and mm.torch_version_numeric >= (2, 8):
        try:
            ok = aimdo.init_devices((d.index, int(args.vram_headroom * 1024**3))
                                    for d in mm.get_all_torch_devices())
        except TypeError:
            ok = aimdo.init_devices(d.index for d in mm.get_all_torch_devices())
        if ok:
            aimdo.set_log_info()
            mp.CoreModelPatcher = mp.ModelPatcherDynamic
            mem.aimdo_enabled = True
    import folder_paths
    for kind in ("diffusion_models", "text_encoders", "vae", "loras", "embeddings"):
        folder_paths.add_model_folder_path(kind, str(model_root / kind),
                                           is_default=True)
    import nodes
    return nodes


def load_snapref(path, hashes):
    path = Path(path)
    expected = {"__init__.py", "adapter_info.py", "mix.py", "mix_attention.py", "mix_rules.py", "simple.py"}
    if set(hashes) != expected:
        raise ValueError("Incomplete SnapRef fingerprint")
    for name, sha in hashes.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != sha:
            raise RuntimeError("SnapRef source mismatch")
    name = "_integrated_snapref_" + hashlib.sha256(repr(sorted(hashes.items())).encode()).hexdigest()
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path / "__init__.py",
                                                      submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].NODE_CLASS_MAPPINGS["SnapRefMixSockets"]


class ProgressPublisher:
    """Coalesce telemetry off the GPU execution path; never wait for network I/O."""
    def __init__(self, write):
        self._write = write
        self._condition = threading.Condition()
        self._pending = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def publish(self, update):
        with self._condition:
            if not self._closed:
                self._pending = dict(update)
                self._condition.notify()

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._closed)
                if self._closed:
                    return
                update, self._pending = self._pending, None
            try:
                self._write(update)
            except Exception:
                # Best-effort only; the durable job/result state is authoritative.
                pass


def sample_with_progress(sample, report):
    """Use ComfyUI's real KSampler callback, without changing sampling or previews."""
    if report is None:
        return sample()
    import comfy.utils
    previous = comfy.utils.PROGRESS_BAR_HOOK

    def hook(value, total, preview, **kwargs):
        if previous is not None:
            previous(value, total, preview, **kwargs)
        try:
            report(value, total)
        except Exception:
            pass

    comfy.utils.set_progress_bar_global_hook(hook)
    try:
        return sample()
    finally:
        comfy.utils.set_progress_bar_global_hook(previous)


def generate(nodes, request, read_asset, snapref_class=None, progress=None,
             sampling_progress=None):
    """read_asset(asset_id) returns (manifest, binary); return IMAGE manifest/binary."""
    validate(request)
    import torch
    import comfy.model_management as mm
    import folder_paths
    import comfy.samplers
    import comfy.sd
    for kind, name in required_models(request):
        folder_paths.get_full_path_or_raise(kind, name)
    m, s, r = request["models"], request["sampling"], request["snapref"]
    if s["sampler"] not in comfy.samplers.KSampler.SAMPLERS or s["scheduler"] not in comfy.samplers.KSampler.SCHEDULERS:
        raise ValueError("Unsupported sampler or scheduler")
    if not hasattr(comfy.sd.CLIPType, m["clip_type"].upper()):
        raise ValueError("Unsupported CLIP type")
    timings = {}
    def stage(name, fn):
        mm.throw_exception_if_processing_interrupted()
        if progress:
            progress(name)
        start = time.monotonic()
        value = fn()
        torch.cuda.synchronize()
        timings[name] = time.monotonic() - start
        return value
    def tensor(socket):
        asset = request["assets"].get(socket)
        if asset is None:
            return None
        manifest, blob = read_asset(asset["id"])
        if manifest["asset"] != asset:
            raise ValueError("Asset descriptor mismatch")
        return torch.from_numpy(decode(manifest, blob))
    with torch.inference_mode():
        model = stage("unet", lambda: nodes.UNETLoader().load_unet(m["unet"], m["weight_dtype"])[0])
        clip = stage("clip", lambda: nodes.CLIPLoader().load_clip(m["clip"], m["clip_type"], m["clip_device"])[0])
        vae = stage("vae", lambda: nodes.VAELoader().load_vae(m["vae"])[0])
        loader = nodes.LoraLoader()
        for i, lora in enumerate(request["loras"]):
            model, clip = stage("lora_"+str(i), lambda: loader.load_lora(
                model, clip, lora["name"], lora["strength_model"], lora["strength_clip"]))
        if r["enabled"] and any(k in request["assets"] for k in SOCKETS[:4]):
            if snapref_class is None:
                raise RuntimeError("SnapRef runtime unavailable")
            model = stage("snapref", lambda: snapref_class().apply(
                model, clip, vae, r["adapter"], r["character_mode"], r["character_strength"],
                r["style_strength"], r["fidelity"], two_characters=r["two_characters"],
                **{k: tensor(k) for k in SOCKETS[:4]})[0])
        enc = nodes.CLIPTextEncode()
        pos, neg = stage("conditioning", lambda: (
            enc.encode(clip, request["positive"])[0], enc.encode(clip, request["negative"])[0]))
        if request["init"]["enabled"]:
            latent = stage("init_encode", lambda: nodes.VAEEncode().encode(vae, tensor("init_image"))[0])
            latent = nodes.RepeatLatentBatch().repeat(latent, request["init"].get("repeat", s["batch_size"]))[0]
            mask = tensor("init_mask")
            if mask is not None:
                latent = nodes.SetLatentNoiseMask().set_mask(latent, mask)[0]
        else:
            latent = nodes.EmptyLatentImage().generate(s["width"], s["height"], s["batch_size"])[0]
        latent = stage("sampling", lambda: sample_with_progress(
            lambda: nodes.KSampler().sample(
                model, s["seed"], s["steps"], s["cfg"], s["sampler"], s["scheduler"],
                pos, neg, latent, s["denoise"])[0], sampling_progress))
        image = stage("decode", lambda: nodes.VAEDecode().decode(vae, latent)[0].detach().cpu().contiguous())
        manifest, blob = stage("result_encode", lambda: encode(image.numpy(), "BHWC"))
    return manifest, blob, timings
