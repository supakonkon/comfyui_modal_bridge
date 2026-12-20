"""Pure GPU runtime extracted from the successful headless probe.
The caller owns reservation, asset staging, result persistence and cancellation.
No server, workflow executor, or automatic custom-node discovery.
"""
from __future__ import annotations
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import asyncio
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
    """Publish from the worker's execution context with a bounded RPC wait.

    The pure worker is synchronous. Avoid a detached thread using Modal SDK
    during container bootstrap; keep the sampled computation independent of
    a failed telemetry service with a deadline and a short retry backoff.
    """
    def __init__(self, write, timeout=0.75):
        self._write = write
        self._timeout = timeout
        self._retry_after = 0.0
        self.ok = self.failed = self.skipped = 0
        self.write_s = 0.0

    async def _write_once(self, update):
        await asyncio.wait_for(self._write(update), timeout=self._timeout)

    def publish(self, update):
        if time.monotonic() < self._retry_after:
            self.skipped += 1
            return
        start = time.monotonic()
        try:
            asyncio.run(self._write_once(dict(update)))
            self.ok += 1
        except Exception as exc:
            self.failed += 1
            self._retry_after = time.monotonic() + 10.0
            if self.failed == 1:
                print("[modal_bridge] progress publish failed:", type(exc).__name__, flush=True)
        finally:
            self.write_s += time.monotonic() - start

    def stats(self):
        return dict(writes_ok=self.ok, writes_failed=self.failed, writes_skipped=self.skipped,
                    write_s=self.write_s)


class StyleBatchRules:
    """A private, job-local rule provider for SnapRef's existing make_engine."""
    def __init__(self, upstream, shared, groups, batch_size):
        self.upstream = upstream
        self.shared = tuple(shared)
        self.groups = tuple(tuple(group) for group in groups)
        self.batch_size = batch_size
        self.picture_count = len(self.shared) + sum(len(group) for group in self.groups)
        if not self.groups or any(not group for group in self.groups):
            raise ValueError("Empty Style group")

    def __getattr__(self, name):
        return getattr(self.upstream, name)

    def row_classes(self, weights, flags, rows_per_flag, negative=0.0, off=False):
        # The standard Comfy sampler can separate CFG chunks, but each chunk
        # must still contain the complete image batch in its original order.
        if rows_per_flag != self.batch_size or len(weights) != self.picture_count:
            raise RuntimeError("SnapRef Style batch layout changed; refusing ambiguous references")
        if not flags or any(flag not in (0, 1) for flag in flags):
            raise RuntimeError("Unsupported SnapRef CFG flags for Style batch")
        classes = {}
        for chunk, flag in enumerate(flags):
            for row in range(rows_per_flag):
                indices = self.shared + self.groups[row % len(self.groups)]
                strength = 1.0 if flag == 0 else negative
                groups = () if off or strength <= 0 else tuple(
                    (i, math.log(weights[i]) + math.log(strength)) for i in indices)
                classes.setdefault(groups, []).append(chunk * rows_per_flag + row)
        return [(rows, list(groups)) for groups, rows in classes.items()]


def apply_style_batch(model, clip, vae, snapref_class, r, s, style_batch, tensor):
    # The class came from the fingerprint-verified isolated package. Use
    # the upstream factory and its injected rules argument, not a monkey patch.
    owner = snapref_class.__module__
    core = sys.modules.get(owner)
    if not hasattr(core, "_mix"):
        core = sys.modules.get(owner.rpartition(".")[0])
    mix = getattr(core, "_mix", None)
    upstream = getattr(core, "_mix_rules", None)
    attention = getattr(core, "_mix_attention", None)
    factory = getattr(mix, "make_engine", None)
    if not callable(factory) or not callable(getattr(upstream, "row_classes", None)) or attention is None:
        raise RuntimeError("Installed SnapRef does not expose the compatible Mix engine factory; "
                           "Style batch cannot run without an upstream source change")
    pictures, shared, groups = [], [], []
    mode = mix.CHARACTER_MODES[r["character_mode"]]
    for key in SOCKETS[:2]:
        image = tensor(key)
        if image is not None and r["character_strength"] > 0:
            for i in range(image.shape[0]):
                shared.append(len(pictures))
                pictures.append((image[i:i+1], mode, r["character_strength"]))
    for style in style_batch["styles"]:
        group = []
        for key in style["refs"]:
            image = tensor(key)
            if image is None or image.shape[0] != 1:
                raise RuntimeError("Missing or invalid Style batch image")
            group.append(len(pictures))
            pictures.append((image, "style", r["style_strength"]))
        groups.append(group)
    rules = StyleBatchRules(upstream, shared, groups, s["batch_size"])
    engine = factory(core, rules, attention)
    return engine(model, clip, vae, r["adapter"], pictures, r["fidelity"],
                  two_characters=r["two_characters"])


def style_cycle_noise(image, style_batch, prepare_noise):
    """Each cycle shares initial noise; later cycles have independent seeds."""
    import torch
    count = len(style_batch["styles"])
    size = int(image.shape[0])
    blocks = []
    for cycle, seed in enumerate(style_batch["cycle_seeds"]):
        n = min(count, size - cycle * count)
        if n <= 0:
            raise RuntimeError("Unexpected Style cycle seed count")
        first = prepare_noise(image[:1], seed, None)
        blocks.append(first.repeat((n,) + (1,) * (first.ndim - 1)))
    if sum(int(block.shape[0]) for block in blocks) != size:
        raise RuntimeError("Style cycle does not cover the actual latent batch")
    return torch.cat(blocks, dim=0)


def sample_latent(model, sampling, positive, negative, latent, report=None, style_batch=None):
    """Match the native KSampler path with an explicit actual-step callback.

    Pure runtime has no preview/server requirement. Avoid observing a global
    ProgressBar hook (which is an indirect, throttled presentation signal).
    """
    import comfy.sample
    import comfy.utils
    s = sampling
    image = comfy.sample.fix_empty_latent_channels(
        model, latent["samples"], latent.get("downscale_ratio_spacial", None),
        latent.get("downscale_ratio_temporal", None))
    if style_batch is not None:
        if image.shape[0] != s["batch_size"]:
            raise RuntimeError("Style rotation requires actual latent batch == Batch Size")
        noise = style_cycle_noise(image, style_batch, comfy.sample.prepare_noise)
    else:
        noise = comfy.sample.prepare_noise(image, s["seed"], latent.get("batch_index"))
    def callback(step, x0, x, total_steps):
        if report is not None:
            report(step + 1, total_steps)
    samples = comfy.sample.sample(
        model, noise, s["steps"], s["cfg"], s["sampler"], s["scheduler"],
        positive, negative, image, denoise=s["denoise"], disable_noise=False,
        start_step=None, last_step=None, force_full_denoise=False,
        noise_mask=latent.get("noise_mask"), callback=callback,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=s["seed"])
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out["samples"] = samples
    return out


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
    style_batch = request.get("style_batch")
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
        if style_batch is not None:
            if snapref_class is None:
                raise RuntimeError("SnapRef runtime unavailable")
            model = stage("snapref", lambda: apply_style_batch(
                model, clip, vae, snapref_class, r, s, style_batch, tensor))
        elif r["enabled"] and any(k in request["assets"] for k in SOCKETS[:4]):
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
        latent = stage("sampling", lambda: sample_latent(
            model, s, pos, neg, latent, sampling_progress, style_batch))
        image = stage("decode", lambda: nodes.VAEDecode().decode(vae, latent)[0].detach().cpu().contiguous())
        manifest, blob = stage("result_encode", lambda: encode(image.numpy(), "BHWC"))
    return manifest, blob, timings

