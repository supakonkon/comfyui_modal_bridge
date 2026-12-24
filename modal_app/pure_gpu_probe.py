"""Issue #3: isolated, one-call headless ComfyUI/SnapRef smoke test.

Not a production endpoint. No workflow execution, server, deployment, model
upload, or user assets. Run explicitly on the existing NAS ComfyUI container.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import uuid
import zipfile


def run_probe(spec, claim):
    import importlib.util
    import subprocess
    import numpy as np

    # Modal may reschedule a lost input even with retries=0. Never sample twice.
    if not claim.put(spec["job_id"], "started", skip_if_exists=True):
        raise RuntimeError("Probe already started; refusing duplicate GPU work")
    started = time.monotonic()
    timings = {}
    root = Path("/comfyui")
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv = ["pure_gpu_probe.py"]
    if spec["disable_dynamic_vram"]:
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
        folder_paths.add_model_folder_path(kind, "/comfy-volume/models/" + kind,
                                           is_default=True)
    import nodes
    from comfy.ldm.anima.model import Anima
    snap_path = Path("/opt/probe_snapref/__init__.py")
    for name, digest in spec["snapref_hashes"].items():
        if hashlib.sha256((snap_path.parent / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("SnapRef source mismatch")
    module_spec = importlib.util.spec_from_file_location(
        "_probe_snapref", snap_path, submodule_search_locations=[str(snap_path.parent)])
    snap = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = snap
    module_spec.loader.exec_module(snap)
    snap_class = snap.NODE_CLASS_MAPPINGS["SnapRefMixSockets"]
    if getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None):
        raise RuntimeError("Unexpected ComfyUI server instance")
    for kind, name, size in spec["models"]:
        p = Path("/comfy-volume/models") / kind / name
        if not p.is_file() or p.stat().st_size != size:
            raise RuntimeError("Model missing or size changed before execution")

    def mark(name, begin):
        torch.cuda.synchronize()
        timings[name] = round(time.monotonic() - begin, 3)
        print("TRACE", name, timings[name], flush=True)

    def generate(model, label, positive, negative):
        begin = time.monotonic()
        latent = nodes.EmptyLatentImage().generate(512, 512, 1)[0]
        sampled = nodes.KSampler().sample(
            model, 42, 8, 4.0, "euler", "simple", positive, negative, latent, 1.0)[0]
        mark(label + "_sample", begin)
        begin = time.monotonic()
        image = nodes.VAEDecode().decode(vae, sampled)[0].detach().cpu().contiguous()
        mark(label + "_decode", begin)
        if tuple(image.shape) != (1, 512, 512, 3) or not torch.isfinite(image).all():
            raise RuntimeError("Invalid IMAGE output")
        return image

    mark("bootstrap", started)
    with torch.inference_mode():
        begin = time.monotonic()
        model = nodes.UNETLoader().load_unet(spec["unet"], "default")[0]
        if not isinstance(model.get_model_object("diffusion_model"), Anima):
            raise RuntimeError("Selected diffusion model is not Anima")
        clip = nodes.CLIPLoader().load_clip(spec["clip"], "stable_diffusion", "default")[0]
        vae = nodes.VAELoader().load_vae(spec["vae"])[0]
        mark("load", begin)
        begin = time.monotonic()
        encoder = nodes.CLIPTextEncode()
        positive = encoder.encode(clip, "a red apple on a white table, illustration")[0]
        negative = encoder.encode(clip, "")[0]
        mark("conditioning", begin)
        plain = generate(model, "plain", positive, negative)
        begin = time.monotonic()
        patched = snap_class().apply(
            model, clip, vae, spec["adapter"], "Character", 1.0, 1.0, 1.0,
            character=plain, style=plain.flip([2]), two_characters=False)[0]
        if patched is model:
            raise RuntimeError("SnapRef did not patch the model")
        import comfy.patcher_extension as pe
        for kind in (pe.WrappersMP.DIFFUSION_MODEL, pe.WrappersMP.OUTER_SAMPLE):
            if snap.WRAPPER_KEY not in patched.wrappers.get(kind, {}):
                raise RuntimeError("SnapRef wrapper missing")
        mark("snapref_patch", begin)
        ref = generate(patched, "snapref", positive, negative)

    result = {}
    for name, tensor in (("plain", plain), ("snapref", ref)):
        buf = io.BytesIO()
        np.save(buf, tensor.numpy(), allow_pickle=False)
        result[name] = buf.getvalue()
    metrics = {
        "job_id": spec["job_id"], "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "dynamic_vram": bool(mem.aimdo_enabled),
        "comfy_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "timings_s": timings, "worker_s": round(time.monotonic() - started, 3),
        "mean_abs_delta": float((plain - ref).abs().mean()),
    }
    return metrics, result


def main():
    import modal
    import numpy as np
    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("--unet", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--vae", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("/opt/ComfyUI/user/default/modal_bridge/config.json"))
    p.add_argument("--snapref", type=Path, default=Path("/opt/ComfyUI/custom_nodes/snapref"))
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    for key, env in (("modal_token_id", "MODAL_TOKEN_ID"), ("modal_token_secret", "MODAL_TOKEN_SECRET")):
        if cfg.get(key):
            os.environ[env] = cfg[key]
    tier = cfg.get("gpu_tier")
    gpu = cfg.get({"cheap": "cheap_gpu", "primary": "default_gpu", "top": "top_gpu"}.get(tier, ""))
    if not gpu or not isinstance(gpu, str):
        raise RuntimeError("Explicit current GPU tier required for smoke test")
    if a.output.exists() or not a.output.parent.is_dir():
        raise RuntimeError("Output must be a new file in an existing directory")
    files = ("__init__.py", "adapter_info.py", "mix.py", "mix_attention.py", "mix_rules.py", "simple.py")
    hashes = {n: hashlib.sha256((a.snapref / n).read_bytes()).hexdigest() for n in files}
    vol = modal.Volume.from_name(cfg["modal_volume_name"], create_if_missing=False)
    inventory = {e.path.lstrip("/"): e.size for e in vol.listdir("models", recursive=True)
                 if getattr(e.type, "name", "") == "FILE"}
    models = []
    for kind, name in (("diffusion_models", a.unet), ("text_encoders", a.clip),
                       ("vae", a.vae), ("loras", a.adapter)):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Smoke test expects a model basename")
        size = inventory.get("models/" + kind + "/" + name)
        if not size:
            raise RuntimeError("Required model not present; no upload attempted")
        models.append((kind, name, size))
    if not hasattr(vol, "with_mount_options"):
        raise RuntimeError("SDK lacks read-only mount support; refusing writable model mount")
    spec = dict(job_id=str(uuid.uuid4()), unet=a.unet, clip=a.clip, vae=a.vae,
                adapter=a.adapter, models=models, snapref_hashes=hashes,
                disable_dynamic_vram=bool(cfg.get("disable_dynamic_vram", False)))
    image = (modal.Image.from_registry("nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04", add_python="3.12")
             .apt_install("git", "libgl1", "libglib2.0-0")
             .run_commands("git clone --depth=1 --branch v0.48.2 https://github.com/Comfy-Org/ComfyUI /comfyui",
                           "test $(git -C /comfyui rev-parse HEAD) = d17e3b67206f516a278a7b4b22bd312cdb0ec2ca")
             .pip_install("torch==2.13.*", "torchvision", "torchaudio",
                          extra_index_url="https://download.pytorch.org/whl/cu130")
             .run_commands("python -m pip install -r /comfyui/requirements.txt")
             .apt_install("build-essential")
             .run_commands(
                 "gcc --version",
                 "python -c 'import subprocess, sysconfig, tempfile; "
                 "from pathlib import Path; "
                 "d=tempfile.TemporaryDirectory(); "
                 "subprocess.run([\"gcc\", \"-shared\", \"-fPIC\", \"-x\", \"c\", "
                 "\"-I\"+sysconfig.get_path(\"include\"), \"-\", \"-o\", "
                 "str(Path(d.name)/\"probe.so\")], "
                 "input=b\"#include <Python.h>\\nint probe(void){return 0;}\\n\", "
                 "check=True); d.cleanup()'"))
    for name in files:
        image = image.add_local_file(str(a.snapref / name), "/opt/probe_snapref/" + name)
    app = modal.App("comfyui-pure-gpu-probe")
    worker = app.function(image=image, gpu=gpu, timeout=300, retries=0,
                          min_containers=0, max_containers=1,
                          scaledown_window=int(cfg.get("scaledown_window", 12)),
                          volumes={"/comfy-volume": vol.with_mount_options(read_only=True)},
                          serialized=True)(run_probe)
    pending = a.output.with_suffix(a.output.suffix + ".pending")
    with pending.open("x") as f:
        f.write(spec["job_id"] + "\n")
    print("PROBE", spec["job_id"], "GPU", gpu, flush=True)
    with modal.enable_output(), modal.Dict.ephemeral() as claim, app.run(detach=False):
        call = worker.spawn(spec, claim)
        with pending.open("a") as f:
            f.write(call.object_id + "\n")
        print("CALL", call.object_id, flush=True)
        try:
            metrics, results = call.get()
        except BaseException:
            try:
                call.cancel()
            except Exception:
                print("Cancel unconfirmed; inspect CALL ID above", flush=True)
            raise
        with zipfile.ZipFile(a.output, "x", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("metrics.json", json.dumps(metrics, indent=2))
            for name, raw in results.items():
                array = np.load(io.BytesIO(raw), allow_pickle=False)
                if array.shape != (1, 512, 512, 3) or not np.isfinite(array).all():
                    raise RuntimeError("Invalid received tensor")
                z.writestr(name + ".npy", raw)
                png = io.BytesIO()
                Image.fromarray((array[0].clip(0, 1) * 255).astype("uint8")).save(png, format="PNG")
                z.writestr(name + ".png", png.getvalue())
    pending.unlink()
    print(json.dumps(metrics, indent=2), flush=True)
    print("RESULT", a.output, flush=True)


def _through_communication_process():
    """This tool runs on the NAS, so it uses the selected VPN profile like every other Modal call."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import modal_comm
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config", type=Path, default=Path("/opt/ComfyUI/user/default/modal_bridge/config.json"))
    cfg = json.loads(p.parse_known_args()[0].config.read_text())
    return modal_comm.run_cli(cfg, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                              on_line=lambda line: print(line, end="", flush=True))


if __name__ == "__main__":
    if getattr(sys.modules.get("guard"), "installed", False):
        main()
    else:
        sys.exit(_through_communication_process())
