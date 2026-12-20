"""Versioned, fixed generation request. No graph execution or Python objects."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import PurePosixPath

VERSION = 1
SOCKETS = ("character", "character_2", "style", "style_2", "init_image", "init_mask")
STYLE_LIMIT = 8
STYLE_SLOT = re.compile(r"style_preset_[1-9][0-9]{0,3}")
STYLE_ASSET = re.compile(r"style_batch_[1-8]")
SNAPREF_FILES = ("__init__.py", "adapter_info.py", "mix.py", "mix_attention.py", "mix_rules.py", "simple.py")
HEX = re.compile(r"[0-9a-f]{64}")
JOB = re.compile(r"[0-9a-f]{64}")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def runtime_identity(metadata):
    """Same deployment identity on NAS and Modal; tier choice is per request."""
    return digest({k: metadata[k] for k in (
        "app_name", "code_id", "tag", "tiers", "model_volume", "transfer_volume",
        "disable_dynamic_vram", "scaledown_window", "worker_timeout_sec")})


def require(condition, name):
    if not condition:
        raise ValueError("Invalid generation field: " + name)


def fields(obj, names):
    require(isinstance(obj, dict) and set(obj) == set(names), str(names))


def integer(value, lo, hi, name):
    require(type(value) is int and lo <= value <= hi, name)


def number(value, lo, hi, name):
    require(type(value) in (int, float) and math.isfinite(value) and lo <= value <= hi, name)


def model_name(name):
    require(isinstance(name, str) and bool(name) and "\\" not in name
            and "\0" not in name and ":" not in name, "model path")
    p = PurePosixPath(name)
    require(not p.is_absolute() and str(p) == name and ".." not in p.parts
            and name != ".", "model path")
    return name


def parse_style_selection(raw):
    if raw in (None, ""):
        return []
    require(isinstance(raw, str) and len(raw) <= 10000, "style selection")
    values = json.loads(raw)
    require(isinstance(values, list) and len(values) <= 256, "style selection")
    require(all(isinstance(v, str) and STYLE_SLOT.fullmatch(v) for v in values),
            "style preset slot")
    require(len(set(values)) == len(values), "duplicate selected style")
    return values


def cycle_seeds(seed, batch_size, style_count):
    """Repeat the same initial seed within each cycle; derive new ones reproducibly."""
    count = (batch_size + style_count - 1) // style_count
    values = [seed]
    used = {seed}
    for cycle in range(1, count):
        counter = 0
        while True:
            raw = hashlib.sha256(f"modal-style-cycle-v1:{seed}:{cycle}:{counter}".encode()).digest()
            candidate = int.from_bytes(raw[:8], "big")
            if candidate not in used:
                used.add(candidate)
                values.append(candidate)
                break
            counter += 1
    return values


def style_rows(style_batch, batch_size):
    styles = style_batch["styles"]
    return [styles[i % len(styles)]["slot"] for i in range(batch_size)]


def is_reference_socket(socket):
    return socket in SOCKETS[:4] or bool(STYLE_ASSET.fullmatch(socket))


def validate(request):
    keys = ("version", "job_id", "runtime_version", "gpu_tier", "models",
            "loras", "positive", "negative", "snapref", "init", "sampling", "assets")
    fields(request, keys + (("style_batch",) if isinstance(request, dict) and "style_batch" in request else ()))
    require(type(request["version"]) is int and request["version"] == VERSION, "version")
    require(isinstance(request["job_id"], str) and JOB.fullmatch(request["job_id"]), "job_id")
    require(isinstance(request["runtime_version"], str) and HEX.fullmatch(request["runtime_version"]), "runtime_version")
    require(request["gpu_tier"] in ("cheap", "primary", "top"), "gpu_tier")
    models = request["models"]
    fields(models, ("unet", "weight_dtype", "clip", "clip_type", "clip_device", "vae"))
    for k in ("unet", "clip", "vae"):
        model_name(models[k])
    require(models["weight_dtype"] in ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"), "weight_dtype")
    require(isinstance(models["clip_type"], str) and bool(models["clip_type"]), "clip_type")
    require(models["clip_device"] in ("default", "cpu"), "clip_device")
    require(isinstance(request["loras"], list), "loras")
    for lora in request["loras"]:
        fields(lora, ("name", "strength_model", "strength_clip"))
        model_name(lora["name"])
        for key in ("strength_model", "strength_clip"):
            number(lora[key], -100, 100, key)
    for k in ("positive", "negative"):
        require(isinstance(request[k], str), k)
    snap = request["snapref"]
    fields(snap, ("enabled", "adapter", "character_mode", "character_strength", "style_strength", "fidelity", "two_characters", "source_hashes"))
    require(type(snap["enabled"]) is bool and type(snap["two_characters"]) is bool, "snapref flags")
    if snap["enabled"]:
        model_name(snap["adapter"])
        require(snap["character_mode"] in ("Character", "Character & Style"), "character_mode")
        for k in ("character_strength", "style_strength"):
            number(snap[k], 0, 2, k)
        number(snap["fidelity"], 0, 1, "fidelity")
    init = request["init"]
    require(isinstance(init, dict) and set(init) in ({"enabled"}, {"enabled", "repeat"}), "init")
    require(type(init["enabled"]) is bool, "init.enabled")
    if "repeat" in init:
        require(init["enabled"], "disabled Init repeat")
        integer(init["repeat"], 1, 4096, "init.repeat")
    sampling = request["sampling"]
    fields(sampling, ("seed", "steps", "cfg", "sampler", "scheduler", "denoise", "width", "height", "batch_size"))
    integer(sampling["seed"], 0, 2**64-1, "seed")
    integer(sampling["steps"], 1, 10000, "steps")
    number(sampling["cfg"], 0, 100, "cfg")
    number(sampling["denoise"], 0, 1, "denoise")
    for k in ("width", "height"):
        integer(sampling[k], 16, 16384, k)
        require(sampling[k] % 8 == 0, k)
    integer(sampling["batch_size"], 1, 4096, "batch_size")
    for k in ("sampler", "scheduler"):
        require(isinstance(sampling[k], str) and bool(sampling[k]), k)
    assets = request["assets"]
    require(isinstance(assets, dict) and all(isinstance(k, str) for k in assets), "asset sockets")
    style_batch = request.get("style_batch")
    if "style_batch" in request:
        fields(style_batch, ("styles", "cycle_seeds", "warning"))
        require(snap["enabled"] and snap["style_strength"] > 0, "style batch requires active SnapRef")
        require(not ({"style", "style_2"} & set(assets)), "ambiguous style batch inputs")
        require(isinstance(style_batch["styles"], list) and
                1 <= len(style_batch["styles"]) <= min(STYLE_LIMIT, sampling["batch_size"]), "style batch presets")
        slots, refs = [], []
        for style in style_batch["styles"]:
            fields(style, ("slot", "refs"))
            require(isinstance(style["slot"], str) and STYLE_SLOT.fullmatch(style["slot"]), "style preset slot")
            require(isinstance(style["refs"], list) and 1 <= len(style["refs"]) <= 2, "style references")
            require(all(isinstance(k, str) and STYLE_ASSET.fullmatch(k) for k in style["refs"]), "style reference keys")
            slots.append(style["slot"])
            refs += style["refs"]
        require(len(set(slots)) == len(slots) and len(set(refs)) == len(refs), "duplicate style batch entries")
        require(set(refs) == {k for k in assets if STYLE_ASSET.fullmatch(k)}, "style batch asset mapping")
        require(all(k in assets for k in refs), "missing style assets")
        require(isinstance(style_batch["cycle_seeds"], list) and
                all(type(v) is int for v in style_batch["cycle_seeds"]) and
                style_batch["cycle_seeds"] == cycle_seeds(sampling["seed"], sampling["batch_size"], len(slots)), "style cycle seeds")
        require(isinstance(style_batch["warning"], str) and len(style_batch["warning"]) <= 2048, "style warning")
        require(not init.get("repeat") or init["repeat"] == sampling["batch_size"], "style batch Init repeat")
    else:
        require(not any(STYLE_ASSET.fullmatch(k) for k in assets), "unplanned style assets")
    require(all(k in SOCKETS or STYLE_ASSET.fullmatch(k) for k in assets), "asset sockets")
    total_refs = 0
    for socket, asset in assets.items():
        fields(asset, ("id", "dtype", "shape", "layout"))
        require(isinstance(asset["id"], str) and HEX.fullmatch(asset["id"]), "asset id")
        require(asset["dtype"] in ("float32", "float16", "float64"), "asset dtype")
        shape = asset["shape"]
        require(isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape), "asset shape")
        if socket == "init_mask":
            require(asset["layout"] == "BHW" and len(shape) == 3, socket)
        else:
            require(asset["layout"] == "BHWC" and len(shape) == 4 and shape[-1] == 3, socket)
        if STYLE_ASSET.fullmatch(socket):
            require(shape[0] == 1, "style reference must contain one picture")
        if is_reference_socket(socket):
            require(snap["enabled"], "disabled SnapRef asset")
            total_refs += shape[0]
        else:
            require(init["enabled"], "disabled Init asset")
    require(total_refs <= 8, "SnapRef reference count")
    hashes = snap["source_hashes"]
    require(isinstance(hashes, dict), "SnapRef source hashes")
    if total_refs:
        require(set(hashes) == set(SNAPREF_FILES) and all(isinstance(v, str) and HEX.fullmatch(v) for v in hashes.values()), "SnapRef source fingerprint")
    else:
        require(not hashes, "unused SnapRef source fingerprint")
    require(not init["enabled"] or "init_image" in assets, "Init image")
    require("init_mask" not in assets or "init_image" in assets, "Init mask")
    if init["enabled"]:
        require(assets["init_image"]["shape"][0] == 1, "Init batch before RepeatLatentBatch")
    return request


def request_digest(request):
    validate(request)
    return digest(request)


def required_models(request):
    validate(request)
    m = request["models"]
    items = [("diffusion_models", m["unet"]), ("text_encoders", m["clip"]), ("vae", m["vae"])]
    items += [("loras", l["name"]) for l in request["loras"]]
    if request["snapref"]["enabled"] and any(is_reference_socket(s) for s in request["assets"]):
        items.append(("loras", request["snapref"]["adapter"]))
    return list(dict.fromkeys(items))

