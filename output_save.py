"""NAS-only individual image output; no GPU or worker deployment dependency."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import re
import uuid

import numpy as np
from PIL import Image, PngImagePlugin


def link(prompt, value):
    if (isinstance(value, list) and len(value) == 2 and type(value[1]) is int
            and str(value[0]) in prompt):
        return str(value[0])
    return None


def inputs(prompt, node_id):
    return prompt.get(node_id, {}).get("inputs", {})


def kind(prompt, node_id):
    return prompt.get(node_id, {}).get("class_type")


def title(prompt, node_id, fallback):
    value = prompt.get(node_id, {}).get("_meta", {}).get("title", "")
    if isinstance(value, str) and value.strip() and value not in (
        "AnimaCharaPreset", "Chara Reference Set", "AnimaStylePreset", "Style Reference Set"
    ):
        return value.strip()
    return fallback


def selected(p, node_id, chara):
    source = inputs(p, node_id)
    choice = source.get("choice")
    if not isinstance(choice, str):
        return None
    if chara:
        if choice == "Wild":
            key = "Wild"
        elif re.fullmatch(r"Chara [1-9][0-9]*", choice):
            key = choice.replace(" ", "")
        else:
            return None
    else:
        if choice == "Danbooru Direct":
            return "Danbooru"
        if not re.fullmatch(r"絵師[1-9][0-9]*", choice):
            return None
        key = "Artist" + choice[2:]
    ref = link(p, source.get(key))
    expected = "AnimaCharaPreset" if chara else "AnimaStylePreset"
    if kind(p, ref) == expected:
        return title(p, ref, choice)
    return choice if ref else None


def ancestry(p, start, accepted):
    """Pick only an unambiguous upstream node of the requested contract."""
    visited, found = set(), set()
    todo = [start] if start else []
    while todo:
        node_id = todo.pop()
        if node_id in visited:
            continue
        visited.add(node_id)
        if kind(p, node_id) in accepted:
            found.add(node_id)
            continue
        for value in inputs(p, node_id).values():
            ref = link(p, value)
            if ref and ref not in visited:
                todo.append(ref)
    return next(iter(found)) if len(found) == 1 else None


def chara_name(p, generation, request):
    src = inputs(p, generation)
    router_types = {"AnimaCharaPairRouter", "AnimaCharaSnapRefs",
                    "AnimaWiredCharaSnapRefs", "AnimaCharaSnapRefsWired"}
    router = ancestry(p, link(p, src.get("character")), router_types)
    if router is None:
        router = ancestry(p, link(p, src.get("positive")), router_types)
    snap = request.get("snapref", {})
    two = bool(snap.get("two_characters"))
    if not snap.get("enabled"):
        # Character routing is driven by the actual prompt count even when
        # references are disabled. Only infer explicit two-subject count tags.
        two = bool(re.search(r"(?<!\w)2(?:girls|boys|others)(?!\w)",
                             str(request.get("positive", "")), re.I))
    if router:
        r = inputs(p, router)
        names = []
        if kind(p, router) == "AnimaCharaPairRouter":
            for key in ("A", "B") if two else ("A",):
                ref = link(p, r.get(key))
                if kind(p, ref) == "AnimaCharaPresetSwitch":
                    name = selected(p, ref, True)
                elif kind(p, ref) == "AnimaCharaPreset":
                    name = title(p, ref, None)
                else:
                    name = None
                if name:
                    names.append(name)
        else:
            for key in ("chara_a", "chara_b") if two else ("chara_a",):
                value = r.get(key)
                if isinstance(value, str) and value:
                    names.append(value)
        if names:
            return " + ".join(names)
    return "Chara"


def style_names(p, generation, request, count):
    src = inputs(p, generation)
    snap = request.get("snapref", {})
    if request and (not snap.get("enabled") or not snap.get("style_strength", 0)):
        return ["NoStyle"] * count
    slot_rows = request.get("style_batch", {}).get("styles", [])
    if slot_rows:
        # The worker cycles the *retained* slots, not the original UI list.
        # A truncated reference can remove a complete style from the cycle.
        names = []
        switch = link(p, src.get("style_plan"))
        sw = inputs(p, switch)
        for row in slot_rows:
            slot = row["slot"]
            match = re.fullmatch(r"style_preset_([1-9][0-9]*)", slot)
            if not match:
                names.append("Style")
                continue
            number = int(match[1])
            if number == 1:
                names.append("Danbooru")
                continue
            node_id = link(p, src.get(slot)) or link(p, sw.get("Artist" + str(number - 1)))
            names.append(title(p, node_id, "絵師" + str(number - 1)))
        return [names[i % len(names)] for i in range(count)]
    switch = link(p, src.get("style_plan")) or link(p, src.get("style"))
    if kind(p, switch) == "AnimaStylePresetSwitch":
        name = selected(p, switch, False)
    elif kind(p, switch) == "AnimaStylePreset":
        name = title(p, switch, None)
    elif kind(p, switch) == "AnimaStyleSnapRefs":
        value = inputs(p, switch).get("choice")
        name = value if isinstance(value, str) else None
    else:
        name = None
    return [name or "Style"] * count


def init_asset_id(request):
    """Reuse the actual logical tensor ID; None = unknown, "" = disabled."""
    enabled = request.get("init", {}).get("enabled")
    if enabled is False:
        return ""
    if enabled is not True:
        return None
    aid = request.get("assets", {}).get("init_image", {}).get("id")
    return aid if isinstance(aid, str) and re.fullmatch(r"[0-9a-f]{64}", aid) else None


def resolved_names(prompt, save_id, count, read_settings, prompt_id):
    """Only name a direct ModalGenerate image batch; never guess after a reorder."""
    fallback = [("Chara", "Style", None)] * count
    gen = link(prompt, inputs(prompt, str(save_id)).get("images"))
    if kind(prompt, gen) != "ModalGenerate":
        return fallback
    job_id = hashlib.sha256((str(prompt_id) + ":" + gen).encode()).hexdigest()
    try:
        settings = json.loads(read_settings(job_id))
        request = settings["request"]
        shape = settings.get("result_shape")
        if shape and int(shape[0]) != count:
            return fallback
        aid = init_asset_id(request)
        fallback = [("Chara", "Style", aid)] * count
        chara = chara_name(prompt, gen, request)
        return [(chara, n, aid) for n in style_names(prompt, gen, request, count)]
    except Exception as exc:
        # A naming lookup must never lose an already paid-for image.
        print("[Modal Bridge] output naming fallback:", type(exc).__name__, flush=True)
        return fallback


# Expand tokens before path sanitization (the modifier contains a backslash).
# One pass avoids interpreting token-like text from preset titles.
FILENAME_TOKEN = re.compile(r"\{(chara|style|init_sha)(?:\\([1-9]|[1-5][0-9]|6[0-4]))?\}")


def clean_filename(template, chara, style, aid=None):
    def expand(match):
        token, length = match.groups()
        if token == "chara" or token == "style":
            return match[0] if length else (chara if token == "chara" else style)
        if aid == "":
            return "NoInit"
        if not isinstance(aid, str) or not re.fullmatch(r"[0-9a-f]{64}", aid):
            return "InitUnknown"
        return aid[:int(length)] if length else aid

    name = FILENAME_TOKEN.sub(expand, template)
    # Windows/SMB-safe leaf only, including strings provided via preset titles.
    name = re.sub(r'[<>:"/\\|?*%\x00-\x1f]', "_", name).strip(" .")
    if not name or name in (".", ".."):
        name = "ComfyUI"
    if re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", name, re.I):
        name = "_" + name
    name = name.encode("utf-8")[:170].decode("utf-8", "ignore").rstrip(" .")
    return name or "ComfyUI"


def metadata(prompt, extra, disabled=False):
    png = PngImagePlugin.PngInfo()
    exif = Image.Exif()
    if disabled:
        return png, exif
    # Same key:serialized-JSON convention as the ComfyUI v0.49.2 WebP writer.
    fields = {}
    if prompt is not None:
        fields["prompt"] = prompt
    fields.update({k: v for k, v in (extra or {}).items() if k != "prompt"})
    if "prompt" in fields:
        exif[0x0110] = "prompt:" + json.dumps(fields["prompt"])
    for index, (key, value) in enumerate((k, v) for k, v in fields.items() if k != "prompt"):
        exif[0x010F - index] = key + ":" + json.dumps(value)
    for key, value in fields.items():
        png.add_text(key, json.dumps(value))
    return png, exif


def atomic_image(image, directory, leaf, counter, fmt, png, exif):
    """Publish a complete file atomically without replacing any existing output."""
    directory = Path(directory)
    tmp = directory / (".modal-save-" + uuid.uuid4().hex + ".tmp")
    try:
        # Like standard SaveImage, let the target directory's ACL and umask
        # decide permissions. No chmod/chown or manual snapshots.
        with tmp.open("xb") as stream:
            if fmt == "webp":
                image.save(stream, format="WEBP", lossless=True, quality=80, method=4, exact=True, exif=exif)
            else:
                image.save(stream, format="PNG", compress_level=4, pnginfo=png)
            stream.flush()
            os.fsync(stream.fileno())
        while True:
            name = f"{leaf}_{counter:05}_.{fmt}"
            try:
                os.link(tmp, directory / name)
                return name
            except FileExistsError:
                counter += 1
    finally:
        tmp.unlink(missing_ok=True)


class ModalSaveImage:
    """One still image per batch element, standard ComfyUI history/preview."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "filename_prefix": ("STRING", {"default": "{chara} - {style}",
                                           "tooltip": r"{chara}, {style}, {init_sha} or {init_sha\6} (1–64 hex digits)"}),
            "format": (["webp_lossless", "png"], {"default": "webp_lossless"}),
            "date_folder": ("BOOLEAN", {"default": True}),
        }, "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "Modal Bridge"

    def save_images(self, images, filename_prefix, format, date_folder,
                    prompt=None, extra_pnginfo=None, unique_id=None):
        import folder_paths
        from comfy.cli_args import args
        from comfy_execution.utils import get_executing_context
        from .integrated_client import Client

        if format not in ("webp_lossless", "png"):
            raise ValueError("Unknown output format")
        ctx = get_executing_context()
        labels = resolved_names(prompt or {}, unique_id, len(images), Client.result_settings,
                                ctx.prompt_id if ctx else None)
        output = folder_paths.get_output_directory()
        day = datetime.now().strftime("%Y-%m-%d")
        png, exif = metadata(prompt, extra_pnginfo, args.disable_metadata)
        fmt = "webp" if format == "webp_lossless" else "png"
        results = []
        for tensor, (chara, style, aid) in zip(images, labels):
            pixels = np.clip(255.0 * tensor.cpu().numpy(), 0, 255).astype(np.uint8)
            image = Image.fromarray(pixels)
            leaf = clean_filename(filename_prefix, chara, style, aid)
            prefix = day + "/" + leaf if date_folder else leaf
            directory, leaf, counter, subfolder, _ = folder_paths.get_save_image_path(
                prefix, output, image.width, image.height)
            if not Path(directory).resolve().is_relative_to(Path(output).resolve()):
                raise ValueError("Image output resolves outside the configured output directory")
            name = atomic_image(image, directory, leaf, counter, fmt, png, exif)
            results.append({"filename": name, "subfolder": subfolder, "type": "output"})
        return {"ui": {"images": results}}
