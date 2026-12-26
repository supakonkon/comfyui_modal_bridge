"""Standard ComfyUI Queue entry point for fixed remote image generation."""
from __future__ import annotations
import hashlib
import json
import time

import folder_paths
import torch
import comfy.samplers
import comfy.utils
from comfy_execution.utils import get_executing_context

from .modal_app.generation_contract import (SOCKETS, VERSION, STYLE_SLOT, STYLE_LIMIT,
                                            parse_style_selection, cycle_seeds, is_reference_socket)
from .integrated_client import Client, encode_inputs, snapref_hashes, queue_progress, check_style_batch_snapref
from .style_prompt import slot_for_style


def _one(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 1:
        raise ValueError("Expected one value for " + name)
    return value[0]


def _images(value):
    if value is None:
        return None
    images = [x for x in value if x is not None]
    if not images:
        return None
    if len(images) == 1:
        return images[0]
    if any(tuple(x.shape[1:]) != tuple(images[0].shape[1:]) for x in images):
        raise ValueError("IMAGE list has different shapes; supply an explicit IMAGE batch")
    return torch.cat(images, dim=0)


def _dropdown(kind, fallback="none"):
    return folder_paths.get_filename_list(kind) or [fallback]


def queue_job(node_id, name):
    """Job ID of the current execution, and its callback for ComfyUI's native progress bar."""
    ctx = get_executing_context()
    if ctx is None or not ctx.prompt_id:
        raise RuntimeError(name + " requires the standard ComfyUI Queue")
    identity = str(ctx.prompt_id) + ":" + node_id
    if ctx.list_index:      # a node that ComfyUI runs once per list element: one job each
        identity += ":" + str(ctx.list_index)
    # Same native ProgressBar hook as ComfyUI's own sampling callback.
    # No custom UI events, phase percentages, DOM patches or preview data.
    bar = comfy.utils.ProgressBar(1, node_id=node_id)
    last_value = None

    def progress(stage, detail=None):
        nonlocal last_value
        value = queue_progress(last_value, stage, detail)
        if value != last_value:
            bar.update_absolute(*value)
            last_value = value

    return hashlib.sha256(identity.encode()).hexdigest(), progress


class ModalLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        strength = {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}
        return {"required": {"name": (_dropdown("loras"),),
                             "strength_model": ("FLOAT", strength),
                             "strength_clip": ("FLOAT", strength),
                             "enabled": ("BOOLEAN", {"default": True})},
                "optional": {"previous": ("MODAL_LORAS",)}}

    RETURN_TYPES = ("MODAL_LORAS",)
    FUNCTION = "build"
    CATEGORY = "Modal Bridge"

    def build(self, name, strength_model, strength_clip, enabled, previous=None):
        loras = list(previous or [])
        if enabled and (strength_model or strength_clip):
            loras.append(dict(name=name, strength_model=strength_model, strength_clip=strength_clip))
        return (loras,)


class ModalModelChoice:
    """Keep a string-selected model branch and its SnapRef flag in agreement."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "selection": ("STRING", {"forceInput": True}),
            "snapref_choice": ("STRING", {"default": "SnapRef"}),
            **{f"choice_{i}": ("STRING", {"default": ""}) for i in range(1, 4)},
        }, "optional": {f"loras_{i}": ("MODAL_LORAS", {"lazy": True}) for i in range(1, 4)},
                "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT"}}

    RETURN_TYPES = ("MODAL_LORAS", "BOOLEAN")
    RETURN_NAMES = ("loras", "snapref_enabled")
    FUNCTION = "select"
    CATEGORY = "Modal Bridge"

    @staticmethod
    def _branch(selection, snapref_choice, choice_1, choice_2, choice_3):
        labels = [snapref_choice, choice_1, choice_2, choice_3]
        assigned = [label for label in labels if label]
        if not snapref_choice or len(set(assigned)) != len(assigned):
            raise ValueError("Set unique, exact model-choice labels")
        if not selection or selection not in assigned:
            raise ValueError("No Modal model branch for the selected label")
        return labels.index(selection)

    def check_lazy_status(self, selection, snapref_choice, choice_1, choice_2, choice_3,
                          unique_id, dynprompt, **kwargs):
        branch = self._branch(selection, snapref_choice, choice_1, choice_2, choice_3)
        key = f"loras_{branch}"
        connected = dynprompt.get_node(str(unique_id))["inputs"]
        return [key] if branch and key in connected and kwargs.get(key) is None else []

    def select(self, selection, snapref_choice, choice_1, choice_2, choice_3, **kwargs):
        branch = self._branch(selection, snapref_choice, choice_1, choice_2, choice_3)
        if not branch:
            return ([], True)
        key = f"loras_{branch}"
        if kwargs.get(key) is None:
            raise ValueError("Selected model branch has no Modal LoRA descriptor")
        return (kwargs[key], False)


class StyleInputs(dict):
    """Numbered optional sockets grow in the browser; accept saved higher slots."""
    def __contains__(self, key):
        return super().__contains__(key) or (
            isinstance(key, str) and (STYLE_SLOT.fullmatch(key) is not None or key == "style_use_second"))

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        if key == "style_use_second":
            return ("BOOLEAN", {"lazy": True})
        if key in self:
            return ("ANIMA_STYLE_REF", {"lazy": True})
        raise KeyError(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


def build_style_batch(values, selected, presets, batch_size, seed, character_strength, use_second=True):
    """Reserve a first picture per active style before spending spare reference slots."""
    selected = selected[:batch_size]
    # Keep shared Chara priority and at least one Style picture, as before.
    budget = STYLE_LIMIT - 1
    total = 0
    for name in ("character", "character_2"):
        image = values.get(name)
        if image is None or character_strength <= 0:
            values.pop(name, None)
            continue
        total += int(image.shape[0])
        count = min(budget, int(image.shape[0]))
        if count:
            values[name] = image[:count]
            budget -= count
        else:
            values.pop(name, None)
    used = STYLE_LIMIT - 1 - budget
    omitted_chara = total - used
    # The lazy dependency planner and this allocator use the same active
    # prefix. Only drop entire styles if even their primary pictures cannot fit.
    retained = selected[:STYLE_LIMIT - used]
    styles, secondary = [], []

    def add_picture(style, image):
        nonlocal used
        used += 1
        key = f"style_batch_{used}"
        values[key] = image
        style["refs"].append(key)

    for slot in retained:
        pair = _one(presets.get(slot), slot)
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] is None:
            raise ValueError("Expected a Style Reference Set: " + slot)
        for image in pair if use_second else pair[:1]:
            if image is not None and (len(image.shape) != 4 or image.shape[0] != 1 or image.shape[-1] != 3):
                raise ValueError("Style Reference Set requires single RGB images: " + slot)
        style = {"slot": slot, "refs": []}
        add_picture(style, pair[0])
        styles.append(style)
        if use_second and pair[1] is not None:
            secondary.append((style, pair[1]))
    if not styles:
        raise ValueError("No usable selected Style reference")

    # Optional reference2 can never crowd out another style's reference1.
    # Spend remaining slots in selection order, without changing row order.
    extras = secondary[:STYLE_LIMIT - used]
    for style, image in extras:
        add_picture(style, image)
    omitted_second = len(secondary) - len(extras)
    omitted_styles = selected[len(retained):]
    warning = ""
    if omitted_chara or omitted_second or omitted_styles:
        warning = (f"SnapRef reference limit: retained {used}/{STYLE_LIMIT} pictures, "
                   f"{len(styles)} of {len(selected)} styles; "
                   f"omitted Chara pictures={omitted_chara}, Style2 pictures={omitted_second}, "
                   f"whole styles={len(omitted_styles)}.")
    return {"styles": styles, "cycle_seeds": cycle_seeds(seed, batch_size, len(styles)),
            "warning": warning}


def unpack_style_plan(raw):
    plan = _one(raw, "Style Plan")
    if not isinstance(plan, dict) or set(plan) != {"cycle", "strength", "groups"}:
        raise ValueError("Expected Style Plan from Style Preset Switch")
    if type(plan["cycle"]) is not bool or not isinstance(plan["groups"], (tuple, list)):
        raise ValueError("Invalid Style Plan")
    strength = float(plan["strength"])
    if not 0 <= strength <= 2:
        raise ValueError("Invalid Style Plan strength")
    slots, presets = [], {}
    for key, pair in plan["groups"]:
        slot = slot_for_style(key)
        if slot in presets or not isinstance(pair, (tuple, list)) or len(pair) != 2 or pair[0] is None:
            raise ValueError("Invalid Style Plan reference group")
        slots.append(slot)
        presets[slot] = [pair]
    if not plan["cycle"] and len(slots) > 1:
        raise ValueError("Single Style Plan contains multiple presets")
    return plan["cycle"], strength, slots, presets


class ModalGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        clip_types = nodes.CLIPLoader.INPUT_TYPES()["required"]["type"]
        dtype = nodes.UNETLoader.INPUT_TYPES()["required"]["weight_dtype"]
        lazy = {"lazy": True}
        strength = {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "lazy": True}
        return {"required": {
            "unet": (_dropdown("diffusion_models"),),
            "weight_dtype": dtype,
            "clip": (_dropdown("text_encoders"),),
            "clip_type": clip_types,
            "clip_device": (["default", "cpu"],),
            "vae": (_dropdown("vae"),),
            "positive": ("STRING", {"default": "", "multiline": True, "forceInput": False}),
            "negative": ("STRING", {"default": "", "multiline": True, "forceInput": False}),
            "snapref_enabled": ("BOOLEAN", {"default": False}),
            "adapter": (["none"] + [n for n in _dropdown("loras") if "snapref" in n.lower()], lazy),
            "character_mode": (["Character", "Character & Style"], lazy),
            "character_strength": ("FLOAT", strength),
            "style_strength": ("FLOAT", strength),
            "fidelity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "lazy": True}),
            "two_characters": ("BOOLEAN", {"default": False, "lazy": True}),
            "init_enabled": ("BOOLEAN", {"default": False}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "steps": ("INT", {"default": 30, "min": 1, "max": 10000}),
            "cfg": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 100.0, "step": 0.1}),
            "sampler": (comfy.samplers.KSampler.SAMPLERS,),
            "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
            "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "width": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 8}),
            "height": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 8}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
        }, "optional": StyleInputs({
            **{name: ("IMAGE", lazy) for name in SOCKETS[:5]},
            "init_mask": ("MASK", lazy),
            "init_repeat": ("INT", {"default": 0, "min": 0, "max": 4096, "lazy": True,
                                   "tooltip": "0 uses Batch Size; otherwise the original Repeat Latent Batch count."}),
            "loras": ("MODAL_LORAS",),
            "style_selection": ("STRING", {"default": ""}),
            "style_plan": ("ANIMA_STYLE_PLAN", lazy),
        }), "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT",
                       "execution_list": "EXECUTION_LIST"}}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "settings")
    FUNCTION = "generate"
    CATEGORY = "Modal Bridge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def check_lazy_status(self, snapref_enabled, init_enabled, unique_id, dynprompt, **kwargs):
        node_id = _one(unique_id, "unique_id")
        prompt = _one(dynprompt, "dynprompt")
        connected = prompt.get_node(node_id)["inputs"]
        keys, active = [], []
        if _one(snapref_enabled, "snapref_enabled"):
            fixed_plan = "style_plan" in connected
            selection = [] if fixed_plan else parse_style_selection(
                _one(kwargs["style_selection"], "style_selection")
                if kwargs.get("style_selection") is not None else "")
            active = selection[:_one(kwargs["batch_size"], "batch_size")] if selection else []
            keys += list(SOCKETS[:2]) if fixed_plan or active else list(SOCKETS[:4])
            keys += ["adapter", "character_mode", "character_strength", "fidelity", "two_characters"]
            keys += ["style_plan"] if fixed_plan else ["style_strength", "style_use_second"]
        if _one(init_enabled, "init_enabled"):
            keys += list(SOCKETS[4:]) + ["init_repeat"]
        pending = [k for k in keys if k in connected and
                   (kwargs.get(k) is None or all(v is None for v in kwargs[k]))]
        if pending or not active:
            return pending
        if _one(kwargs["style_strength"], "style_strength") <= 0:
            return []
        char_count = 0
        if _one(kwargs["character_strength"], "character_strength") > 0:
            for name in SOCKETS[:2]:
                image = _images(kwargs.get(name))
                if image is not None:
                    char_count += int(image.shape[0])
        budget = STYLE_LIMIT - min(STYLE_LIMIT - 1, char_count)
        # Primary references have priority over every optional secondary
        # reference. Do not stop evaluating styles because earlier pairs have two images.
        for slot in active[:budget]:
            if slot not in connected:
                raise ValueError("Selected Style Reference Set is not connected: " + slot)
            if kwargs.get(slot) is None or all(v is None for v in kwargs[slot]):
                return [slot]
            pair = _one(kwargs[slot], slot)
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] is None:
                raise ValueError("Expected a Style Reference Set: " + slot)
        return []

    def generate(self, unique_id, dynprompt, execution_list, **kwargs):
        started_at = time.monotonic()
        node_id = str(_one(unique_id, "unique_id"))
        job_id, progress = queue_job(node_id, "Modal Generate")

        def val(name):
            return _one(kwargs[name], name)
        snap_on, init_on = val("snapref_enabled"), val("init_enabled")
        fixed_plan = snap_on and kwargs.get("style_plan") is not None
        selection, preset_values = [], kwargs
        style_strength = val("style_strength") if snap_on and not fixed_plan else 1.0
        use_second = val("style_use_second") if kwargs.get("style_use_second") is not None else True
        single_pair = None
        if fixed_plan:
            cycle, style_strength, slots, preset_values = unpack_style_plan(kwargs["style_plan"])
            if cycle:
                selection = slots
                use_second = True  # the switch already resolved Style2
            elif slots:
                single_pair = _one(preset_values[slots[0]], slots[0])
        elif snap_on:
            selection = parse_style_selection(val("style_selection") if kwargs.get("style_selection") is not None else "")
        values = {}
        for name in SOCKETS:
            if (name in SOCKETS[:4] and snap_on) or (name in SOCKETS[4:] and init_on):
                if (selection or fixed_plan) and name in SOCKETS[2:4]:
                    continue
                values[name] = _images(kwargs.get(name))
        if single_pair is not None and style_strength > 0:
            values.update(style=single_pair[0], style_2=single_pair[1])
        style_batch = None
        if selection and style_strength > 0:
            if init_on and "init_repeat" in kwargs and val("init_repeat") not in (0, val("batch_size")):
                raise ValueError("Style batch requires Init repeat to equal Batch Size (or 0)")
            check_style_batch_snapref()
            style_batch = build_style_batch(values, selection, preset_values, val("batch_size"),
                                            val("seed"), val("character_strength"), use_second)
            if style_batch["warning"]:
                print("[modal_bridge] WARNING: " + style_batch["warning"], flush=True)
            print("[modal_bridge] integrated style plan:", json.dumps({
                "job_id": job_id, "batch_size": val("batch_size"),
                "selected": selection, "active": selection[:val("batch_size")],
                "retained": style_batch["styles"],
                "chara_refs": sum(int(values[k].shape[0]) for k in SOCKETS[:2] if k in values),
                "seed_cycles": len(style_batch["cycle_seeds"]),
                "warning": style_batch["warning"],
            }, separators=(",", ":")), flush=True)
        client = Client()
        assets, encoded, refresh_ids = encode_inputs(values, client.cache)
        has_refs = any(is_reference_socket(name) for name in assets)
        snap = dict(enabled=snap_on, adapter=val("adapter") if snap_on else "none",
                    character_mode=val("character_mode") if snap_on else "Character",
                    character_strength=val("character_strength") if snap_on else 1.0,
                    style_strength=style_strength,
                    fidelity=val("fidelity") if snap_on else 1.0,
                    two_characters=val("two_characters") if snap_on else False,
                    source_hashes=snapref_hashes() if has_refs else {})
        init = {"enabled": init_on}
        if init_on and "init_repeat" in kwargs:
            repeat = val("init_repeat")
            if repeat:
                init["repeat"] = repeat
        request = dict(version=VERSION, job_id=job_id, runtime_version="0"*64, gpu_tier="primary",
                       models={k: val(k) for k in ("unet", "weight_dtype", "clip", "clip_type", "clip_device", "vae")},
                       loras=val("loras") if "loras" in kwargs else [],
                       positive=val("positive"), negative=val("negative"), snapref=snap,
                       init=init,
                       sampling={k: val(k) for k in ("seed", "steps", "cfg", "sampler", "scheduler",
                                                     "denoise", "width", "height", "batch_size")},
                       assets=assets)
        if style_batch is not None:
            request["style_batch"] = style_batch
        import nodes
        browser = nodes.NODE_CLASS_MAPPINGS.get("DanbooruBrowser")
        history = []
        accepted = None
        if browser is not None and hasattr(browser, "modal_history_for"):
            history = browser.modal_history_for(node_id)
            def accepted(jid, pids):
                if pids:
                    browser.record_history(pids, "modal:" + jid)
        elif any(n.get("class_type") == "DanbooruBrowser" for n in _one(dynprompt, "dynprompt").get_original_prompt().values()):
            raise RuntimeError("Danbooru Browser needs integrated history support; update the companion node")
        if accepted:
            for jid, dg, pids in client.cache.pending_history():
                try:
                    accepted(jid, pids)
                    client.cache.mark_history_done(jid, dg)
                except Exception as exc:
                    print("[modal_bridge] pending history deferred:", type(exc).__name__, flush=True)
        result = client.generate(request, encoded, history=history, accepted=accepted,
                                 progress=progress, started_at=started_at, refresh_ids=refresh_ids)
        settings = client.cache.settings(job_id)
        return (torch.from_numpy(result), settings)


class ModalRecover:
    """Recover a previous result via Queue without executing its generation graph."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"job_id": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "settings")
    FUNCTION = "recover"
    CATEGORY = "Modal Bridge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def recover(self, job_id):
        import nodes
        browser = nodes.NODE_CLASS_MAPPINGS.get("DanbooruBrowser")
        accepted = None
        if browser is not None and hasattr(browser, "record_history"):
            def accepted(jid, pids):
                if pids:
                    browser.record_history(pids, "modal:" + jid)
        jid = job_id.strip()
        result = Client.recover(jid, accepted=accepted, output="IMAGE")
        return (torch.from_numpy(result), Client.result_settings(jid))


class ModalJobSettings:
    """Inspect a historical job, even when its image receipt has expired."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"job_id": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("settings",)
    FUNCTION = "inspect"
    CATEGORY = "Modal Bridge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def inspect(self, job_id):
        return (Client.result_settings(job_id.strip()),)


NODE_CLASS_MAPPINGS = {"ModalGenerate": ModalGenerate, "ModalLoRA": ModalLoRA,
                       "ModalModelChoice": ModalModelChoice, "ModalRecover": ModalRecover,
                       "ModalJobSettings": ModalJobSettings}
NODE_DISPLAY_NAME_MAPPINGS = {"ModalGenerate": "Modal Generate", "ModalLoRA": "Modal LoRA",
                              "ModalModelChoice": "Modal Model Choice", "ModalRecover": "Modal Recover Result",
                              "ModalJobSettings": "Modal Job Settings"}

