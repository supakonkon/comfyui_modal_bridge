"""Standard ComfyUI Queue entry point for fixed remote image generation."""
from __future__ import annotations
import hashlib
import time

import folder_paths
import torch
import comfy.samplers
import comfy.utils
from comfy_execution.utils import get_executing_context

from .modal_app.generation_contract import SOCKETS, VERSION
from .integrated_client import Client, encode_inputs, snapref_hashes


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
        }, "optional": {
            **{name: ("IMAGE", lazy) for name in SOCKETS[:5]},
            "init_mask": ("MASK", lazy),
            "init_repeat": ("INT", {"default": 0, "min": 0, "max": 4096, "lazy": True,
                                   "tooltip": "0 uses Batch Size; otherwise the original Repeat Latent Batch count."}),
            "loras": ("MODAL_LORAS",),
        }, "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT",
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
        keys = []
        if _one(snapref_enabled, "snapref_enabled"):
            keys += list(SOCKETS[:4]) + ["adapter", "character_mode", "character_strength",
                                         "style_strength", "fidelity", "two_characters"]
        if _one(init_enabled, "init_enabled"):
            keys += list(SOCKETS[4:]) + ["init_repeat"]
        return [k for k in keys if k in connected and
                (k not in kwargs or all(v is None for v in kwargs[k]))]

    def generate(self, unique_id, dynprompt, execution_list, **kwargs):
        started_at = time.monotonic()
        ctx = get_executing_context()
        if ctx is None or not ctx.prompt_id:
            raise RuntimeError("Modal Generate requires the standard ComfyUI Queue")
        node_id = str(_one(unique_id, "unique_id"))
        job_id = hashlib.sha256((str(ctx.prompt_id) + ":" + node_id).encode()).hexdigest()
        def val(name):
            return _one(kwargs[name], name)
        snap_on, init_on = val("snapref_enabled"), val("init_enabled")
        values = {}
        for name in SOCKETS:
            if (name in SOCKETS[:4] and snap_on) or (name in SOCKETS[4:] and init_on):
                values[name] = _images(kwargs.get(name))
        client = Client()
        assets, encoded, refresh_ids = encode_inputs(values, client.cache)
        has_refs = any(name in assets for name in SOCKETS[:4])
        snap = dict(enabled=snap_on, adapter=val("adapter") if snap_on else "none",
                    character_mode=val("character_mode") if snap_on else "Character",
                    character_strength=val("character_strength") if snap_on else 1.0,
                    style_strength=val("style_strength") if snap_on else 1.0,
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
        # Native ComfyUI progress is the real sampler numerator/denominator only.
        # Preparation and result transfer have no honest step count.
        bar = comfy.utils.ProgressBar(val("steps"), node_id=node_id)
        last_sample = None
        progress_ui_error = False

        def progress(stage, detail=None):
            nonlocal last_sample, progress_ui_error
            if detail and detail.get("stage") in ("sampling", "decode", "result_encode", "persisting"):
                step, total = detail.get("step"), detail.get("total")
                if (type(step) is int and type(total) is int and 0 <= step <= total
                        and total > 0 and (step, total) != last_sample):
                    bar.update_absolute(step, total)
                    last_sample = (step, total)
            try:
                from comfy_execution.progress import get_progress_state
                from server import PromptServer
                client_id = get_progress_state().client_id
                if client_id is not None:
                    PromptServer.instance.send_sync(
                        "modal_bridge.integrated_progress",
                        dict(detail or {}, state=stage, node=node_id,
                             prompt_id=str(ctx.prompt_id)), sid=client_id)
            except Exception as exc:
                # Telemetry must not fail an otherwise valid generation, but
                # a broken UI channel must be visible in the NAS log.
                if not progress_ui_error:
                    progress_ui_error = True
                    print("[modal_bridge] integrated progress UI:",
                          type(exc).__name__, str(exc), flush=True)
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
        try:
            result = client.generate(request, encoded, history=history, accepted=accepted,
                                     progress=progress, started_at=started_at, refresh_ids=refresh_ids)
        except BaseException:
            progress("failed")
            raise
        settings = client.cache.settings(job_id)
        progress("received")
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
        result = Client.recover(jid, accepted=accepted)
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
