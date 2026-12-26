"""Standard ComfyUI Queue entry points for remote image-to-video generation and its recovery.

The generation Node knows no model. Its choices, their fields and defaults come from the Registry; ComfyUI's own
DynamicCombo shows the fields of the selected choice only and stores them as "video_model.<field>".
"""
from __future__ import annotations
import dataclasses
import time

import folder_paths
from comfy_api.latest import io

from .integrated_client import Client, encode_pictures
from .integrated_node import queue_job
from .modal_app.video_adapters import I2V, REGISTRY

# These mean the same for every model, so they stay when the model is changed. An Adapter takes part
# by having a setting of that name; everything else belongs to one choice.
COMMON = ("prompt", "seed")
NO_FILE = "none"


def _settings_fields(adapter):
    return {f.name: f for f in dataclasses.fields(REGISTRY.adapters[adapter].settings)}


def _is_optional_file(field):
    return "folder" in field.metadata and field.default == ""


def _setting_input(field, default):
    """The widget for one setting. Its metadata is passed on to ComfyUI (min, max, step, tooltip, ...)."""
    rule = dict(field.metadata)
    if "folder" in rule:
        files = folder_paths.get_filename_list(rule.pop("folder"))
        default = default or NO_FILE
        # A default that is not on the NAS stays selectable: it may already be on the Modal Volume.
        first = [NO_FILE, default] if _is_optional_file(field) else [default]
        return io.Combo.Input(field.name, options=list(dict.fromkeys([*first, *files])),
                              default=default, extra_dict=rule)
    if "choices" in rule:
        return io.Combo.Input(field.name, options=list(rule.pop("choices")), default=default, extra_dict=rule)
    if isinstance(default, str):
        return io.String.Input(field.name, default=default, multiline=rule.pop("multiline", False), extra_dict=rule)
    kind = {bool: io.Boolean, int: io.Int, float: io.Float}[type(default)]
    return kind.Input(field.name, default=default, extra_dict=rule)


def _model_input():
    options, labels = [], []
    for choice in REGISTRY.candidates(I2V.name):
        # Registered names cannot contain "/". The key is saved in workflows, the label may change.
        key = choice["adapter"] + "/" + choice["profile"]
        labels.append(key + ": " + choice["label"])
        options.append(io.DynamicCombo.Option(key, [
            _setting_input(field, choice["defaults"][name])
            for name, field in _settings_fields(choice["adapter"]).items() if name not in COMMON]))
    return io.DynamicCombo.Input("video_model", options=options, tooltip="\n".join(labels))


class ModalVideoI2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ModalVideoI2V", display_name="Modal Video I2V", category="Modal Bridge",
            description="Generate a video from one picture on a Modal GPU. The GPU is selected in Modal Setup.",
            inputs=[
                io.Image.Input("start_image"),
                io.String.Input("prompt", default="", multiline=True),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                _model_input(),
            ],
            outputs=[io.Video.Output("video"), io.String.Output("settings")],
            hidden=[io.Hidden.unique_id])

    @classmethod
    def validate_inputs(cls, video_model=None):
        # ComfyUI drops a DynamicCombo whose saved choice no longer exists instead of reporting it.
        return True if video_model else "The selected video_model is not available here; select another one"

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, start_image, prompt, seed, video_model):
        started_at = time.monotonic()
        job_id, progress = queue_job(str(cls.hidden.unique_id), "Modal Video I2V")
        settings = dict(video_model)
        adapter, profile = settings.pop("video_model").split("/")
        fields = _settings_fields(adapter)
        for name, value in settings.items():
            if value == NO_FILE and _is_optional_file(fields[name]):
                settings[name] = ""
        settings.update((k, v) for k, v in zip(COMMON, (prompt, seed)) if k in fields)
        client = Client()
        assets, encoded, refresh_ids = encode_pictures({"start_image": start_image}, client.cache)
        request = REGISTRY.new_request(job_id, I2V.name, adapter, profile, settings, assets)
        result = client.generate(request, encoded, progress=progress, started_at=started_at,
                                 refresh_ids=refresh_ids)
        return io.NodeOutput(result.open(), client.cache.settings(job_id))


class ModalRecoverVideo(io.ComfyNode):
    """Receive the video of an existing job via Queue. Never starts a GPU job."""
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ModalRecoverVideo", display_name="Modal Recover Video", category="Modal Bridge",
            description="Receive the video of an existing Modal job. Never starts a GPU job.",
            inputs=[io.String.Input("job_id", default="")],
            outputs=[io.Video.Output("video"), io.String.Output("settings")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, job_id):
        jid = job_id.strip()
        result = Client.recover(jid, output="VIDEO")
        return io.NodeOutput(result.open(), Client.result_settings(jid))
