"""MiniMax H3, first frame to video with sound (FL2VA): one model denoises picture and sound together.

Defaults and node order follow ComfyUI's official workflow with its turbo switch off:
https://github.com/Comfy-Org/workflow_templates/blob/cfd1ccfc5f39230b0ce4117c8c14f66c7326c674/templates/video_minimax_h3_i2v.json
Files: https://huggingface.co/Comfy-Org/MiniMax-H3
"""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
try:
    from .video_registry import Profile
except ImportError:
    from video_registry import Profile

FPS = 24        # The model knows no other frame rate, so it is not a setting.
# ComfyUI v0.48.2. Without the cfg_pp samplers: the released weights are CFG-distilled and have no negative
# prompt. The worker checks the names again against its own ComfyUI.
SAMPLERS = ("res_multistep", "res_multistep_ancestral", "euler", "euler_ancestral", "heun", "dpmpp_2m",
            "dpmpp_2m_sde", "dpmpp_3m_sde", "dpmpp_sde", "lcm", "deis", "gradient_estimation", "er_sde",
            "sa_solver", "ddim", "uni_pc")
SCHEDULERS = ("simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal",
              "linear_quadratic", "kl_optimal")


def _number(default, low, high, step, **extra):
    return field(default=default, metadata={"min": low, "max": high, "step": step, **extra})


def _choice(default, choices):
    return field(default=default, metadata={"choices": choices})


def _file(default, folder):
    return field(default=default, metadata={"folder": folder})


@dataclass(frozen=True)
class Settings:
    prompt: str = field(default="", metadata={"multiline": True})
    width: int = _number(1344, 32, 16384, 32, tooltip="The picture is stretched to width x height: use its "
                         "aspect ratio. Trained up to 768x1344 (short edge 768)")
    height: int = _number(768, 32, 16384, 32)
    frames: int = _number(124, 5, 3592, 17, tooltip="17k+5 frames at 24 fps (124: 5.2 s). Trained: 124 to 362")
    seed: int = _number(0, 0, 2**64 - 1, 1)
    steps: int = _number(20, 1, 10000, 1)
    sampler: str = _choice("res_multistep", SAMPLERS)
    scheduler: str = _choice("simple", SCHEDULERS)
    model: str = _file("minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models")
    text_encoder: str = _file("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders")
    video_vae: str = _file("minimax_h3_video_vae_int8_convrot.safetensors", "vae")
    audio_vae: str = _file("minimax_h3_audio_vae_fp32.safetensors", "vae")
    lora: str = _file("", "loras")                  # empty: none
    lora_strength: float = _number(1.0, -100.0, 100.0, 0.01)

    def __post_init__(self):
        for f in dataclasses.fields(self):
            value, rule = getattr(self, f.name), f.metadata
            if "choices" in rule:
                if value not in rule["choices"]:
                    raise ValueError(f"{f.name}: {value!r} is not supported")
            elif "min" in rule:
                whole = type(f.default) is int
                if type(value) not in ((int,) if whole else (int, float)) \
                        or not rule["min"] <= value <= rule["max"]:
                    raise ValueError(f"{f.name} must be a number from {rule['min']} to {rule['max']}")
                if whole and (value - rule["min"]) % rule["step"]:
                    raise ValueError(f"{f.name} must be {rule['min']} plus a multiple of {rule['step']}")
            elif not isinstance(value, str):
                raise ValueError(f"{f.name} must be text")


class MiniMaxH3I2V:
    name, schema, tasks, settings = "minimax-h3", 1, ("i2v",), Settings

    def check(self, job):
        """Nothing beyond Settings: like the official node, any picture is stretched to width x height."""

    def models(self, job):
        s = job.settings
        return [("diffusion_models", s.model), ("text_encoders", s.text_encoder),
                ("vae", s.video_vae), ("vae", s.audio_vae),
                *([("loras", s.lora)] if s.lora and s.lora_strength else [])]

    def gpus(self, job):
        return job.profile.gpus

    def load(self):
        return Pipeline()


def _sample(model, s, conditioning, latent, progress):
    """SamplerCustomAdvanced, but the steps are reported to the job instead of ComfyUI's preview."""
    import comfy.model_management
    import comfy.sample
    import comfy.utils
    from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect
    guider = BasicGuider.execute(model, conditioning).result[0]
    sampler = KSamplerSelect.execute(s.sampler).result[0]
    sigmas = BasicScheduler.execute(model, s.scheduler, s.steps, 1.0).result[0]
    start = latent["samples"]           # video and sound latent in one NestedTensor
    samples = guider.sample(
        comfy.sample.prepare_noise(start, s.seed), start, sampler, sigmas,
        callback=lambda step, x0, x, total: progress(step + 1, total),
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=s.seed)
    return {**latent, "samples": samples.to(comfy.model_management.intermediate_device())}


def _decode_audio(vae, latent):
    """vae_decode_audio of comfy_extras.nodes_audio, whose import would pull in ComfyUI's web server."""
    import torch
    audio = torch.movedim(vae.decode(latent["samples"].unbind()[-1]), -1, 1)
    scale = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
    scale[scale < 1.0] = 1.0
    return {"waveform": audio / scale, "sample_rate": vae.audio_sample_rate}


class Pipeline:
    def generate(self, job, context):
        from fractions import Fraction
        import comfy.samplers
        from comfy_api.latest import InputImpl, Types
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
        s, nodes = job.settings, context.nodes
        if s.sampler not in comfy.samplers.KSampler.SAMPLERS or s.scheduler not in comfy.samplers.KSampler.SCHEDULERS:
            raise ValueError("This ComfyUI version does not have the sampler or scheduler")

        def diffusion_model():
            # "default": the precision comes from the checkpoint itself.
            model = nodes.UNETLoader().load_unet(s.model, "default")[0]
            if s.lora and s.lora_strength:
                model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, s.lora, s.lora_strength)[0]
            return model

        # Every file before the first step: an unusable VAE must not cost the sampling.
        model = context.stage("model", diffusion_model)
        clip = context.stage("text_encoder", lambda: nodes.CLIPLoader().load_clip(s.text_encoder, "minimax")[0])
        video_vae = context.stage("video_vae", lambda: nodes.VAELoader().load_vae(s.video_vae)[0])
        audio_vae = context.stage("audio_vae", lambda: nodes.VAELoader().load_vae(s.audio_vae)[0])
        conditioning, latent = context.stage("conditioning", lambda: MiniMaxH3ImageToVideo.execute(
            clip, video_vae, s.prompt, s.width, s.height, s.frames,
            first_frame=context.picture("start_image")).result)
        latent = context.stage("sampling", lambda: _sample(model, s, conditioning, latent, context.progress))
        # VAEDecode takes the video part of the latent itself.
        images = context.stage("decode_video", lambda: nodes.VAEDecode().decode(video_vae, latent)[0])
        audio = context.stage("decode_audio", lambda: _decode_audio(audio_vae, latent))
        path = context.workdir / "video.mp4"
        video = InputImpl.VideoFromComponents(Types.VideoComponents(
            images=images, audio=audio, frame_rate=Fraction(FPS)))
        context.stage("video_file", lambda: video.save_to(
            str(path), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264))
        return path


def register(registry):
    # H200 only (Issue #7): other GPUs join after a measurement.
    registry.register(MiniMaxH3I2V(), (
        Profile("standard", "MiniMax H3", gpus=("H200",)),
        # The workflow's "turbo_mode" switch.
        Profile("turbo-8steps", "MiniMax H3 (Turbo LoRA 8 steps)", {
            "steps": 8, "lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"}, ("H200",))))
