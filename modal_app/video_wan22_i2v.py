"""Wan 2.2 I2V-A14B: a High Noise and a Low Noise expert share one denoising schedule.

Defaults and node order follow ComfyUI's official workflow, except the picture size, which is the
832x480 of Issue #7 (the workflow opens with 640x640):
https://github.com/Comfy-Org/workflow_templates/blob/d10ad275ae82e03656d4ac5f93e1c9488eecf059/templates/video_wan2_2_14B_i2v.json
"""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
try:
    from .video_registry import Profile
except ImportError:
    from video_registry import Profile

# ComfyUI v0.48.2. Without dpm_fast and dpm_adaptive: they choose their own steps, so the step at which
# the experts change would have no meaning. The worker checks the names again against its own ComfyUI.
SAMPLERS = (
    "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp", "heun", "heunpp2", "exp_heun_2_x0",
    "exp_heun_2_x0_sde", "dpm_2", "dpm_2_ancestral", "lms", "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu",
    "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm", "lcm", "ipndm",
    "ipndm_v", "deis", "cfgpp_ud10_ab", "res_multistep", "res_multistep_cfg_pp", "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp", "gradient_estimation", "gradient_estimation_cfg_pp", "er_sde", "seeds_2",
    "seeds_3", "sa_solver", "sa_solver_pece", "ddim", "uni_pc", "uni_pc_bh2")
SCHEDULERS = ("simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal",
              "linear_quadratic", "kl_optimal")
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
            "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
            "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def _number(default, low, high, step):
    return field(default=default, metadata={"min": low, "max": high, "step": step})


def _choice(default, choices):
    return field(default=default, metadata={"choices": choices})


def _text(default):
    return field(default=default, metadata={"multiline": True})


def _file(default, folder):
    return field(default=default, metadata={"folder": folder})


@dataclass(frozen=True)
class Settings:
    prompt: str = _text("")
    negative: str = _text(NEGATIVE)
    width: int = _number(832, 16, 16384, 16)
    height: int = _number(480, 16, 16384, 16)
    frames: int = _number(81, 5, 16381, 4)          # 4k+1: the VAE packs four frames into one latent
    fps: int = _number(16, 1, 120, 1)
    seed: int = _number(0, 0, 2**64 - 1, 1)
    steps: int = _number(20, 2, 10000, 1)           # of both experts together
    boundary_step: int = _number(10, 1, 9999, 1)    # High runs the steps before it, Low the rest
    shift: float = _number(5.0, 0.0, 100.0, 0.01)
    cfg_high: float = _number(3.5, 0.0, 100.0, 0.1)
    cfg_low: float = _number(3.5, 0.0, 100.0, 0.1)
    sampler: str = _choice("euler", SAMPLERS)
    scheduler: str = _choice("simple", SCHEDULERS)
    high_model: str = _file("wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "diffusion_models")
    low_model: str = _file("wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "diffusion_models")
    weight_dtype: str = _choice("default", ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"))
    text_encoder: str = _file("umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders")
    vae: str = _file("wan_2.1_vae.safetensors", "vae")
    high_lora: str = _file("", "loras")             # empty: none
    high_lora_strength: float = _number(1.0, -100.0, 100.0, 0.01)
    low_lora: str = _file("", "loras")
    low_lora_strength: float = _number(1.0, -100.0, 100.0, 0.01)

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
        if self.boundary_step >= self.steps:
            raise ValueError("boundary_step must be smaller than steps: both experts need at least one step")

    def experts(self):
        """(checkpoint, LoRA or None, LoRA strength) of High and Low."""
        return ((self.high_model, self.high_lora if self.high_lora_strength else None, self.high_lora_strength),
                (self.low_model, self.low_lora if self.low_lora_strength else None, self.low_lora_strength))


class Wan22I2V:
    name, schema, tasks, settings = "wan2.2-i2v-a14b", 1, ("i2v",), Settings

    def check(self, job):
        """Nothing beyond Settings: any picture is scaled and center-cropped to width x height."""

    def models(self, job):
        s = job.settings
        return [*(("diffusion_models", model) for model, _, _ in s.experts()),
                ("text_encoders", s.text_encoder), ("vae", s.vae),
                *(("loras", lora) for _, lora, _ in s.experts() if lora)]

    def gpus(self, job):
        return job.profile.gpus

    def load(self):
        return Pipeline()


def _sample(model, s, positive, negative, latent, *, cfg, start, end, add_noise, keep_noise, progress):
    """KSamplerAdvanced, but the steps are reported to the job instead of ComfyUI's preview."""
    import comfy.sample
    import comfy.utils
    image = comfy.sample.fix_empty_latent_channels(model, latent["samples"])
    # As in the workflow, a pass that adds no noise has seed 0. Only stochastic samplers use it.
    seed = s.seed if add_noise else 0
    noise = comfy.sample.prepare_noise(image, seed) if add_noise else comfy.sample.prepare_empty_noise(image)
    return {"samples": comfy.sample.sample(
        model, noise, s.steps, cfg, s.sampler, s.scheduler, positive, negative, image, denoise=1.0,
        disable_noise=not add_noise, start_step=start, last_step=end, force_full_denoise=not keep_noise,
        callback=lambda step, x0, x, total: progress(start + step + 1, s.steps),
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)}


class Pipeline:
    def generate(self, job, context):
        from fractions import Fraction
        import comfy.samplers
        from comfy_api.latest import InputImpl, Types
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3
        from comfy_extras.nodes_wan import WanImageToVideo
        s, nodes = job.settings, context.nodes
        # ComfyUI itself would silently take another sampler for a name it does not know.
        if s.sampler not in comfy.samplers.KSampler.SAMPLERS or s.scheduler not in comfy.samplers.KSampler.SCHEDULERS:
            raise ValueError("This ComfyUI version does not have the sampler or scheduler")

        def expert(name, lora, strength):
            model = nodes.UNETLoader().load_unet(name, s.weight_dtype)[0]
            if lora:
                model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, lora, strength)[0]
            return ModelSamplingSD3().patch(model, s.shift)[0]

        def condition():
            encoder = nodes.CLIPTextEncode()
            return WanImageToVideo.execute(
                encoder.encode(clip, s.prompt)[0], encoder.encode(clip, s.negative)[0], vae,
                s.width, s.height, s.frames, 1, start_image=context.picture("start_image")).result

        # Both experts before the first step: an unusable Low file must not cost the High pass.
        high, low = context.stage("experts", lambda: [expert(*e) for e in s.experts()])
        clip = context.stage("text_encoder", lambda: nodes.CLIPLoader().load_clip(s.text_encoder, "wan")[0])
        vae = context.stage("vae", lambda: nodes.VAELoader().load_vae(s.vae)[0])
        positive, negative, latent = context.stage("conditioning", condition)
        latent = context.stage("sampling_high", lambda: _sample(
            high, s, positive, negative, latent, cfg=s.cfg_high, start=0, end=s.boundary_step,
            add_noise=True, keep_noise=True, progress=context.progress))
        latent = context.stage("sampling_low", lambda: _sample(
            low, s, positive, negative, latent, cfg=s.cfg_low, start=s.boundary_step, end=s.steps,
            add_noise=False, keep_noise=False, progress=context.progress))
        images = context.stage("decode", lambda: nodes.VAEDecode().decode(vae, latent)[0])
        path = context.workdir / "video.mp4"
        video = InputImpl.VideoFromComponents(Types.VideoComponents(images=images, frame_rate=Fraction(s.fps)))
        context.stage("video_file", lambda: video.save_to(
            str(path), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264))
        return path


def register(registry):
    # H200 only (Issue #7): other GPUs join after a measurement.
    registry.register(Wan22I2V(), (
        Profile("standard", "Wan 2.2 I2V-A14B", gpus=("H200",)),
        # The workflow's "Enable 4steps LoRA" switch.
        Profile("lightx2v-4steps", "Wan 2.2 I2V-A14B (Lightx2v 4 steps)", {
            "steps": 4, "boundary_step": 2, "cfg_high": 1.0, "cfg_low": 1.0,
            "high_lora": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "low_lora": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"}, ("H200",))))
