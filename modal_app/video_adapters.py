"""The Adapters contained in this runtime, and the source files that make up the runtime.

To add one: put modal_app/<module>.py next to this file with a function register(registry), and name
the module in ADAPTER_MODULES. That also bundles it into the images and into the runtime fingerprint.
"""
from __future__ import annotations
import importlib
try:
    from .video_registry import Registry, Task
except ImportError:
    from video_registry import Registry, Task

ADAPTER_MODULES: tuple[str, ...] = ("video_wan22_i2v", "video_minimax_h3")
SOURCES = ("generation_contract", "tensor_codec", "integrated_control", "gpu_runtime", "integrated_service",
           "video_contract", "video_registry", "video_adapters", "video_runtime", *ADAPTER_MODULES)

I2V = Task("i2v", required=("start_image",))
REGISTRY = Registry()
REGISTRY.register_task(I2V)
for _name in ADAPTER_MODULES:
    _module = importlib.import_module("." + _name, __package__) if __package__ else importlib.import_module(_name)
    _module.register(REGISTRY)
